"""ctypes binding for `libdlmalloc.so`.

Thin wrapper around Doug Lea's mspace_* API. No application logic —
the `ArenaPoolAllocator` in `allocator.py` builds session/slice
semantics on top.

The .so is built from `_lib/malloc.c` with the flags documented in
`_lib/Makefile`. The two flags that matter operationally:

    HAVE_MMAP=0    mspace_malloc returns NULL on failure instead of
                   silently escalating to system mmap. Load-bearing
                   for our cross-process offset-based addressing.
    USE_LOCKS=1    each mspace has its own internal lock; we drive
                   from a single Ray actor process anyway, but the
                   lock makes accidental thread races safe.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Optional


def _default_lib_path() -> str:
    return str(Path(__file__).parent / "_lib" / "libdlmalloc.so")


def _try_build(lib_path: str) -> bool:
    """Compile ``_lib/malloc.c`` into ``libdlmalloc.so`` if missing.

    Mirrors ``_memo_ext._try_compile``: build lazily on first import
    rather than requiring a separate bringup step. Flags must match
    those documented in ``_lib/Makefile`` (ONLY_MSPACES, USE_LOCKS,
    USE_DL_PREFIX, HAVE_MMAP=0, HAVE_MORECORE=0) — getting any of
    these wrong silently changes allocator behavior.
    """
    src = Path(lib_path).parent / "malloc.c"
    if not src.exists():
        return False
    cmd = (
        f"gcc -O2 -fPIC -shared "
        f"-DONLY_MSPACES=1 -DUSE_LOCKS=1 -DUSE_DL_PREFIX=1 "
        f"-DHAVE_MMAP=0 -DHAVE_MORECORE=0 "
        f"{src} -o {lib_path}"
    )
    return os.system(cmd) == 0


class DLMalloc:
    """Loaded `libdlmalloc.so` instance.

    Each `DLMalloc` corresponds to one loaded shared library; multiple
    independent `mspace`s can be created against it. Within a process
    you typically only need one `DLMalloc` instance.
    """

    def __init__(self, lib_path: Optional[str] = None) -> None:
        path = lib_path or _default_lib_path()
        if not os.path.exists(path):
            # Lazy build (mirrors _memo_ext): compile malloc.c with the
            # documented flags on first import. Falls back to a clear
            # error if gcc isn't available.
            if not _try_build(path) or not os.path.exists(path):
                raise FileNotFoundError(
                    f"libdlmalloc.so not found at {path} and lazy build "
                    f"failed; install gcc or pre-build via "
                    f"`make -C looseleaf_backend/arena_pool/_lib`"
                )
        lib = ctypes.CDLL(path)

        lib.create_mspace_with_base.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
        ]
        lib.create_mspace_with_base.restype = ctypes.c_void_p

        lib.destroy_mspace.argtypes = [ctypes.c_void_p]
        lib.destroy_mspace.restype = ctypes.c_size_t

        lib.mspace_malloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.mspace_malloc.restype = ctypes.c_void_p

        lib.mspace_free.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        lib.mspace_free.restype = None

        lib.mspace_usable_size.argtypes = [ctypes.c_void_p]
        lib.mspace_usable_size.restype = ctypes.c_size_t

        self._lib = lib
        self._lib_path = path

    @property
    def lib_path(self) -> str:
        return self._lib_path

    def create_mspace(
        self, base: int, size: int, *, locked: bool = True
    ) -> int:
        """Initialize an mspace over `[base, base+size)`. Returns the
        opaque mspace handle (a pointer). Returns 0 on failure."""
        return (
            self._lib.create_mspace_with_base(
                ctypes.c_void_p(base), ctypes.c_size_t(size), 1 if locked else 0
            )
            or 0
        )

    def destroy_mspace(self, ms: int) -> int:
        """Destroy mspace. Returns the number of bytes that were freed
        from the system (always 0 for our HAVE_MMAP=0 build)."""
        return int(self._lib.destroy_mspace(ctypes.c_void_p(ms)))

    def malloc(self, ms: int, nbytes: int) -> int:
        """Allocate `nbytes`. Returns ptr (in process VA), or 0 if the
        mspace is full. Never escalates to system allocators."""
        if nbytes <= 0:
            raise ValueError(f"nbytes must be positive, got {nbytes}")
        ptr = self._lib.mspace_malloc(ctypes.c_void_p(ms), ctypes.c_size_t(nbytes))
        return int(ptr) if ptr else 0

    def free(self, ms: int, ptr: int) -> None:
        """Free a pointer previously returned by `malloc` on the same
        mspace. Idempotent on 0 (NULL is a no-op in dlmalloc)."""
        if ptr == 0:
            return
        self._lib.mspace_free(ctypes.c_void_p(ms), ctypes.c_void_p(ptr))

    def usable_size(self, ptr: int) -> int:
        """Bytes actually usable at `ptr` (>= the originally requested
        size due to alignment / chunk header padding)."""
        if ptr == 0:
            return 0
        return int(self._lib.mspace_usable_size(ctypes.c_void_p(ptr)))
