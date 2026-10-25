"""C helpers for the semantic pickler — required, no Python fallback.

The extension (``_memo_ext_impl.c``) provides:

* ``FastPersistentId`` — the C ``persistent_id`` used by
  ``unit_pickler.UnitPickler`` (imported there directly).
* ``batch_unpickler_memo_get(memo, idx_list)`` — batch ``memo_idx → obj``
  lookup on an unpickler memo, used by restore to anchor the objects behind
  a unit's xid rows (docs/design/08 §3.5 ③) without copying the memo.

Deployment mandates the C extension (docs/design/08 §9). Import builds the
``.so`` on demand; any failure raises ``ImportError`` naming the build
command. A pure-Python fallback is deferred to the reliability pass.
"""
from __future__ import annotations

import importlib.util  # _load uses importlib.util
import os

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SO_NAME = "_memo_ext_impl"
_SO_PATH = os.path.join(_THIS_DIR, f"{_SO_NAME}.so")
_C_PATH = os.path.join(_THIS_DIR, f"{_SO_NAME}.c")

_BUILD_HINT = (
    f'gcc -shared -fPIC -O2 '
    f'-I$(python3 -c "import sysconfig; print(sysconfig.get_path(\'include\'))") '
    f'-o {_SO_PATH} {_C_PATH}'
)


def _is_fresh() -> bool:
    return os.path.exists(_SO_PATH) and (
        os.path.getmtime(_SO_PATH) >= os.path.getmtime(_C_PATH)
    )


def _compile() -> None:
    """Compile ``_memo_ext_impl.c`` → ``.so`` if missing or stale.

    Serialized with an advisory file lock so concurrently-starting workers
    do not run redundant — or racing — gcc invocations against the same
    output path. The object is built to a per-pid temp file and atomically
    ``os.replace``d into place, so a reader importing mid-build never sees a
    half-written ``.so``. Best practice is still to prebuild at deploy time
    (``python -m looseleaf_backend._memo_ext``) so no request pays for gcc.
    """
    if _is_fresh():
        return
    import fcntl
    import subprocess
    import sysconfig

    with open(_SO_PATH + ".lock", "w") as _lock:
        fcntl.flock(_lock, fcntl.LOCK_EX)
        # Another worker may have built it while we waited for the lock.
        if _is_fresh():
            return
        inc = sysconfig.get_path("include")
        tmp = f"{_SO_PATH}.{os.getpid()}.tmp"
        proc = subprocess.run(
            ["gcc", "-shared", "-fPIC", "-O2", "-I", inc, "-o", tmp, _C_PATH],
            capture_output=True, text=True,
        )
        if proc.returncode != 0 or not os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise ImportError(
                f"failed to build the required C extension {_SO_NAME}:\n"
                f"{proc.stderr.strip()}\nbuild it manually:\n  {_BUILD_HINT}"
            )
        os.replace(tmp, _SO_PATH)   # atomic on POSIX same-fs


def _load():
    if not os.path.exists(_C_PATH):
        raise ImportError(f"C source missing: {_C_PATH}")
    _compile()
    spec = importlib.util.spec_from_file_location(_SO_NAME, _SO_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {_SO_PATH}; rebuild:\n  {_BUILD_HINT}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_mod = _load()
batch_unpickler_memo_get = _mod.batch_unpickler_memo_get
FastPersistentId = _mod.FastPersistentId
Projection = _mod.Projection


if __name__ == "__main__":
    # Deploy-time prebuild hook: ``python -m looseleaf_backend._memo_ext``
    # compiles + loads the extension so no request pays gcc latency and no
    # two workers race the build.
    print(f"built and loaded {_SO_PATH}")
