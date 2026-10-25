"""ArenaPoolAllocator — per-region byte pool over dlmalloc.

Layered above ``_dlmalloc.DLMalloc``:

    ArenaPoolAllocator         per-region alloc/free, session ownership
    -------------------        sid → {region_id → Slice}, offset translation
    DLMalloc                   ptr-level alloc / free / coalesce
    libdlmalloc.so             free list, boundary tags, locking

The allocator owns no fd, does no IO. The Ray actor that boots the
pool file passes ``(pool_addr, pool_size)`` and treats the allocator
as an in-memory data structure.

Allocation colocates with the application's natural unit of "one
contiguous host-pinned byte region":

  - GPU SID:   1 storage = 1 region. ``cudaHostRegister`` is called
               on each region's slice. SID lifetime drives alloc/free.
  - OOB buf:   1 PEP 574 PickleBuffer = 1 region. No DMA pinning;
               just a place to memcpy bytes for cross-host transport.

``region_id`` is opaque to the allocator — caller picks any int per
session. Typical mapping: ``region_id = sid_number`` for tensor
storages; ``region_id = -(buf_idx + 1)`` (or another disjoint range)
for OOB buffers, so the two namespaces don't collide.

Steady state (training step, no SID set change) does **zero**
alloc/free — only existing slices receive incremental DMA writes
through the dirty-tracking path. Alloc/free fires only on
new/redefined/deleted vars and on session evict.
"""

from __future__ import annotations

from typing import Optional

from looseleaf_backend.arena_pool._dlmalloc import DLMalloc
from looseleaf_backend.arena_pool.types import Slice


class OutOfPool(Exception):
    """Raised when a single ``alloc_region`` call cannot be satisfied
    by ``mspace_malloc``. The caller (dispatcher / placement) handles
    this by evicting another session and retrying."""

    def __init__(
        self,
        sid: str,
        region_id: int,
        nbytes: int,
        *,
        total_allocated: int,
        pool_size: int,
    ) -> None:
        super().__init__(
            f"out of pool for sid={sid} region={region_id} requested={nbytes} "
            f"in_use={total_allocated} pool_size={pool_size}"
        )
        self.sid = sid
        self.region_id = region_id
        self.nbytes = nbytes
        self.total_allocated = total_allocated
        self.pool_size = pool_size


class ArenaPoolAllocator:
    """Per-region byte allocator backed by a single dlmalloc mspace.

    Layout in the pool is decided by dlmalloc; the allocator only
    tracks ``(sid, region_id) → Slice`` and translates ``mspace`` ptrs
    to pool-relative offsets.

    Returns offsets, not raw pointers — workers in other processes
    mmap the same fd and resolve ``worker_va = own_pool_base + offset``.
    """

    def __init__(
        self,
        pool_addr: int,
        pool_size: int,
        dl: Optional[DLMalloc] = None,
    ) -> None:
        if pool_addr == 0:
            raise ValueError("pool_addr must be non-zero")
        if pool_size <= 0:
            raise ValueError(f"pool_size must be positive, got {pool_size}")
        self._dl = dl or DLMalloc()
        self._addr = pool_addr
        self._size = pool_size
        self._ms = self._dl.create_mspace(pool_addr, pool_size, locked=True)
        if self._ms == 0:
            raise RuntimeError(
                f"create_mspace_with_base(0x{pool_addr:x}, {pool_size}) returned NULL"
            )
        self._sessions: dict[str, dict[int, Slice]] = {}
        self._allocated_bytes: int = 0

    # ---------------- public API ----------------

    def alloc_region(
        self, sid: str, region_id: int, nbytes: int
    ) -> Slice:
        """Allocate ``nbytes`` for ``(sid, region_id)``. Returns the slice.

        Raises:
          ValueError: ``nbytes <= 0`` or the (sid, region_id) is already
                      allocated (caller must ``free_region`` first).
          OutOfPool:  ``mspace_malloc`` returned NULL — caller evicts
                      and retries.
        """
        if nbytes <= 0:
            raise ValueError(f"nbytes must be positive, got {nbytes}")

        regions = self._sessions.get(sid)
        if regions is not None and region_id in regions:
            raise ValueError(
                f"region already allocated: sid={sid!r} region_id={region_id}; "
                f"free_region() first to reallocate"
            )

        ptr = self._dl.malloc(self._ms, nbytes)
        if ptr == 0:
            raise OutOfPool(
                sid,
                region_id,
                nbytes,
                total_allocated=self._allocated_bytes,
                pool_size=self._size,
            )

        slice_ = Slice(ptr - self._addr, nbytes)
        if regions is None:
            regions = {}
            self._sessions[sid] = regions
        regions[region_id] = slice_
        self._allocated_bytes += nbytes
        return slice_

    def free_region(self, sid: str, region_id: int) -> None:
        """Release a single ``(sid, region_id)``. No-op if unknown."""
        regions = self._sessions.get(sid)
        if regions is None:
            return
        slice_ = regions.pop(region_id, None)
        if slice_ is None:
            return
        self._dl.free(self._ms, self._addr + slice_.offset)
        self._allocated_bytes -= slice_.size
        if not regions:
            del self._sessions[sid]

    def free_session(self, sid: str) -> None:
        """Bulk free every region owned by ``sid``. No-op if unknown."""
        regions = self._sessions.pop(sid, None)
        if not regions:
            return
        for slice_ in regions.values():
            self._dl.free(self._ms, self._addr + slice_.offset)
            self._allocated_bytes -= slice_.size

    def regions_for_session(self, sid: str) -> dict[int, Slice]:
        """Return a **copy** of the region map, or empty dict if unknown."""
        regions = self._sessions.get(sid)
        if regions is None:
            return {}
        return dict(regions)

    def has_region(self, sid: str, region_id: int) -> bool:
        regions = self._sessions.get(sid)
        return regions is not None and region_id in regions

    def has_session(self, sid: str) -> bool:
        return sid in self._sessions

    def total_allocated(self) -> int:
        """Sum of slice sizes across all regions, in bytes. Excludes
        dlmalloc bookkeeping overhead (~0.05% on top of allocated bytes)."""
        return self._allocated_bytes

    def free_bytes(self) -> int:
        """Pool's remaining capacity in bytes. ``pool_size - total_allocated``
        — what's reported to placement for the capacity filter.
        Excludes dlmalloc bookkeeping overhead, so the value is a slight
        overestimate of the "actually allocatable" byte budget; the 5%
        placement buffer absorbs the difference."""
        return self._size - self._allocated_bytes

    def n_sessions(self) -> int:
        return len(self._sessions)

    def n_regions(self, sid: Optional[str] = None) -> int:
        """Number of live regions. If ``sid`` is given, only that
        session's regions; otherwise total across all sessions."""
        if sid is not None:
            regions = self._sessions.get(sid)
            return 0 if regions is None else len(regions)
        return sum(len(r) for r in self._sessions.values())

    @property
    def pool_addr(self) -> int:
        return self._addr

    @property
    def pool_size(self) -> int:
        return self._size
