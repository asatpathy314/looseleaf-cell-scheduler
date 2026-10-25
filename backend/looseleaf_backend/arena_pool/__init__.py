"""Arena pool — host-wide hugetlbfs byte pool for GPU/OOB session arenas.

This package
exposes the pure-Python allocator on top of dlmalloc; the Ray actor
that owns the pool file lives in `..arena_actor`.
"""

from looseleaf_backend.arena_pool.allocator import (
    ArenaPoolAllocator,
    OutOfPool,
)
from looseleaf_backend.arena_pool.types import Slice

__all__ = ["ArenaPoolAllocator", "OutOfPool", "Slice"]
