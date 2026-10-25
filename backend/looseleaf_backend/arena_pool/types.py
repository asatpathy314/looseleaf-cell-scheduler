"""Value types for the arena pool layer.

These are deliberately tiny and stable — they cross the actor RPC
boundary as plain tuples, but inside one process the dataclass form is
nicer to work with.
"""

from __future__ import annotations

import dataclasses


@dataclasses.dataclass(frozen=True, slots=True)
class Slice:
    """A contiguous byte range inside the arena pool.

    `offset` is relative to the pool's mmap base address — *not* a raw
    pointer. Workers translate it to their own VA on the fly:

        worker_va = worker.pool_base + slice.offset
    """

    offset: int
    size: int

    def __post_init__(self) -> None:
        if self.offset < 0:
            raise ValueError(f"offset must be non-negative, got {self.offset}")
        if self.size <= 0:
            raise ValueError(f"size must be positive, got {self.size}")

    def end(self) -> int:
        """Half-open end offset (`offset + size`)."""
        return self.offset + self.size
