"""Unit tests for the per-region ``ArenaPoolAllocator``.

Pool is backed by ``mmap(MAP_ANONYMOUS | MAP_PRIVATE)`` so the test
runs on any Linux dev box without root or hugepage configuration.
Hugetlbfs persistence + IOMMU behaviors are covered by the spike
scripts under ``scripts/serverless/spike/arena_pool/``.

Allocation model:
- Each (sid, region_id) is one independent dlmalloc allocation
  (one Slice).
- Many regions per session.
- Region ids are caller-chosen ints (e.g., SID number for tensors,
  or buf_idx for OOB buffers).
"""

from __future__ import annotations

import ctypes
import mmap

import pytest

from looseleaf_backend.arena_pool import (
    ArenaPoolAllocator,
    OutOfPool,
    Slice,
)
from looseleaf_backend.arena_pool._dlmalloc import DLMalloc

MiB = 1 << 20
GiB = 1 << 30


# --- shared fixtures ------------------------------------------------------


@pytest.fixture(scope="module")
def dl() -> DLMalloc:
    return DLMalloc()


@pytest.fixture
def small_pool():
    """64 MiB anon pool — fits in any dev box."""
    size = 64 * MiB
    m = mmap.mmap(
        -1, size,
        mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
        mmap.PROT_READ | mmap.PROT_WRITE,
    )
    addr = ctypes.addressof(ctypes.c_ubyte.from_buffer(m))
    yield addr, size, m
    m.close()


@pytest.fixture
def medium_pool():
    """1 GiB anon pool — for any test that needs more headroom."""
    size = 1 * GiB
    m = mmap.mmap(
        -1, size,
        mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
        mmap.PROT_READ | mmap.PROT_WRITE,
    )
    addr = ctypes.addressof(ctypes.c_ubyte.from_buffer(m))
    yield addr, size, m
    m.close()


# --- types ----------------------------------------------------------------


def test_slice_validation():
    Slice(0, 1)
    Slice(4096, 4096)
    with pytest.raises(ValueError):
        Slice(-1, 100)
    with pytest.raises(ValueError):
        Slice(0, 0)
    with pytest.raises(ValueError):
        Slice(0, -1)


def test_slice_end():
    assert Slice(100, 50).end() == 150


# --- DLMalloc smoke -------------------------------------------------------


def test_dlmalloc_lib_loadable(dl: DLMalloc):
    import os
    assert os.path.exists(dl.lib_path)


def test_dlmalloc_create_destroy(dl: DLMalloc, small_pool):
    addr, size, _ = small_pool
    ms = dl.create_mspace(addr, size, locked=True)
    assert ms != 0
    dl.destroy_mspace(ms)


def test_dlmalloc_returns_zero_when_full(dl: DLMalloc, small_pool):
    addr, size, _ = small_pool
    ms = dl.create_mspace(addr, size, locked=True)
    p = dl.malloc(ms, size * 2)
    assert p == 0   # MUST be 0 — never escalate to system mmap
    dl.destroy_mspace(ms)


# --- construction ---------------------------------------------------------


def test_allocator_construction(small_pool):
    addr, size, _ = small_pool
    pool = ArenaPoolAllocator(addr, size)
    assert pool.pool_addr == addr
    assert pool.pool_size == size
    assert pool.total_allocated() == 0
    assert pool.n_sessions() == 0
    assert pool.n_regions() == 0


def test_allocator_rejects_zero_addr():
    with pytest.raises(ValueError):
        ArenaPoolAllocator(0, 1024)


def test_allocator_rejects_nonpositive_size(small_pool):
    addr, _, _ = small_pool
    with pytest.raises(ValueError):
        ArenaPoolAllocator(addr, 0)
    with pytest.raises(ValueError):
        ArenaPoolAllocator(addr, -1)


# --- alloc_region ---------------------------------------------------------


def test_alloc_region_returns_slice(small_pool):
    addr, size, _ = small_pool
    pool = ArenaPoolAllocator(addr, size)
    s = pool.alloc_region("sess1", region_id=100, nbytes=1 * MiB)
    assert isinstance(s, Slice)
    assert s.size == 1 * MiB
    assert 0 <= s.offset < size
    assert pool.total_allocated() == 1 * MiB
    assert pool.n_sessions() == 1
    assert pool.n_regions() == 1


def test_alloc_region_offsets_inside_pool(small_pool):
    addr, size, _ = small_pool
    pool = ArenaPoolAllocator(addr, size)
    s = pool.alloc_region("sess1", 1, 4 * MiB)
    assert 0 <= s.offset
    assert s.end() <= size


def test_alloc_region_double_alloc_raises(small_pool):
    """Reallocating the same (sid, region_id) without free_region must raise."""
    addr, size, _ = small_pool
    pool = ArenaPoolAllocator(addr, size)
    pool.alloc_region("sess1", 100, 1 * MiB)
    with pytest.raises(ValueError, match="already allocated"):
        pool.alloc_region("sess1", 100, 1 * MiB)


def test_alloc_region_zero_or_negative_raises(small_pool):
    addr, size, _ = small_pool
    pool = ArenaPoolAllocator(addr, size)
    with pytest.raises(ValueError):
        pool.alloc_region("sess1", 1, 0)
    with pytest.raises(ValueError):
        pool.alloc_region("sess1", 1, -1)


def test_alloc_many_regions_one_session(small_pool):
    """Typical case: a session holds many SIDs / OOB buffers."""
    addr, size, _ = small_pool
    pool = ArenaPoolAllocator(addr, size)
    slices = []
    for region_id in range(20):
        slices.append(pool.alloc_region("sess1", region_id, 1 * MiB))
    assert pool.n_sessions() == 1
    assert pool.n_regions("sess1") == 20
    assert pool.total_allocated() == 20 * MiB
    # All offsets distinct
    assert len({s.offset for s in slices}) == 20


def test_region_offsets_distinct_across_sessions(small_pool):
    addr, size, _ = small_pool
    pool = ArenaPoolAllocator(addr, size)
    s1 = pool.alloc_region("a", 1, 1 * MiB)
    s2 = pool.alloc_region("b", 1, 1 * MiB)   # same region_id, different sid
    assert s1.offset != s2.offset
    assert pool.n_sessions() == 2
    assert pool.n_regions() == 2


def test_alloc_region_with_negative_region_id(small_pool):
    """OOB buffers may use negative ids to namespace away from SID numbers."""
    addr, size, _ = small_pool
    pool = ArenaPoolAllocator(addr, size)
    s_sid = pool.alloc_region("sess1", region_id=42, nbytes=1 * MiB)
    s_oob = pool.alloc_region("sess1", region_id=-1, nbytes=1 * MiB)
    assert s_sid.offset != s_oob.offset
    assert pool.n_regions("sess1") == 2


# --- free_region ----------------------------------------------------------


def test_free_region_releases(small_pool):
    addr, size, _ = small_pool
    pool = ArenaPoolAllocator(addr, size)
    pool.alloc_region("sess1", 1, 4 * MiB)
    pool.alloc_region("sess1", 2, 4 * MiB)
    assert pool.total_allocated() == 8 * MiB
    pool.free_region("sess1", 1)
    assert pool.total_allocated() == 4 * MiB
    assert pool.has_region("sess1", 2)
    assert not pool.has_region("sess1", 1)


def test_free_region_unknown_is_noop(small_pool):
    addr, size, _ = small_pool
    pool = ArenaPoolAllocator(addr, size)
    pool.free_region("nope", 1)        # session unknown
    pool.alloc_region("sess1", 1, 1 * MiB)
    pool.free_region("sess1", 999)      # region unknown
    assert pool.total_allocated() == 1 * MiB


def test_free_then_realloc_same_region_id(small_pool):
    """After free_region, the (sid, region_id) is reusable."""
    addr, size, _ = small_pool
    pool = ArenaPoolAllocator(addr, size)
    s1 = pool.alloc_region("sess1", 1, 4 * MiB)
    pool.free_region("sess1", 1)
    s2 = pool.alloc_region("sess1", 1, 4 * MiB)   # same id, OK after free
    assert s2.size == 4 * MiB
    # offsets may or may not be identical depending on coalesce behavior


def test_freeing_last_region_drops_session(small_pool):
    addr, size, _ = small_pool
    pool = ArenaPoolAllocator(addr, size)
    pool.alloc_region("sess1", 1, 1 * MiB)
    assert pool.has_session("sess1")
    pool.free_region("sess1", 1)
    assert not pool.has_session("sess1")
    assert pool.n_sessions() == 0


# --- free_session ---------------------------------------------------------


def test_free_session_bulk(small_pool):
    addr, size, _ = small_pool
    pool = ArenaPoolAllocator(addr, size)
    for region_id in range(10):
        pool.alloc_region("sess1", region_id, 1 * MiB)
    assert pool.total_allocated() == 10 * MiB
    pool.free_session("sess1")
    assert pool.total_allocated() == 0
    assert pool.n_sessions() == 0
    assert pool.n_regions() == 0


def test_free_session_only_targets_one_sid(small_pool):
    addr, size, _ = small_pool
    pool = ArenaPoolAllocator(addr, size)
    for region_id in range(3):
        pool.alloc_region("a", region_id, 1 * MiB)
        pool.alloc_region("b", region_id, 1 * MiB)
    assert pool.n_sessions() == 2
    pool.free_session("a")
    assert pool.n_sessions() == 1
    assert not pool.has_session("a")
    assert pool.has_session("b")
    assert pool.n_regions("b") == 3


def test_free_session_unknown_is_noop(small_pool):
    addr, size, _ = small_pool
    pool = ArenaPoolAllocator(addr, size)
    pool.free_session("never_existed")  # must not raise


# --- regions_for_session --------------------------------------------------


def test_regions_for_session_returns_copy(small_pool):
    addr, size, _ = small_pool
    pool = ArenaPoolAllocator(addr, size)
    pool.alloc_region("sess1", 1, 1 * MiB)
    r1 = pool.regions_for_session("sess1")
    r1[999] = Slice(0, 1)               # mutate caller's copy
    r2 = pool.regions_for_session("sess1")
    assert 999 not in r2
    assert len(r2) == 1


def test_regions_for_unknown_session_is_empty(small_pool):
    addr, size, _ = small_pool
    pool = ArenaPoolAllocator(addr, size)
    assert pool.regions_for_session("nope") == {}


# --- OutOfPool ------------------------------------------------------------


def test_out_of_pool_raised(small_pool):
    addr, size, _ = small_pool   # 64 MiB
    pool = ArenaPoolAllocator(addr, size)
    pool.alloc_region("sess1", 1, 60 * MiB)
    with pytest.raises(OutOfPool) as exc_info:
        pool.alloc_region("sess2", 1, 60 * MiB)
    err = exc_info.value
    assert err.sid == "sess2"
    assert err.region_id == 1
    assert err.nbytes == 60 * MiB
    assert err.pool_size == size


def test_out_of_pool_does_not_pollute_state(small_pool):
    """A failed alloc_region must leave allocator state and dlmalloc free
    list unchanged. Caller can free a victim and retry."""
    addr, size, _ = small_pool
    pool = ArenaPoolAllocator(addr, size)
    pool.alloc_region("victim", 1, 60 * MiB)
    before_alloc = pool.total_allocated()
    before_n = pool.n_regions()
    with pytest.raises(OutOfPool):
        pool.alloc_region("new_session", 1, 60 * MiB)
    assert pool.total_allocated() == before_alloc
    assert pool.n_regions() == before_n
    assert not pool.has_session("new_session")
    # After freeing victim we can retry:
    pool.free_session("victim")
    assert pool.total_allocated() == 0
    pool.alloc_region("new_session", 1, 60 * MiB)


# --- coalesce / churn (dlmalloc behavior, sanity check) ------------------


def test_repeated_alloc_free_does_not_fragment(small_pool):
    addr, size, _ = small_pool
    pool = ArenaPoolAllocator(addr, size)
    for i in range(100):
        pool.alloc_region("churn", 1, 30 * MiB)
        assert pool.total_allocated() == 30 * MiB
        pool.free_region("churn", 1)
        assert pool.total_allocated() == 0


def test_coalesce_recovers_fragmented_space(small_pool):
    """Alloc many small regions, free all, then alloc one big region —
    succeeds only if dlmalloc coalesced free chunks back."""
    addr, size, _ = small_pool   # 64 MiB
    pool = ArenaPoolAllocator(addr, size)
    for i in range(10):
        pool.alloc_region("frag", i, 4 * MiB)
    pool.free_session("frag")
    # Allocate 40 MiB single region — only succeeds if coalesce works.
    s = pool.alloc_region("big", 1, 40 * MiB)
    assert s.size == 40 * MiB


def test_steady_state_no_realloc(small_pool):
    """The 'weight in-place update' invariant: same SID set across saves
    means zero alloc/free, and the slices stay byte-identical."""
    addr, size, _ = small_pool
    pool = ArenaPoolAllocator(addr, size)
    slices_first = {
        rid: pool.alloc_region("sess1", rid, 4 * MiB)
        for rid in range(5)
    }
    # 'Second save' — same SIDs, same nbytes. Allocator should not be
    # asked to do anything.
    snapshot = pool.regions_for_session("sess1")
    assert snapshot == slices_first   # identical slices
    assert pool.total_allocated() == 5 * 4 * MiB


# --- multi-session interleaved -------------------------------------------


def test_multi_session_interleaved_lifecycle(medium_pool):
    """Sessions A and B grow + shrink concurrently; verify no leaks."""
    addr, size, _ = medium_pool
    pool = ArenaPoolAllocator(addr, size)
    # A grows
    for rid in range(30):
        pool.alloc_region("A", rid, 4 * MiB)
    # B grows
    for rid in range(20):
        pool.alloc_region("B", rid, 8 * MiB)
    assert pool.total_allocated() == 30 * 4 * MiB + 20 * 8 * MiB
    # A drops some regions (del var)
    for rid in range(10):
        pool.free_region("A", rid)
    assert pool.n_regions("A") == 20
    assert pool.n_regions("B") == 20
    # B fully evicted
    pool.free_session("B")
    assert pool.n_sessions() == 1
    assert pool.has_session("A")
    # A fully evicted
    pool.free_session("A")
    assert pool.total_allocated() == 0
    assert pool.n_sessions() == 0
