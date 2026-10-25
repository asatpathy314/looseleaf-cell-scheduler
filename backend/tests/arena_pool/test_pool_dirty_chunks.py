"""ARENA_POOL_DESIGN Phase 3 — chunk-level dirty writes inside per-unit slice.

Verifies that ``arena_write_unit`` honors ``dirty_info`` + ``prev_layout``
to write only changed 2-MiB chunks (matching the legacy
``_checkpoint_arena_incremental`` behavior).

Three dispatch outcomes per SID:

  - ``dirty_info[sid] is None`` → new SID, full DMA
  - ``dirty_info[sid] == []``   → clean, **skip**
  - ``dirty_info[sid] == [i,j]``→ only chunks i and j get DMA'd

Skip / partial writes are only safe when ``prev_layout[sid] ==
new_layout[sid]`` (same offset_in_slice + same nbytes); otherwise the
chunk indices wouldn't match the on-slice bytes. Mismatched SIDs
auto-fall back to full DMA.

CPU-only — uses CPU storages so we don't need CUDA to run.
"""
from __future__ import annotations

import ctypes
import mmap as _mmap_mod
import os

import numpy as np
import pytest
import torch

from looseleaf_backend.arena_pool import ArenaPoolAllocator
from looseleaf_backend.checkpoint import (
    ChunkedDirtyTracker,
    StorageEntry,
    VariableStore,
    attach_pool_for_worker,
    unpin_all,
)


MiB = 1 << 20
POOL_SIZE = 64 * MiB
CHUNK_BYTES = ChunkedDirtyTracker.CHUNK_BYTES   # 2 MiB


@pytest.fixture
def env(tmp_path):
    p = tmp_path / "pool.bin"
    fd = os.open(str(p), os.O_CREAT | os.O_RDWR, 0o600)
    os.ftruncate(fd, POOL_SIZE)
    os.close(fd)

    base = tmp_path / "ckpt"
    base.mkdir()
    store = VariableStore(base_path=str(base))
    assert attach_pool_for_worker(store, pool_path=str(p), pool_size=POOL_SIZE)

    fd2 = os.open(str(p), os.O_RDWR)
    mm = _mmap_mod.mmap(
        fd2, POOL_SIZE, _mmap_mod.MAP_SHARED,
        _mmap_mod.PROT_READ | _mmap_mod.PROT_WRITE,
    )
    addr = ctypes.addressof(ctypes.c_ubyte.from_buffer(mm))
    alloc = ArenaPoolAllocator(addr, POOL_SIZE)
    yield store, alloc
    # cudaHostUnregister all pinned pool slices BEFORE unmapping the
    # mmap — `_pin_storage` registers any host VA when CUDA runtime is
    # loaded, regardless of whether the test calls itself "CPU-only".
    # Leaking these across tests breaks IOMMU state and produces
    # cudaErrorDevicesUnavailable in later GPU tests.
    unpin_all()
    mm.close()
    os.close(fd2)
    if store._pool_mm is not None:
        store._pool_mm.close()
    if store._pool_fd != -1:
        os.close(store._pool_fd)


def _storage(payload: bytes) -> torch.UntypedStorage:
    arr = np.frombuffer(payload, dtype=np.uint8).copy()
    return torch.from_numpy(arr).untyped_storage()


def _read_slice(store: VariableStore, slice_off: int, off: int, n: int) -> bytes:
    store._pool_mm.seek(slice_off + off)
    return bytes(store._pool_mm.read(n))


def test_dirty_info_none_skips_clean_sids(env):
    """SID with empty dirty list must not be DMA'd. Witnesses the
    legacy skip-clean optimization in the pool path."""
    store, alloc = env
    sid_session = "sess-skip"

    # SID 1: starts as "AAAA" * (CHUNK_BYTES * 2 / 4)  → 2 chunks
    payload_v1 = b"A" * (CHUNK_BYTES * 2)
    entries = {1: StorageEntry(_storage(payload_v1), len(payload_v1))}
    layout, total = VariableStore.compute_arena_layout(entries)
    slice_ = alloc.alloc_region(sid_session, 9, total)

    # First save: full write, baseline.
    store.arena_write_unit(
        session_id=sid_session, unit_id=9, entries=entries,
        slice_offset=slice_.offset, slice_size=slice_.size,
        layout=layout, dirty_info={1: None}, prev_layout=None,
    )
    assert _read_slice(store, slice_.offset, layout[1][0], 16) == b"A" * 16

    # Now mutate the storage *in memory* to "ZZZZ" but tell write_unit
    # it's clean (dirty_info[1] = []) — slice bytes should remain "AAAA".
    new_storage = _storage(b"Z" * (CHUNK_BYTES * 2))
    entries_v2 = {1: StorageEntry(new_storage, len(payload_v1))}
    store.arena_write_unit(
        session_id=sid_session, unit_id=9, entries=entries_v2,
        slice_offset=slice_.offset, slice_size=slice_.size,
        layout=layout, dirty_info={1: []}, prev_layout=layout,
    )
    assert _read_slice(store, slice_.offset, layout[1][0], 16) == b"A" * 16, (
        "clean SID was rewritten; chunk-level skip not honored"
    )


def test_dirty_chunks_writes_only_specified(env):
    """Only listed chunk indices get DMA'd; others stay at prev save's bytes."""
    store, alloc = env
    sid = "sess-chunks"

    # SID 2 has 4 chunks (8 MiB). Initial fill: chunk i = byte 'a'+i.
    n_chunks = 4
    nbytes = n_chunks * CHUNK_BYTES
    v1 = bytearray()
    for i in range(n_chunks):
        v1.extend(bytes([ord("a") + i]) * CHUNK_BYTES)
    payload_v1 = bytes(v1)
    entries = {2: StorageEntry(_storage(payload_v1), nbytes)}
    layout, total = VariableStore.compute_arena_layout(entries)
    slice_ = alloc.alloc_region(sid, 11, total)

    store.arena_write_unit(
        session_id=sid, unit_id=11, entries=entries,
        slice_offset=slice_.offset, slice_size=slice_.size,
        layout=layout, dirty_info={2: None}, prev_layout=None,
    )
    base_off = layout[2][0]
    # Sanity: each chunk has its byte fill.
    for i in range(n_chunks):
        ch = _read_slice(store, slice_.offset, base_off + i * CHUNK_BYTES, 32)
        assert ch == bytes([ord("a") + i]) * 32

    # New version: every byte flipped to 'X'. But pretend only chunks
    # 1 and 3 are dirty. After write_unit, chunks 1 and 3 should be 'X',
    # chunks 0 and 2 must still be 'a' and 'c'.
    payload_v2 = b"X" * nbytes
    entries_v2 = {2: StorageEntry(_storage(payload_v2), nbytes)}
    store.arena_write_unit(
        session_id=sid, unit_id=11, entries=entries_v2,
        slice_offset=slice_.offset, slice_size=slice_.size,
        layout=layout, dirty_info={2: [1, 3]}, prev_layout=layout,
    )
    chunk_at = lambda i: _read_slice(    # noqa: E731
        store, slice_.offset, base_off + i * CHUNK_BYTES, 32,
    )
    assert chunk_at(0) == b"a" * 32       # untouched
    assert chunk_at(1) == b"X" * 32       # dirty → rewritten
    assert chunk_at(2) == b"c" * 32       # untouched
    assert chunk_at(3) == b"X" * 32       # dirty → rewritten


def test_dirty_info_none_for_new_sid_writes_full(env):
    """A SID absent from prev_layout (= new this round) gets full DMA
    regardless of what dirty_info says."""
    store, alloc = env
    sid = "sess-new"

    payload = b"NEW" * 256
    entries = {3: StorageEntry(_storage(payload), len(payload))}
    layout, total = VariableStore.compute_arena_layout(entries)
    slice_ = alloc.alloc_region(sid, 12, total)

    # First time: dirty_info[3] = None means "I just computed your
    # fingerprint, no prior baseline to compare". Full write happens.
    store.arena_write_unit(
        session_id=sid, unit_id=12, entries=entries,
        slice_offset=slice_.offset, slice_size=slice_.size,
        layout=layout, dirty_info={3: None}, prev_layout=None,
    )
    off, nb = layout[3]
    assert _read_slice(store, slice_.offset, off, nb) == payload


def test_resized_sid_falls_back_to_full(env):
    """If a SID's offset_in_slice or nbytes differs from prev_layout,
    chunk indices can't be trusted → full DMA, even if dirty_info says
    partial. Witnesses the safety check inside arena_write_unit."""
    store, alloc = env
    sid = "sess-resize"

    # v1: SID 4 at offset 0, 4 chunks.
    n_chunks = 4
    nbytes = n_chunks * CHUNK_BYTES
    payload_v1 = b"P" * nbytes
    entries_v1 = {4: StorageEntry(_storage(payload_v1), nbytes)}
    layout_v1, total_v1 = VariableStore.compute_arena_layout(entries_v1)
    slice_ = alloc.alloc_region(sid, 13, total_v1 * 2)   # extra slack

    store.arena_write_unit(
        session_id=sid, unit_id=13, entries=entries_v1,
        slice_offset=slice_.offset, slice_size=slice_.size,
        layout=layout_v1, dirty_info={4: None}, prev_layout=None,
    )

    # v2: SID 4 at *different* offset (simulated by tweaking layout).
    payload_v2 = b"Q" * nbytes
    entries_v2 = {4: StorageEntry(_storage(payload_v2), nbytes)}
    moved_layout = {4: (total_v1, nbytes)}    # different offset
    # Even though dirty_info claims chunk 0 only, write_unit must do
    # full DMA because the SID's position changed.
    store.arena_write_unit(
        session_id=sid, unit_id=13, entries=entries_v2,
        slice_offset=slice_.offset, slice_size=slice_.size,
        layout=moved_layout, dirty_info={4: [0]}, prev_layout=layout_v1,
    )
    new_off = moved_layout[4][0]
    # Whole storage should be at new offset.
    got = _read_slice(store, slice_.offset, new_off, nbytes)
    assert got == payload_v2, "moved SID didn't get full write"


def test_mixed_dispatch_in_one_unit(env):
    """SIDs in one unit fan out across all three dispatch paths."""
    store, alloc = env
    sid = "sess-mixed"

    # SID 5: clean (skip)
    # SID 6: partial dirty (chunk 1 only)
    # SID 7: new (full write)
    sid5_pay = b"5" * (CHUNK_BYTES * 2)
    sid6_pay_v1 = b"a" * CHUNK_BYTES + b"b" * CHUNK_BYTES
    entries_v1 = {
        5: StorageEntry(_storage(sid5_pay), len(sid5_pay)),
        6: StorageEntry(_storage(sid6_pay_v1), len(sid6_pay_v1)),
    }
    layout, total = VariableStore.compute_arena_layout(entries_v1)
    slice_ = alloc.alloc_region(sid, 14, total * 4)

    store.arena_write_unit(
        session_id=sid, unit_id=14, entries=entries_v1,
        slice_offset=slice_.offset, slice_size=slice_.size,
        layout=layout, dirty_info={5: None, 6: None}, prev_layout=None,
    )

    # Round 2: add SID 7 (new), modify SID 6 chunk 1, keep SID 5 clean.
    sid5_pay_mut = b"X" * len(sid5_pay)           # mutated in memory
    sid6_pay_v2 = b"a" * CHUNK_BYTES + b"Z" * CHUNK_BYTES
    sid7_pay = b"7" * 1024
    entries_v2 = {
        5: StorageEntry(_storage(sid5_pay_mut), len(sid5_pay)),
        6: StorageEntry(_storage(sid6_pay_v2), len(sid6_pay_v2)),
        7: StorageEntry(_storage(sid7_pay), len(sid7_pay)),
    }
    layout_v2, _t2 = VariableStore.compute_arena_layout(entries_v2)
    new_layout = store.arena_write_unit(
        session_id=sid, unit_id=14, entries=entries_v2,
        slice_offset=slice_.offset, slice_size=slice_.size,
        layout=layout_v2,
        dirty_info={5: [], 6: [1], 7: None},
        prev_layout=layout,
    )

    # SID 5 must still have the pre-mutation bytes (skip).
    if new_layout[5] == layout[5]:
        s5_off, s5_n = new_layout[5]
        got5 = _read_slice(store, slice_.offset, s5_off, 32)
        assert got5 == b"5" * 32, "clean SID got rewritten"
    # SID 6: chunk 0 still 'a', chunk 1 now 'Z'.
    if new_layout[6] == layout[6]:
        s6_off, _s6_n = new_layout[6]
        c0 = _read_slice(store, slice_.offset, s6_off, 32)
        c1 = _read_slice(store, slice_.offset, s6_off + CHUNK_BYTES, 32)
        assert c0 == b"a" * 32
        assert c1 == b"Z" * 32
    # SID 7: full payload at new offset.
    s7_off, s7_n = new_layout[7]
    assert _read_slice(store, slice_.offset, s7_off, s7_n) == sid7_pay
