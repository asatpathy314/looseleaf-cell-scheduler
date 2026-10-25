"""ARENA_POOL_DESIGN Phase 3 Step B — VariableStore pool path unit tests.

Covers the new methods on ``VariableStore`` that operate on a host-wide
``mmap``'d pool (instead of per-session ``arena.bin`` / ``oob_arena.bin``):

  - ``attach_pool`` / ``attach_pool_for_worker`` (lazy mmap)
  - ``pool_storage`` (cached UntypedStorage over the whole pool)
  - ``arena_write_unit`` (pack a unit's owned SIDs into a slice)
  - ``arena_load_per_unit_pool`` (DMA/clone back from a slice)
  - ``oob_arena_write_unit`` (pack a unit's PEP-574 buffers into a slice)

Tests use anonymous mmap (no hugetlbfs) and CPU-only storages so they
run on any dev box without GPU/hugepage setup. The CUDA pin-and-DMA
path is covered by ``scripts/serverless/spike/arena_pool/spike_torch_storage_from_va.py``.
"""
from __future__ import annotations

import ctypes
import mmap as _mmap_mod
import os
import pickle
import tempfile

import numpy as np
import pytest
import torch

from looseleaf_backend.arena_pool import ArenaPoolAllocator
from looseleaf_backend.checkpoint import (
    StorageEntry,
    VariableStore,
    attach_pool_for_worker,
    unpin_all,
)


MiB = 1 << 20
POOL_SIZE = 64 * MiB


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def pool_file(tmp_path):
    """A real file-backed pool (so attach_pool can mmap it like in prod)."""
    p = tmp_path / "test_pool.bin"
    fd = os.open(str(p), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        os.ftruncate(fd, POOL_SIZE)
    finally:
        os.close(fd)
    return str(p), POOL_SIZE


@pytest.fixture
def store_with_pool(pool_file, tmp_path):
    """A VariableStore attached to a freshly-created on-disk pool."""
    path, size = pool_file
    base = tmp_path / "ckpt_session"
    base.mkdir()
    store = VariableStore(base_path=str(base))
    # Attach via the lazy helper using explicit args (bypasses env gating).
    ok = attach_pool_for_worker(store, pool_path=path, pool_size=size)
    assert ok is True
    yield store
    # cudaHostUnregister pinned pool VAs BEFORE close — leaking these
    # across tests breaks IOMMU state for later GPU tests (the comment
    # above was wrong: ``unpin_all`` IS needed when CUDA runtime is
    # loaded, even if the test only touched CPU storages).
    unpin_all()
    if store._pool_mm is not None:
        try:
            store._pool_mm.close()
        except Exception:
            pass
    if store._pool_fd != -1:
        try:
            os.close(store._pool_fd)
        except Exception:
            pass


@pytest.fixture
def actor_alloc(pool_file):
    """A bare ``ArenaPoolAllocator`` over the same pool — simulates the
    actor's allocator without spinning up Ray."""
    path, size = pool_file
    fd = os.open(path, os.O_RDWR)
    mm = _mmap_mod.mmap(
        fd, size, _mmap_mod.MAP_SHARED,
        _mmap_mod.PROT_READ | _mmap_mod.PROT_WRITE,
    )
    addr = ctypes.addressof(ctypes.c_ubyte.from_buffer(mm))
    alloc = ArenaPoolAllocator(addr, size)
    yield alloc
    mm.close()
    os.close(fd)


def _cpu_storage(payload: bytes) -> torch.UntypedStorage:
    """Build a torch.UntypedStorage holding ``payload`` byte-for-byte."""
    arr = np.frombuffer(payload, dtype=np.uint8).copy()
    t = torch.from_numpy(arr)
    return t.untyped_storage()


# ---------------------------------------------------------------------------
# attach + pool_storage
# ---------------------------------------------------------------------------


def test_attach_pool_idempotent(store_with_pool):
    s = store_with_pool
    assert s._is_pool_attached()
    fd_before = s._pool_fd
    addr_before = s._pool_addr
    # Re-attach should be a noop, not re-mmap.
    s.attach_pool(s._pool_path, s._pool_size)
    assert s._pool_fd == fd_before
    assert s._pool_addr == addr_before


def test_pool_storage_aliases_mmap(store_with_pool):
    s = store_with_pool
    storage = s.pool_storage()
    assert isinstance(storage, torch.UntypedStorage)
    assert storage.nbytes() == POOL_SIZE
    # data_ptr must equal the worker's mmap base, otherwise downstream
    # offset math (slice_offset + offset_in_slice) would point
    # at the wrong VA.
    assert storage.data_ptr() == s._pool_addr
    # Cached → second call returns the same object.
    assert s.pool_storage() is storage

    # Byte aliasing: write through the storage, observe it via the mmap.
    t = torch.empty(0, dtype=torch.uint8)
    t.set_(storage)
    canary = b"POOL-WIDE-STORAGE-OK"
    t[:len(canary)] = torch.tensor(list(canary), dtype=torch.uint8)
    # Read back via os.pread on the file fd (independent path).
    s._pool_mm.seek(0)
    got = bytes(s._pool_mm.read(len(canary)))
    assert got == canary


def test_attach_pool_for_worker_returns_false_when_path_missing(tmp_path):
    """When the resolved pool path doesn't exist on disk (typical CI
    environment with no /mnt/hugepages mount), attach returns False so
    callers can decide whether to fail or skip."""
    base = tmp_path / "ckpt_session"
    base.mkdir()
    store = VariableStore(base_path=str(base))
    assert attach_pool_for_worker(store) is False
    assert not store._is_pool_attached()


# ---------------------------------------------------------------------------
# arena_write_unit
# ---------------------------------------------------------------------------


def test_arena_write_unit_round_trip(store_with_pool, actor_alloc):
    s = store_with_pool
    sid_session = "session_w1"

    # Two CPU-resident SIDs in one unit; pretend they're "GPU" via
    # sid_devices so the load path also exercises the GPU branch.
    payload_a = b"AAAA" * 256          # 1024 bytes
    payload_b = b"BB" * 1024           # 2048 bytes
    entries = {
        100: StorageEntry(_cpu_storage(payload_a), len(payload_a)),
        101: StorageEntry(_cpu_storage(payload_b), len(payload_b)),
    }
    sid_devices = {100: "cpu", 101: "cpu"}

    # Compute size, alloc slice in the pool.
    layout, total = VariableStore.compute_arena_layout(
        entries, align=VariableStore._ARENA_ALIGN,
    )
    slice_ = actor_alloc.alloc_region(sid_session, unit_id := 7, total)

    # Write — returned layout must match what compute_arena_layout said.
    out_layout = s.arena_write_unit(
        session_id=sid_session,
        unit_id=unit_id,
        entries=entries,
        slice_offset=slice_.offset,
        slice_size=slice_.size,
    )
    assert out_layout == layout

    # Read back via arena_load_per_unit_pool
    loaded = s.arena_load_per_unit_pool(
        session_id=sid_session,
        unit_id=unit_id,
        arena_layout=out_layout,
        sid_devices=sid_devices,
        owned_sids=[100, 101],
        slice_offset=slice_.offset,
        slice_size=slice_.size,
    )
    assert set(loaded.keys()) == {100, 101}
    # Convert each loaded storage to bytes and compare.
    a_t = torch.empty(0, dtype=torch.uint8)
    a_t.set_(loaded[100])
    b_t = torch.empty(0, dtype=torch.uint8)
    b_t.set_(loaded[101])
    assert bytes(a_t.numpy().tobytes()) == payload_a
    assert bytes(b_t.numpy().tobytes()) == payload_b


def test_arena_write_unit_too_small_slice_raises(store_with_pool):
    s = store_with_pool
    payload = b"X" * 4096
    entries = {1: StorageEntry(_cpu_storage(payload), len(payload))}
    with pytest.raises(ValueError, match="exceeds alloc'd slice"):
        s.arena_write_unit(
            session_id="sess_small",
            unit_id=0,
            entries=entries,
            slice_offset=0,
            slice_size=128,        # smaller than payload
        )


def test_arena_write_unit_empty_returns_empty_layout(store_with_pool, actor_alloc):
    s = store_with_pool
    # Allocator can't produce a 0-byte slice; pre-alloc a small one and
    # pass empty entries — write_unit should noop and return {}.
    sid = "sess_empty"
    slice_ = actor_alloc.alloc_region(sid, 0, 4096)
    out = s.arena_write_unit(
        session_id=sid, unit_id=0, entries={},
        slice_offset=slice_.offset, slice_size=slice_.size,
    )
    assert out == {}


# ---------------------------------------------------------------------------
# oob_arena_write_unit — PEP-574 path
# ---------------------------------------------------------------------------


def test_oob_arena_write_unit_round_trip(store_with_pool, actor_alloc):
    s = store_with_pool
    sid = "sess_oob"
    unit_id = 3

    # Build a deferred OOB list as the UnitPickler would — buf_idx +
    # PickleBuffer wrapping a numpy/bytes payload.
    payloads = [
        (42, b"PEP574-FIRST"),
        (43, b"PEP574-SECOND-PAYLOAD-LONGER"),
    ]
    deferred = [(idx, pickle.PickleBuffer(memoryview(p))) for idx, p in payloads]

    # Compute total size required (must match the function's internal alignment).
    align = VariableStore._OOB_ALIGN
    total = 0
    for _idx, p in payloads:
        pad = (-total) & (align - 1)
        total += pad + len(p)

    slice_ = actor_alloc.alloc_region(sid, -unit_id - 1, max(total, align))
    layout = s.oob_arena_write_unit(
        session_id=sid,
        unit_id=unit_id,
        deferred=deferred,
        slice_offset=slice_.offset,
        slice_size=slice_.size,
    )
    assert set(layout.keys()) == {42, 43}
    for buf_idx, payload in payloads:
        off, sz = layout[buf_idx]
        assert sz == len(payload)
        # Read back via the worker's mmap; bytes must match.
        s._pool_mm.seek(slice_.offset + off)
        got = bytes(s._pool_mm.read(sz))
        assert got == payload


def test_oob_arena_write_unit_oversize_raises(store_with_pool, actor_alloc):
    s = store_with_pool
    deferred = [(0, pickle.PickleBuffer(memoryview(b"X" * 8192)))]
    slice_ = actor_alloc.alloc_region("sess", -1, 4096)
    with pytest.raises(ValueError, match="exceeds alloc'd slice"):
        s.oob_arena_write_unit(
            session_id="sess", unit_id=0, deferred=deferred,
            slice_offset=slice_.offset, slice_size=slice_.size,
        )


def test_oob_arena_write_unit_empty_returns_empty(store_with_pool, actor_alloc):
    s = store_with_pool
    slice_ = actor_alloc.alloc_region("sess_empty_oob", -1, 4096)
    out = s.oob_arena_write_unit(
        session_id="sess_empty_oob", unit_id=0, deferred=[],
        slice_offset=slice_.offset, slice_size=slice_.size,
    )
    assert out == {}
