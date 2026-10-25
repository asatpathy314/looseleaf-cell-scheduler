"""ARENA_POOL_DESIGN Phase 3 Step F — end-to-end pool round-trip.

Wires the per-step pieces together: ``save_units_to_pool`` populates a
manifest entry's ``arena_layout`` (and ``flush_external_arenas_pool``
sets ``oob_layout``); the restore side reads the same fields and
arena_load_per_unit_pool reconstructs the SID storages byte-for-byte.

CPU-only — no Ray, no GPU. The CUDA pin/DMA path is covered by the
B.6 spike. The flag-off regression guard exercises the legacy
arena.bin / oob_arena.bin path with the pool unattached.
"""
from __future__ import annotations

import ctypes
import mmap as _mmap_mod
import os
import pickle

import numpy as np
import pytest
import torch

from looseleaf_backend.arena_pool import ArenaPoolAllocator
from looseleaf_backend.checkpoint import (
    SharedPicklerState,
    StorageEntry,
    VariableStore,
    attach_pool_for_worker,
    flush_external_arenas_pool,
    save_units_to_pool,
)
from looseleaf_backend.manifest import (
    PersistenceManifest,
    SemanticUnitEntry,
)


MiB = 1 << 20
POOL_SIZE = 32 * MiB


class _LocalActor:
    """Minimal stand-in for an ``ArenaOwnerActor`` — direct allocator
    methods (no ``.remote``)."""

    def __init__(self, alloc: ArenaPoolAllocator) -> None:
        self._alloc = alloc

    def pool_regions_for_session(self, sid: str):
        return {
            rid: (s.offset, s.size)
            for rid, s in self._alloc.regions_for_session(sid).items()
        }

    def pool_alloc_region(self, sid: str, region_id: int, nbytes: int):
        s = self._alloc.alloc_region(sid, region_id, nbytes)
        return (s.offset, s.size)

    def pool_free_region(self, sid: str, region_id: int) -> None:
        self._alloc.free_region(sid, region_id)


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
    actor = _LocalActor(ArenaPoolAllocator(addr, POOL_SIZE))
    yield store, actor
    mm.close()
    os.close(fd2)
    if store._pool_mm is not None:
        store._pool_mm.close()
    if store._pool_fd != -1:
        os.close(store._pool_fd)


def _build_storage(payload: bytes) -> torch.UntypedStorage:
    arr = np.frombuffer(payload, dtype=np.uint8).copy()
    return torch.from_numpy(arr).untyped_storage()


def _phys_key(sid: int, ptr: int, dev_idx: int, nbytes: int) -> str:
    return f"{dev_idx}_{ptr}_{nbytes}"


def test_pool_save_then_restore_roundtrip(env):
    """save_units_to_pool → arena_load_per_unit_pool yields identical bytes."""
    store, actor = env
    sid = "sess-e2e-1"

    # Two SIDs in unit 0, three in unit 1; all CPU-resident.
    payloads = {
        100: b"unit-0 sid-100 " + b"A" * 1000,
        101: b"unit-0 sid-101 " + b"B" * 200,
        200: b"unit-1 sid-200 " + b"C" * 4000,
        201: b"unit-1 sid-201 " + b"D" * 30,
        202: b"unit-1 sid-202 " + b"E" * 2048,
    }
    storages = {sid: _build_storage(p) for sid, p in payloads.items()}

    shared = SharedPicklerState(prev_key_to_sid={})
    for sid_n, st in storages.items():
        ptr = st.data_ptr()
        dev_idx = -1   # cpu
        nb = st.nbytes()
        ptr_key = (ptr, dev_idx)
        shared.storages[ptr_key] = StorageEntry(st, nb)
        shared.key_to_sid[_phys_key(sid_n, ptr, dev_idx, nb)] = sid_n

    saved_units = {
        0: SemanticUnitEntry(
            unit_id=0, root_names=["a"], backend="checkpoint",
            owned_sids=[100, 101],
        ),
        1: SemanticUnitEntry(
            unit_id=1, root_names=["b"], backend="checkpoint",
            owned_sids=[200, 201, 202],
        ),
    }
    manifest = PersistenceManifest.empty()
    for u in saved_units.values():
        manifest.upsert_unit(u)
    manifest.sid_devices = {n: "cpu" for n in payloads}

    save_units_to_pool(
        session_id=sid, store=store, shared=shared,
        saved_units=saved_units, manifest=manifest,
        actor_handle=actor, host_id="local",
    )

    # Each saved unit should have arena_layout matching its owned_sids.
    for uid, entry in saved_units.items():
        assert entry.arena_layout is not None
        assert set(entry.arena_layout.keys()) == set(entry.owned_sids)
        for sid_n, (off, nb) in entry.arena_layout.items():
            assert nb == len(payloads[sid_n])

    # Now restore each unit via arena_load_per_unit_pool.
    regions = actor.pool_regions_for_session(sid)
    for uid, entry in saved_units.items():
        slice_off, slice_sz = regions[uid]
        loaded = store.arena_load_per_unit_pool(
            session_id=sid, unit_id=uid,
            arena_layout=entry.arena_layout,
            sid_devices=manifest.sid_devices,
            owned_sids=entry.owned_sids,
            slice_offset=slice_off, slice_size=slice_sz,
        )
        assert set(loaded.keys()) == set(entry.owned_sids)
        for sid_n, st in loaded.items():
            t = torch.empty(0, dtype=torch.uint8)
            t.set_(st)
            assert bytes(t.numpy().tobytes()) == payloads[sid_n]


def test_pool_oob_save_then_restore_roundtrip(env):
    """flush_external_arenas_pool followed by manual restore from the
    pool slice yields the same PEP-574 bytes."""
    store, actor = env
    sid = "sess-e2e-oob"

    saved_units = {
        5: SemanticUnitEntry(
            unit_id=5, root_names=["x"], backend="checkpoint",
            oob_range=(0, 2),
        ),
        6: SemanticUnitEntry(
            unit_id=6, root_names=["y"], backend="checkpoint",
            oob_range=(2, 3),
        ),
    }
    manifest = PersistenceManifest.empty()
    for u in saved_units.values():
        manifest.upsert_unit(u)

    payloads = {
        0: b"unit5 buf0 " + b"alpha" * 64,
        1: b"unit5 buf1 " + b"beta" * 32,
        2: b"unit6 buf2 " + b"gamma" * 16,
    }
    shared = SharedPicklerState(prev_key_to_sid={})
    shared.deferred_oob = [
        (idx, pickle.PickleBuffer(memoryview(p)))
        for idx, p in payloads.items()
    ]

    flush_external_arenas_pool(
        sid, store, shared, saved_units, manifest, actor, host_id="local",
    )

    regions = actor.pool_regions_for_session(sid)
    for uid, entry in saved_units.items():
        oob_slice_off, oob_slice_sz = regions[-uid - 1]
        for buf_idx, (off, sz) in entry.oob_layout.items():
            store._pool_mm.seek(oob_slice_off + off)
            assert bytes(store._pool_mm.read(sz)) == payloads[buf_idx]


def test_save_with_pool_unattached_raises(tmp_path):
    """Calling save_units_to_pool without attaching the pool first must
    fail loudly — silent fallback would lose the data."""
    base = tmp_path / "ckpt"
    base.mkdir()
    store = VariableStore(base_path=str(base))
    # Don't attach.
    shared = SharedPicklerState(prev_key_to_sid={})
    shared.storages = {}
    manifest = PersistenceManifest.empty()
    actor = object()    # unused — should fail before touching the actor
    with pytest.raises(RuntimeError, match="pool not attached"):
        save_units_to_pool(
            session_id="x", store=store, shared=shared,
            saved_units={}, manifest=manifest,
            actor_handle=actor, host_id="local",
        )


def test_pool_reuses_slice_when_size_fits(env):
    """A unit re-saved with the same total size reuses its existing
    region (no free + re-alloc churn)."""
    store, actor = env
    sid = "sess-reuse"

    payload = b"P" * 512
    st = _build_storage(payload)
    shared = SharedPicklerState(prev_key_to_sid={})
    ptr_key = (st.data_ptr(), -1)
    shared.storages[ptr_key] = StorageEntry(st, st.nbytes())
    shared.key_to_sid[_phys_key(42, st.data_ptr(), -1, st.nbytes())] = 42

    u = SemanticUnitEntry(
        unit_id=3, root_names=["z"], backend="checkpoint",
        owned_sids=[42],
    )
    manifest = PersistenceManifest.empty()
    manifest.upsert_unit(u)
    manifest.sid_devices = {42: "cpu"}

    save_units_to_pool(
        sid, store, shared, {3: u}, manifest, actor, host_id="local",
    )
    region_first = actor.pool_regions_for_session(sid)[3]

    # Re-save with same size — must NOT re-alloc.
    save_units_to_pool(
        sid, store, shared, {3: u}, manifest, actor, host_id="local",
    )
    region_second = actor.pool_regions_for_session(sid)[3]
    assert region_first == region_second


def test_refs_only_dirty_path_writes_through_pool(env):
    """The steady-state finetune case: ``model`` is refs_only (its var
    binding wasn't reassigned), so it's NOT in saved_units this round.
    Its underlying Storage's bytes changed (dirty_info says chunk 0
    is dirty). save_units_to_pool must reuse the existing slice +
    arena_layout and chunk-write the new bytes.

    Witnesses the bug we caught while writing this: the previous
    save_units_to_pool only iterated saved_units, completely missing
    refs_only units with dirty SIDs.
    """
    from looseleaf_backend.checkpoint import ChunkedDirtyTracker
    store, actor = env
    sid = "sess-refs-dirty"
    CB = ChunkedDirtyTracker.CHUNK_BYTES

    # First save: unit 4 holds SID 50 (2 chunks of byte 'a').
    nbytes = 2 * CB
    pay_v1 = b"a" * nbytes
    st_v1 = _build_storage(pay_v1)
    shared = SharedPicklerState(prev_key_to_sid={})
    shared.storages[(st_v1.data_ptr(), -1)] = StorageEntry(st_v1, nbytes)
    shared.key_to_sid[_phys_key(50, st_v1.data_ptr(), -1, nbytes)] = 50

    u = SemanticUnitEntry(
        unit_id=4, root_names=["model"], backend="checkpoint",
        owned_sids=[50],
    )
    manifest = PersistenceManifest.empty()
    manifest.upsert_unit(u)
    manifest.sid_devices = {50: "cpu"}

    # First save — fresh slice.
    save_units_to_pool(
        sid, store, shared, {4: u}, manifest, actor, host_id="h",
        dirty_info={50: None},
    )
    assert u.arena_layout is not None
    layout_after_first = dict(u.arena_layout)
    slice_off, _ = actor.pool_regions_for_session(sid)[4]
    off50, _n50 = layout_after_first[50]
    # Sanity: 'a' in slice.
    store._pool_mm.seek(slice_off + off50)
    assert bytes(store._pool_mm.read(32)) == b"a" * 32

    # Second save: mutate Storage in memory (chunk 1 → 'X'), classify
    # as refs_only (saved_units = {}). dirty_info says SID 50 chunk 1.
    pay_v2 = b"a" * CB + b"X" * CB
    st_v2 = _build_storage(pay_v2)
    shared2 = SharedPicklerState(prev_key_to_sid={})
    shared2.storages[(st_v2.data_ptr(), -1)] = StorageEntry(st_v2, nbytes)
    shared2.key_to_sid[_phys_key(50, st_v2.data_ptr(), -1, nbytes)] = 50

    save_units_to_pool(
        sid, store, shared2, {}, manifest, actor, host_id="h",
        dirty_info={50: [1]},   # only chunk 1 dirty
    )
    # arena_layout unchanged (slice + offsets preserved).
    assert u.arena_layout == layout_after_first
    # Bytes: chunk 0 still 'a', chunk 1 now 'X'.
    store._pool_mm.seek(slice_off + off50)
    assert bytes(store._pool_mm.read(32)) == b"a" * 32, (
        "chunk 0 was unnecessarily rewritten"
    )
    store._pool_mm.seek(slice_off + off50 + CB)
    assert bytes(store._pool_mm.read(32)) == b"X" * 32, (
        "dirty chunk wasn't written"
    )


def test_refs_only_clean_skips_write_entirely(env):
    """When dirty_info reports SID clean ([]), save_units_to_pool
    leaves the slice bytes untouched even though the in-memory
    Storage now contains different bytes."""
    store, actor = env
    sid = "sess-refs-clean"
    CB = 2 * 1024 * 1024

    nbytes = CB
    pay_v1 = b"o" * nbytes
    st_v1 = _build_storage(pay_v1)
    shared = SharedPicklerState(prev_key_to_sid={})
    shared.storages[(st_v1.data_ptr(), -1)] = StorageEntry(st_v1, nbytes)
    shared.key_to_sid[_phys_key(60, st_v1.data_ptr(), -1, nbytes)] = 60

    u = SemanticUnitEntry(
        unit_id=5, root_names=["mdl"], backend="checkpoint",
        owned_sids=[60],
    )
    manifest = PersistenceManifest.empty()
    manifest.upsert_unit(u)
    manifest.sid_devices = {60: "cpu"}

    save_units_to_pool(
        sid, store, shared, {5: u}, manifest, actor, host_id="h",
        dirty_info={60: None},
    )
    slice_off, _ = actor.pool_regions_for_session(sid)[5]
    off60, n60 = u.arena_layout[60]
    store._pool_mm.seek(slice_off + off60)
    assert bytes(store._pool_mm.read(32)) == b"o" * 32

    # Refs-only round: storage is "mutated" in memory but tracker says clean.
    pay_v2 = b"#" * nbytes
    st_v2 = _build_storage(pay_v2)
    shared2 = SharedPicklerState(prev_key_to_sid={})
    shared2.storages[(st_v2.data_ptr(), -1)] = StorageEntry(st_v2, nbytes)
    shared2.key_to_sid[_phys_key(60, st_v2.data_ptr(), -1, nbytes)] = 60

    save_units_to_pool(
        sid, store, shared2, {}, manifest, actor, host_id="h",
        dirty_info={60: []},    # clean
    )
    # Bytes in slice unchanged.
    store._pool_mm.seek(slice_off + off60)
    assert bytes(store._pool_mm.read(32)) == b"o" * 32, (
        "clean SID was rewritten; the per-SID skip optimization is broken"
    )


def test_refs_only_with_dropped_sid_does_not_raise(env):
    """A unit's live storages may shrink between saves: framework /
    Python GC can release a storage that was tracked at first save but
    is no longer reachable at second save. ``arena_write_unit`` must
    handle "sid in layout but not in entries" by skipping the write
    while preserving the layout entry — the old bytes from the first
    save's full DMA are still in the slice, and the pickle blob from
    the original save still references the SID via ``persistent_id``,
    so dropping the layout entry would break ``arena_load_per_unit_pool``
    on restore.

    Witnesses the production-observed Qwen2.5-3B SID-436 mismatch (an
    earlier filter-only fix sidestepped the save-time KeyError but
    silently corrupted restore by erasing the layout entry).
    """
    from looseleaf_backend.checkpoint import ChunkedDirtyTracker
    store, actor = env
    sid = "sess-drop"
    CB = ChunkedDirtyTracker.CHUNK_BYTES

    # First save: unit 7 owns [70, 71, 72]. All live.
    nb = CB    # 2 MiB each — small but exercises one full chunk
    payloads = {
        70: b"7" * nb,
        71: b"D" * nb,    # this one will "vanish" before second save
        72: b"9" * nb,
    }
    storages = {n: _build_storage(p) for n, p in payloads.items()}
    shared = SharedPicklerState(prev_key_to_sid={})
    for n, st in storages.items():
        shared.storages[(st.data_ptr(), -1)] = StorageEntry(st, nb)
        shared.key_to_sid[_phys_key(n, st.data_ptr(), -1, nb)] = n

    u = SemanticUnitEntry(
        unit_id=7, root_names=["model"], backend="checkpoint",
        owned_sids=[70, 71, 72],
    )
    manifest = PersistenceManifest.empty()
    manifest.upsert_unit(u)
    manifest.sid_devices = {n: "cpu" for n in payloads}

    save_units_to_pool(
        sid, store, shared, {7: u}, manifest, actor, host_id="h",
        dirty_info={n: None for n in payloads},
    )
    layout_after_first = dict(u.arena_layout)
    assert set(layout_after_first.keys()) == {70, 71, 72}

    # Second save: sid 71 disappears from shared.storages (simulating
    # framework-internal buffer release between forwards). sid 70 + 72
    # still live but with dirty chunks.
    pay_v2 = {
        70: b"X" * nb,
        72: b"Y" * nb,
    }
    storages_v2 = {n: _build_storage(p) for n, p in pay_v2.items()}
    shared2 = SharedPicklerState(prev_key_to_sid={})
    for n, st in storages_v2.items():
        shared2.storages[(st.data_ptr(), -1)] = StorageEntry(st, nb)
        shared2.key_to_sid[_phys_key(n, st.data_ptr(), -1, nb)] = n
    # NOTE: no entry for sid 71 — it dropped out of the worker's
    # storage tracker even though manifest.units[7].owned_sids still
    # lists it from the first save.

    # refs_only path: saved_units = {} (unit not re-pickled this round).
    # dirty_info naming 70 and 72 (the still-live sids) so
    # refs_only_with_dirty fires for unit 7.
    save_units_to_pool(
        sid, store, shared2, {}, manifest, actor, host_id="h",
        dirty_info={70: [0], 72: [0]},
    )

    # Drop-case fix v2: arena_layout PRESERVES sid 71's entry. Its
    # bytes from the first-save full DMA are still in-slice; restore
    # must be able to resolve sid 71 to satisfy the pickle blob's
    # persistent_load. Pre-v1-fix this call raised KeyError: 71;
    # post-v1-fix the entry was erased and unpickling broke at restore.
    assert 71 in u.arena_layout, (
        "dropped sid 71 must remain in arena_layout so restore can "
        "resolve it (old bytes still live in slice from first save)"
    )
    assert set(u.arena_layout.keys()) == {70, 71, 72}
    # All sids' offsets are preserved (stable_pos optimization still
    # works for survivors; dropped sid carries its first-save offset).
    assert u.arena_layout[70] == layout_after_first[70]
    assert u.arena_layout[71] == layout_after_first[71]
    assert u.arena_layout[72] == layout_after_first[72]

    # Restore-side check: arena_load_per_unit_pool can resolve all
    # three sids, and the dropped sid (71) gets its first-save bytes
    # back — the bytes that the pickle blob's persistent_load expects.
    regions = actor.pool_regions_for_session(sid)
    slice_off, slice_sz = regions[7]
    loaded = store.arena_load_per_unit_pool(
        session_id=sid, unit_id=7,
        arena_layout=u.arena_layout,
        sid_devices=manifest.sid_devices,
        owned_sids=[70, 71, 72],
        slice_offset=slice_off, slice_size=slice_sz,
    )
    assert set(loaded.keys()) == {70, 71, 72}
    # sid 71's bytes should match the FIRST save (since second save
    # didn't have a source for it; old slice bytes preserved).
    got_71 = bytes(loaded[71][:nb])
    assert got_71 == payloads[71], (
        "dropped sid 71's restored bytes must match the first-save "
        "payload (preserved in slice)"
    )


def test_dead_unit_region_freed(env):
    """docs/design/08 §Wave-3 Part C: a unit GC'd from the manifest has its
    pool region reclaimed by the next save (the lazy manifest-diff pass)."""
    store, actor = env
    sid = "sess-gc-region"
    payloads = {100: b"u0-" + b"A" * 500, 200: b"u1-" + b"B" * 500}
    storages = {s: _build_storage(p) for s, p in payloads.items()}
    shared = SharedPicklerState(prev_key_to_sid={})
    for sn, st in storages.items():
        ptr, dev, nb = st.data_ptr(), -1, st.nbytes()
        shared.storages[(ptr, dev)] = StorageEntry(st, nb)
        shared.key_to_sid[_phys_key(sn, ptr, dev, nb)] = sn
    u0 = SemanticUnitEntry(0, ["a"], "checkpoint", owned_sids=[100])
    u1 = SemanticUnitEntry(1, ["b"], "checkpoint", owned_sids=[200])
    m = PersistenceManifest.empty()
    m.upsert_unit(u0)
    m.upsert_unit(u1)
    m.sid_devices = {100: "cpu", 200: "cpu"}
    save_units_to_pool(
        session_id=sid, store=store, shared=shared,
        saved_units={0: u0, 1: u1}, manifest=m, actor_handle=actor, host_id="local",
    )
    regions = actor.pool_regions_for_session(sid)
    assert 0 in regions and 1 in regions

    # unit 1 is GC'd — remove it from the manifest (what gc_units does).
    del m.units[1]
    save_units_to_pool(
        session_id=sid, store=store, shared=shared,
        saved_units={0: u0}, manifest=m, actor_handle=actor, host_id="local",
    )
    regions2 = actor.pool_regions_for_session(sid)
    assert 0 in regions2 and 1 not in regions2   # unit 1's region reclaimed
