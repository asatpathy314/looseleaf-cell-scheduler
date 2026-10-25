"""ARENA_POOL_DESIGN Phase 3 Step E — per-unit OOB flush.

Validates ``flush_external_arenas_pool`` (the pool-path replacement for
``flush_external_arenas``):

  - PEP-574 buffers are bucketed by owning unit (``oob_range``)
  - each unit's buffers land in its OOB slice
    (``region_id = -unit_id - 1``)
  - re-saving one unit doesn't lose another unit's OOB bytes
    (the structural fix for the legacy ftruncate-rewrite bug noted in
    the design doc)
  - redefining a unit with a larger OOB slice triggers free + re-alloc

CPU-only — no Ray or GPU needed. Uses a stand-in actor that wraps a
direct ``ArenaPoolAllocator``.
"""
from __future__ import annotations

import ctypes
import mmap as _mmap_mod
import os
import pickle

import pytest

from looseleaf_backend.arena_pool import ArenaPoolAllocator
from looseleaf_backend.checkpoint import (
    SharedPicklerState,
    VariableStore,
    attach_pool_for_worker,
    flush_external_arenas_pool,
)
from looseleaf_backend.manifest import (
    PersistenceManifest,
    SemanticUnitEntry,
)


MiB = 1 << 20
POOL_SIZE = 16 * MiB


class _LocalActor:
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


def _pb(payload: bytes) -> "pickle.PickleBuffer":
    return pickle.PickleBuffer(memoryview(payload))


def _read_via_pool(store: VariableStore, actor: _LocalActor,
                   sid: str, unit_id: int, buf_idx: int) -> bytes:
    """Pull ``(buf_idx)``'s bytes from the pool slice for ``unit_id``."""
    regions = actor.pool_regions_for_session(sid)
    slice_off, slice_sz = regions[-unit_id - 1]
    # Need the layout — pull from manifest in caller; simpler here to
    # have caller pass the slice offset.
    raise NotImplementedError


def test_bucketing_assigns_buffers_to_owning_unit(env):
    """Each PEP-574 buffer goes to the OOB slice of the unit whose
    ``oob_range`` contains its buf_idx."""
    store, actor = env
    sid = "sess-bucket"

    # Unit 1 owns buf_idxs [10, 12); Unit 2 owns [12, 14).
    saved_units = {
        1: SemanticUnitEntry(
            unit_id=1, root_names=["a"], backend="checkpoint",
            oob_range=(10, 12),
        ),
        2: SemanticUnitEntry(
            unit_id=2, root_names=["b"], backend="checkpoint",
            oob_range=(12, 14),
        ),
    }
    manifest = PersistenceManifest.empty()
    manifest.upsert_unit(saved_units[1])
    manifest.upsert_unit(saved_units[2])

    shared = SharedPicklerState(prev_key_to_sid={})
    payloads = {
        10: b"unit1-buf10-AAAA",
        11: b"unit1-buf11-BBBBBBBB",
        12: b"unit2-buf12-CCCCCC",
        13: b"unit2-buf13-DDDD",
    }
    shared.deferred_oob = [(idx, _pb(p)) for idx, p in payloads.items()]

    flush_external_arenas_pool(
        sid, store, shared, saved_units, manifest, actor, host_id="local",
    )
    # Layout populated on entries
    assert saved_units[1].oob_layout is not None
    assert saved_units[2].oob_layout is not None
    assert set(saved_units[1].oob_layout.keys()) == {10, 11}
    assert set(saved_units[2].oob_layout.keys()) == {12, 13}
    assert saved_units[1].oob_host == "local"
    assert saved_units[2].oob_host == "local"
    # deferred_oob cleared
    assert shared.deferred_oob == []

    # Each unit lives in a separate region.
    regions = actor.pool_regions_for_session(sid)
    assert -1 - 1 in regions and -2 - 1 in regions
    # Bytes match.
    for uid in (1, 2):
        slice_off, _slice_sz = regions[-uid - 1]
        layout = saved_units[uid].oob_layout
        for buf_idx, (off, sz) in layout.items():
            store._pool_mm.seek(slice_off + off)
            assert bytes(store._pool_mm.read(sz)) == payloads[buf_idx]


def test_resaving_one_unit_preserves_others_oob(env):
    """Bug-fix witness: under the legacy ftruncate-rewrite, save unit A
    then save unit B without re-emitting A would zero A's OOB bytes.
    Per-unit slice colocation makes A's bytes survive."""
    store, actor = env
    sid = "sess-bug"
    a = SemanticUnitEntry(
        unit_id=1, root_names=["A"], backend="checkpoint",
        oob_range=(0, 1),
    )
    b = SemanticUnitEntry(
        unit_id=2, root_names=["B"], backend="checkpoint",
        oob_range=(1, 2),
    )
    manifest = PersistenceManifest.empty()
    manifest.upsert_unit(a)

    # Save 1: only unit A emits an OOB buffer.
    sa = SharedPicklerState(prev_key_to_sid={})
    sa.deferred_oob = [(0, _pb(b"BYTES-FROM-UNIT-A"))]
    flush_external_arenas_pool(
        sid, store, sa, {1: a}, manifest, actor, host_id="h",
    )
    a_layout_before = dict(a.oob_layout)
    regions_before = actor.pool_regions_for_session(sid)
    a_slice_off, _ = regions_before[-1 - 1]

    # Save 2: only unit B emits OOB; unit A is *not* in saved_units.
    manifest.upsert_unit(b)
    sb = SharedPicklerState(prev_key_to_sid={})
    sb.deferred_oob = [(1, _pb(b"BYTES-FROM-UNIT-B-payload"))]
    flush_external_arenas_pool(
        sid, store, sb, {2: b}, manifest, actor, host_id="h",
    )

    # Unit A's region & layout must be unchanged.
    regions_after = actor.pool_regions_for_session(sid)
    assert regions_after[-1 - 1] == regions_before[-1 - 1]
    assert a.oob_layout == a_layout_before

    # Unit A's bytes must still be readable.
    a_off_in_slice, a_sz = a.oob_layout[0]
    store._pool_mm.seek(a_slice_off + a_off_in_slice)
    assert bytes(store._pool_mm.read(a_sz)) == b"BYTES-FROM-UNIT-A"


def test_redefining_unit_grows_slice(env):
    """When a unit re-pickles with a bigger OOB total, its slice is freed
    and re-allocated; the previous layout is replaced."""
    store, actor = env
    sid = "sess-redef"
    u = SemanticUnitEntry(
        unit_id=7, root_names=["X"], backend="checkpoint",
        oob_range=(20, 21),
    )
    manifest = PersistenceManifest.empty()
    manifest.upsert_unit(u)

    s1 = SharedPicklerState(prev_key_to_sid={})
    s1.deferred_oob = [(20, _pb(b"small"))]
    flush_external_arenas_pool(
        sid, store, s1, {7: u}, manifest, actor, host_id="h",
    )
    first_slice = actor.pool_regions_for_session(sid)[-7 - 1]
    first_size = first_slice[1]

    # Now redefine with a much larger payload (forces free + realloc).
    u2 = SemanticUnitEntry(
        unit_id=7, root_names=["X"], backend="checkpoint",
        oob_range=(20, 22),
    )
    manifest.upsert_unit(u2)
    s2 = SharedPicklerState(prev_key_to_sid={})
    s2.deferred_oob = [
        (20, _pb(b"X" * 2048)),
        (21, _pb(b"Y" * 4096)),
    ]
    flush_external_arenas_pool(
        sid, store, s2, {7: u2}, manifest, actor, host_id="h",
    )
    second_slice = actor.pool_regions_for_session(sid)[-7 - 1]
    assert second_slice[1] >= 2048 + 4096
    assert second_slice[1] > first_size

    # Layout for new payloads.
    assert u2.oob_layout is not None
    assert set(u2.oob_layout.keys()) == {20, 21}


def test_buffer_with_no_owning_unit_is_dropped(env):
    """A deferred OOB whose buf_idx isn't in any unit's oob_range gets
    silently dropped — Phase 3 pool path requires a unit owner so
    cleanup-by-unit can release the bytes."""
    store, actor = env
    sid = "sess-orphan"
    u = SemanticUnitEntry(
        unit_id=0, root_names=["x"], backend="checkpoint",
        oob_range=(0, 1),
    )
    manifest = PersistenceManifest.empty()
    manifest.upsert_unit(u)

    shared = SharedPicklerState(prev_key_to_sid={})
    shared.deferred_oob = [
        (0, _pb(b"owned-by-unit-0")),
        (99, _pb(b"orphan")),  # no unit claims buf_idx=99
    ]
    flush_external_arenas_pool(
        sid, store, shared, {0: u}, manifest, actor, host_id="h",
    )
    assert u.oob_layout is not None
    assert set(u.oob_layout.keys()) == {0}
    assert shared.deferred_oob == []
