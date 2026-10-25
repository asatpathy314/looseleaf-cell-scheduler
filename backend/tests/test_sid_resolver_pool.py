"""ARENA_POOL_DESIGN Phase 3 Step C — pool arena_loader closure for SidResolver.

Verifies that ``_build_pool_arena_loader`` produces a callable that:

  - resolves a SID via ``manifest.units[uid].arena_layout`` + actor's
    ``pool_regions_for_session``
  - returns an ``UntypedStorage`` whose bytes match what was written
  - caches the actor's region map (one call per session)
  - returns ``None`` for unknown SIDs (caller falls back to legacy path)

CPU-only — the GPU branch (cudaHostRegister + DMA) is exercised by
``scripts/serverless/spike/arena_pool/spike_torch_storage_from_va.py``
and the integration smoke test in test_pool_e2e.py.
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
    StorageEntry,
    VariableStore,
    _build_pool_arena_loader,
    attach_pool_for_worker,
)
from looseleaf_backend.manifest import (
    PersistenceManifest,
    SemanticUnitEntry,
)


MiB = 1 << 20
POOL_SIZE = 16 * MiB


class _LocalActor:
    """Stand-in for a Ray ArenaOwnerActor in unit-test land. Wraps a
    direct ``ArenaPoolAllocator`` and exposes ``pool_regions_for_session``
    as a plain method (no ``.remote``).

    The closure factory probes for ``.remote``; absence routes it to
    the local-call branch."""

    def __init__(self, alloc: ArenaPoolAllocator) -> None:
        self._alloc = alloc
        self.calls = 0

    def pool_regions_for_session(self, sid: str) -> dict[int, tuple[int, int]]:
        self.calls += 1
        return {
            rid: (s.offset, s.size)
            for rid, s in self._alloc.regions_for_session(sid).items()
        }


@pytest.fixture
def pool_setup(tmp_path):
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

    yield store, actor, str(p)
    mm.close()
    os.close(fd2)
    if store._pool_mm is not None:
        store._pool_mm.close()
    if store._pool_fd != -1:
        os.close(store._pool_fd)


def _cpu_storage(payload: bytes) -> torch.UntypedStorage:
    arr = np.frombuffer(payload, dtype=np.uint8).copy()
    return torch.from_numpy(arr).untyped_storage()


def test_pool_arena_loader_returns_storage_for_known_sid(pool_setup):
    store, actor, _path = pool_setup
    sid_session = "sess-loader-1"

    payload = b"LOADED-VIA-ARENA-LOADER" + b"_" * 64
    entries = {77: StorageEntry(_cpu_storage(payload), len(payload))}
    layout, total = VariableStore.compute_arena_layout(entries)
    slice_ = actor._alloc.alloc_region(sid_session, unit_id := 4, total)
    written = store.arena_write_unit(
        session_id=sid_session, unit_id=unit_id, entries=entries,
        slice_offset=slice_.offset, slice_size=slice_.size,
    )

    manifest = PersistenceManifest.empty()
    entry = SemanticUnitEntry(
        unit_id=unit_id,
        root_names=["x"],
        backend="checkpoint",
        owned_sids=[77],
        arena_layout=written,
    )
    manifest.upsert_unit(entry)
    sid_devices = {77: "cpu"}

    loader = _build_pool_arena_loader(
        var_store=store, manifest=manifest, session_id=sid_session,
        actor_handle=actor, sid_devices=sid_devices,
    )

    storage = loader(77)
    assert storage is not None
    t = torch.empty(0, dtype=torch.uint8)
    t.set_(storage)
    assert bytes(t.numpy().tobytes()) == payload
    # Caller is expected to cache; the closure itself shouldn't hold
    # the storage past the call (that's SidResolver._storage_cache's job).
    # Region cache: a second resolve must not re-hit pool_regions_for_session.
    storage2 = loader(77)
    assert storage2 is not None
    assert actor.calls == 1


def test_pool_arena_loader_returns_none_for_unknown_sid(pool_setup):
    store, actor, _path = pool_setup
    manifest = PersistenceManifest.empty()
    loader = _build_pool_arena_loader(
        var_store=store, manifest=manifest, session_id="sess-empty",
        actor_handle=actor, sid_devices={},
    )
    assert loader(999) is None


def test_pool_arena_loader_skips_unit_without_layout(pool_setup):
    store, actor, _path = pool_setup
    manifest = PersistenceManifest.empty()
    # Unit exists, owns the SID, but arena_layout is None (legacy / Ray
    # backend). Loader must return None so caller falls back to legacy
    # arena_load_storages.
    manifest.upsert_unit(SemanticUnitEntry(
        unit_id=2, root_names=["y"], backend="ray",
        owned_sids=[55], arena_layout=None,
    ))
    loader = _build_pool_arena_loader(
        var_store=store, manifest=manifest, session_id="sess-mixed",
        actor_handle=actor, sid_devices={55: "cpu"},
    )
    assert loader(55) is None
