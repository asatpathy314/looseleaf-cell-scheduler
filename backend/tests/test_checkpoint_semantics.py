# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
from __future__ import annotations

import ctypes
import mmap as _mmap_mod
import os
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from looseleaf_backend.arena_pool import ArenaPoolAllocator
from looseleaf_backend.checkpoint import (
    ChunkedDirtyTracker,
    VariableStore,
    attach_pool_for_worker,
    restore_semantic_units,
    save_units_to_pool,
    unpin_all,
)
from looseleaf_backend.manifest import PersistenceManifest
from looseleaf_backend.unit_graph import save_semantic_units

_POOL_SIZE = 128 * (1 << 20)  # 128 MiB — fits the small models these tests save


class _LocalActor:
    """Minimal ArenaOwnerActor stand-in — direct allocator methods."""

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


class InMemoryTestObjectStore:
    def __init__(self) -> None:
        self._store: dict[str, bytes] = {}
        self._counter = 0

    def put(self, blob: bytes, pin_keys=None) -> str:
        key = f"blob_{self._counter}"
        self._counter += 1
        self._store[key] = blob
        return key

    def get(self, blob_ref: str, pin_key=None) -> bytes:
        return self._store[blob_ref]


@dataclass
class TrainerBundle:
    model: nn.Module
    optimizer: torch.optim.Optimizer
    config: dict[str, float]


@dataclass
class SemanticContext:
    store: VariableStore
    tracker: ChunkedDirtyTracker
    manifest: PersistenceManifest
    object_store: InMemoryTestObjectStore
    session_id: str
    actor: _LocalActor = None
    host_id: str = "local"
    _pool_mm: object = None
    _pool_fd: int = -1


CUDA_ONLY = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA checkpoint tests require an available GPU",
)


@pytest.fixture()
def semantic_context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> SemanticContext:
    monkeypatch.setenv(
        "LOOSELEAF_CHECKPOINT_ARENA_DIR",
        str(tmp_path / "arena"),
    )
    store = VariableStore(str(tmp_path / "store"))

    # Host pool: the production byte path (matches gpu_worker._pool_save).
    pool_path = tmp_path / "pool.bin"
    fd = os.open(str(pool_path), os.O_CREAT | os.O_RDWR, 0o600)
    os.ftruncate(fd, _POOL_SIZE)
    os.close(fd)
    assert attach_pool_for_worker(
        store, pool_path=str(pool_path), pool_size=_POOL_SIZE
    )
    # Prefault the worker's pool mapping (production pools are hugetlbfs,
    # pre-allocated; a tmpfs test pool is demand-faulted and cudaHostRegister
    # on unfaulted pages hangs).
    ctypes.memset(store._pool_addr, 0, _POOL_SIZE)
    fd2 = os.open(str(pool_path), os.O_RDWR)
    mm = _mmap_mod.mmap(
        fd2, _POOL_SIZE, _mmap_mod.MAP_SHARED,
        _mmap_mod.PROT_READ | _mmap_mod.PROT_WRITE,
    )
    addr = ctypes.addressof(ctypes.c_ubyte.from_buffer(mm))
    actor = _LocalActor(ArenaPoolAllocator(addr, _POOL_SIZE))
    # restore resolves its pool actor via get_arena_actor() (real Ray in
    # production); point it at the local mock so restore reads this pool.
    monkeypatch.setattr(
        "looseleaf_backend.arena_actor.get_arena_actor",
        lambda host_id=None: actor,
    )

    ctx = SemanticContext(
        store=store,
        tracker=ChunkedDirtyTracker(),
        manifest=PersistenceManifest.empty(),
        object_store=InMemoryTestObjectStore(),
        session_id="semantic-session",
        actor=actor,
        _pool_mm=mm,
        _pool_fd=fd2,
    )
    yield ctx
    try:
        ctx.store.delete_session(ctx.session_id)
    finally:
        unpin_all()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        try:
            mm.close()
        except BufferError:
            pass
        os.close(fd2)


def _do_training_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
) -> None:
    batch = torch.randn(4, 16, device="cuda")
    loss = model(batch).sum()
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()


def _persist_semantic_save(
    ctx: SemanticContext,
    *,
    globals_dict: dict[str, object],
    defs: list[str],
    refs: list[str],
    previous=None,
):
    result = save_semantic_units(
        globals_dict=globals_dict,
        defs=defs,
        refs=refs,
        manifest=ctx.manifest,
        shm_dir=ctx.store.shm_dir(ctx.session_id),
        object_store=ctx.object_store,
        shared_state=None if previous is None else previous.shared_state,
    )

    shared = result.shared_state
    ctx.manifest.key_to_sid.update(shared.key_to_sid)
    ctx.manifest.sid_devices.update(shared.sid_devices)
    if shared.storages:
        batch_items = []
        for key, entry in shared.storages.items():
            sid = shared.key_to_sid[f"{key[1]}_{key[0]}_{entry.nbytes}"]
            batch_items.append((sid, entry))
        dirty_batch = ctx.tracker.update_batch(batch_items)
        # Production byte path: write owned-SID slices into the host pool
        # (mirrors gpu_worker._pool_save), not the legacy on-disk arena.
        save_units_to_pool(
            ctx.session_id, ctx.store, shared, result.saved_units,
            ctx.manifest, ctx.actor, ctx.host_id,
            dirty_info=dirty_batch, redis_client=None,
        )
    return result


def _restore(ctx: SemanticContext, min_vars: set[str]):
    return restore_semantic_units(
        ctx.manifest,
        min_vars=min_vars,
        var_store=ctx.store,
        gpu_device="cuda:0",
        shm_dir=ctx.store.shm_dir(ctx.session_id),
        object_store=ctx.object_store,
        self_host_id=ctx.host_id,
    )


@CUDA_ONLY
def test_selective_restore_optimizer_pulls_model_dependency(
    semantic_context: SemanticContext,
) -> None:
    model = nn.Linear(16, 8).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    _do_training_step(model, optimizer)
    config = {"lr": 1e-3}
    trainer = TrainerBundle(model=model, optimizer=optimizer, config=config)

    globals_dict = {
        "model": model,
        "optimizer": optimizer,
        "config": config,
        "trainer": trainer,
    }

    first = _persist_semantic_save(
        semantic_context,
        globals_dict=globals_dict,
        defs=["model"],
        refs=[],
    )
    second = _persist_semantic_save(
        semantic_context,
        globals_dict=globals_dict,
        defs=["optimizer"],
        refs=["model"],
        previous=first,
    )
    _persist_semantic_save(
        semantic_context,
        globals_dict=globals_dict,
        defs=["config", "trainer"],
        refs=["model", "optimizer"],
        previous=second,
    )

    restored = _restore(semantic_context, {"optimizer"})

    # With ExternalRef blob-skip, model blob is not restored — only optimizer
    # is in globals_dict. Optimizer's param tensors are reconstructed from the
    # arena via SidResolver, not from model's unpickled memo.
    assert "optimizer" in restored.globals_dict
    restored_optimizer = restored.globals_dict["optimizer"]
    param = restored_optimizer.param_groups[0]["params"][0]
    assert param.shape == model.weight.shape
    assert torch.allclose(param.float().cpu(), model.weight.float().cpu(), atol=1e-6)


@CUDA_ONLY
def test_restore_trainer_pulls_dependencies_and_preserves_identity(
    semantic_context: SemanticContext,
) -> None:
    model = nn.Linear(16, 8).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    _do_training_step(model, optimizer)
    config = {"lr": 1e-3}
    trainer = TrainerBundle(model=model, optimizer=optimizer, config=config)

    globals_dict = {
        "model": model,
        "optimizer": optimizer,
        "config": config,
        "trainer": trainer,
    }

    first = _persist_semantic_save(
        semantic_context,
        globals_dict=globals_dict,
        defs=["model"],
        refs=[],
    )
    second = _persist_semantic_save(
        semantic_context,
        globals_dict=globals_dict,
        defs=["optimizer"],
        refs=["model"],
        previous=first,
    )
    _persist_semantic_save(
        semantic_context,
        globals_dict=globals_dict,
        defs=["config", "trainer"],
        refs=["model", "optimizer"],
        previous=second,
    )

    restored = _restore(semantic_context, {"trainer"})

    assert set(restored.globals_dict) == {"config", "model", "optimizer", "trainer"}
    restored_trainer = restored.globals_dict["trainer"]
    assert restored_trainer.model is restored.globals_dict["model"]
    assert restored_trainer.optimizer is restored.globals_dict["optimizer"]
    assert restored_trainer.config is restored.globals_dict["config"]


@CUDA_ONLY
def test_model_roundtrip_preserves_latest_weights_after_training(
    semantic_context: SemanticContext,
) -> None:
    torch.manual_seed(7)
    model = nn.Linear(16, 8).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    globals_dict = {"model": model}

    _do_training_step(model, optimizer)
    expected_weight = model.weight.detach().cpu().clone()

    _persist_semantic_save(
        semantic_context,
        globals_dict=globals_dict,
        defs=["model"],
        refs=[],
    )

    restored = _restore(semantic_context, {"model"})
    assert torch.allclose(
        restored.globals_dict["model"].weight.detach().cpu(),
        expected_weight,
    )


@CUDA_ONLY
def test_repickle_cpu_ref_refreshes_blob(
    semantic_context: SemanticContext,
) -> None:
    """A refs-only CPU unit is re-pickled every save: new blob, and the
    unit restores to its current value afterwards."""
    model = nn.Linear(16, 8).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    _do_training_step(model, optimizer)

    config = {"lr": 1e-3, "epochs": 10, "schedule": [0.1, 0.01]}

    globals_dict = {"model": model, "config": config}

    # Cell 1: save model (checkpoint) and config (ray)
    first = _persist_semantic_save(
        semantic_context,
        globals_dict=globals_dict,
        defs=["model", "config"],
        refs=[],
    )

    config_uid = semantic_context.manifest.root_to_unit.get("config")
    assert config_uid is not None
    config_entry = semantic_context.manifest.units[config_uid]
    assert config_entry.backend == "ray"
    old_blob_ref = config_entry.blob_ref

    # Cell 2: optimizer (def), model + config (refs)
    # config is ray ref → triggers _repickle_cpu_ref
    globals_dict["optimizer"] = optimizer
    second = _persist_semantic_save(
        semantic_context,
        globals_dict=globals_dict,
        defs=["optimizer"],
        refs=["model", "config"],
        previous=first,
    )

    # After re-pickle: blob_ref updated
    config_entry = semantic_context.manifest.units[config_uid]
    assert config_entry.blob_ref != old_blob_ref

    # Restore config and verify ObjRef resolution is correct
    restored = _restore(semantic_context, {"config"})
    assert "config" in restored.globals_dict
    rc = restored.globals_dict["config"]
    assert rc["lr"] == 1e-3
    assert rc["epochs"] == 10
    assert rc["schedule"] == [0.1, 0.01]

    # Restore optimizer (which also depends on model via ObjRef)
    restored2 = _restore(semantic_context, {"optimizer"})
    assert "optimizer" in restored2.globals_dict
    param = restored2.globals_dict["optimizer"].param_groups[0]["params"][0]
    assert param.shape == model.weight.shape


@CUDA_ONLY
def test_skippable_storages_preloaded_before_consumer_unpickle(
    semantic_context: SemanticContext,
) -> None:
    """Pre-loading skippable storages must happen before any unpickle.

    When restoring {optimizer}, model is blob-skippable. The model's arena
    storages must be available in SidResolver *before* optimizer is unpickled,
    regardless of iteration order. This test verifies no SID-not-found error.
    """
    model = nn.Linear(16, 8).cuda()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    _do_training_step(model, optimizer)

    first = _persist_semantic_save(
        semantic_context,
        globals_dict={"model": model},
        defs=["model"],
        refs=[],
    )
    _persist_semantic_save(
        semantic_context,
        globals_dict={"model": model, "optimizer": optimizer},
        defs=["optimizer"],
        refs=["model"],
        previous=first,
    )

    restored = _restore(semantic_context, {"optimizer"})
    assert "optimizer" in restored.globals_dict

    restored_param = restored.globals_dict["optimizer"].param_groups[0]["params"][0]
    assert restored_param.shape == model.weight.shape
    assert torch.allclose(
        restored_param.float().cpu(),
        model.weight.float().cpu(),
        atol=1e-6,
    )
