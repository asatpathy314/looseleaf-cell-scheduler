# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""Tensors leave the ObjRef system (docs/design/08 §Wave-2).

A storage shared across units (a model parameter referenced by an
optimizer) is addressed by SID, not ObjRef: the owner writes the bytes
(``owned_sids``), consumers merely reference them (``referenced_sids``),
restore DMAs the region closure and canonicalises so the consumer's tensor
IS the owner's. Behavioural tests over the real save → arena → restore path;
CUDA-only (SIDs + arena DMA need a GPU).
"""
from __future__ import annotations

import ctypes
import mmap as _mmap_mod
import os
from dataclasses import dataclass
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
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
from looseleaf_backend.manifest import ObjRef, PersistenceManifest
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

CUDA_ONLY = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="tensor-identity tests need a GPU"
)


class MyTensor(torch.Tensor):
    """A trivial tensor subclass — pickles via ``_rebuild_from_type_v2``."""
    pass


class InMemoryObjectStore:
    def __init__(self) -> None:
        self._d: dict[str, bytes] = {}
        self._n = 0

    def put(self, blob: bytes, pin_keys=None) -> str:
        k = f"b{self._n}"
        self._n += 1
        self._d[k] = blob
        return k

    def get(self, ref: str, pin_key=None) -> bytes:
        return self._d[ref]


@dataclass
class Ctx:
    store: VariableStore
    tracker: ChunkedDirtyTracker
    manifest: PersistenceManifest
    object_store: InMemoryObjectStore
    actor: _LocalActor
    host_id: str = "local"
    session_id: str = "tid-session"
    _pool_mm: object = None
    _pool_fd: int = -1


@pytest.fixture()
def ctx(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LOOSELEAF_CHECKPOINT_ARENA_DIR", str(tmp_path / "arena"))
    store = VariableStore(str(tmp_path / "store"))

    # Host pool: the production byte path (matches gpu_worker._pool_save).
    pool_path = tmp_path / "pool.bin"
    fd = os.open(str(pool_path), os.O_CREAT | os.O_RDWR, 0o600)
    os.ftruncate(fd, _POOL_SIZE)
    os.close(fd)
    assert attach_pool_for_worker(
        store, pool_path=str(pool_path), pool_size=_POOL_SIZE
    )
    # Prefault the worker's pool mapping. Production pools live on hugetlbfs
    # (pages pre-allocated at mount); a tmpfs test pool is demand-faulted, and
    # cudaHostRegister on unfaulted pages hangs. Touch every page via the
    # worker's own VA so its PTEs are present before the per-slice pin.
    ctypes.memset(store._pool_addr, 0, _POOL_SIZE)
    fd2 = os.open(str(pool_path), os.O_RDWR)
    mm = _mmap_mod.mmap(
        fd2, _POOL_SIZE, _mmap_mod.MAP_SHARED,
        _mmap_mod.PROT_READ | _mmap_mod.PROT_WRITE,
    )
    addr = ctypes.addressof(ctypes.c_ubyte.from_buffer(mm))
    actor = _LocalActor(ArenaPoolAllocator(addr, _POOL_SIZE))
    # restore_semantic_units resolves its pool actor via get_arena_actor()
    # (a real Ray actor in production); point it at the local mock so the
    # restore reads regions from this same pool without Ray.
    monkeypatch.setattr(
        "looseleaf_backend.arena_actor.get_arena_actor",
        lambda host_id=None: actor,
    )

    c = Ctx(
        store=store,
        tracker=ChunkedDirtyTracker(),
        manifest=PersistenceManifest.empty(),
        object_store=InMemoryObjectStore(),
        actor=actor,
        _pool_mm=mm,
        _pool_fd=fd2,
    )
    yield c
    try:
        c.store.delete_session(c.session_id)
    finally:
        unpin_all()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        try:
            mm.close()
        except BufferError:
            pass
        os.close(fd2)


def _save(ctx: Ctx, *, globals_dict, defs, refs, previous=None):
    result = save_semantic_units(
        globals_dict=globals_dict, defs=defs, refs=refs,
        manifest=ctx.manifest, shm_dir=ctx.store.shm_dir(ctx.session_id),
        object_store=ctx.object_store,
        shared_state=None if previous is None else previous.shared_state,
    )
    shared = result.shared_state
    ctx.manifest.key_to_sid.update(shared.key_to_sid)
    ctx.manifest.sid_devices.update(shared.sid_devices)
    if shared.storages:
        batch = [
            (shared.key_to_sid[f"{k[1]}_{k[0]}_{e.nbytes}"], e)
            for k, e in shared.storages.items()
        ]
        dirty_batch = ctx.tracker.update_batch(batch)
        # Production byte path: write owned-SID slices into the host pool
        # (mirrors gpu_worker._pool_save), instead of the legacy on-disk arena.
        save_units_to_pool(
            ctx.session_id, ctx.store, shared, result.saved_units,
            ctx.manifest, ctx.actor, ctx.host_id,
            dirty_info=dirty_batch, redis_client=None,
        )
    return result


def _restore(ctx: Ctx, min_vars):
    return restore_semantic_units(
        ctx.manifest, min_vars=set(min_vars), var_store=ctx.store,
        gpu_device="cuda:0", shm_dir=ctx.store.shm_dir(ctx.session_id),
        object_store=ctx.object_store, self_host_id=ctx.host_id,
    )


def _train(model, opt):
    x = torch.randn(4, 16, device="cuda")
    model(x).sum().backward()
    opt.step()
    opt.zero_grad()


@CUDA_ONLY
class TestTensorIdentity:
    def _model_opt(self):
        model = nn.Sequential(nn.Linear(16, 16), nn.Linear(16, 4)).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        _train(model, opt)
        return model, opt

    def test_no_objref_owned_referenced_split(self, ctx) -> None:
        model, opt = self._model_opt()
        _save(ctx, globals_dict={"model": model}, defs=["model"], refs=[])
        r = _save(ctx, globals_dict={"model": model, "optimizer": opt},
                  defs=["optimizer"], refs=["model"])
        me = ctx.manifest.unit_of("model")
        oe = ctx.manifest.unit_of("optimizer")
        # tensor sharing is by SID, never ObjRef
        assert [i for i in oe.imports if isinstance(i, ObjRef)] == []
        assert oe.referenced_sids
        assert set(oe.referenced_sids) <= set(me.owned_sids or [])
        # exclusive ownership: no storage written by two units
        assert not (set(oe.owned_sids or []) & set(me.owned_sids or []))

    def test_optimizer_only_restore_skips_model_blob(self, ctx) -> None:
        model, opt = self._model_opt()
        w = model[0].weight.detach().float().cpu().clone()
        exp = opt.state[model[0].weight]["exp_avg"].detach().float().cpu().clone()
        _save(ctx, globals_dict={"model": model}, defs=["model"], refs=[])
        _save(ctx, globals_dict={"model": model, "optimizer": opt},
              defs=["optimizer"], refs=["model"])
        m2 = PersistenceManifest.from_json(ctx.manifest.to_json())
        ctx.manifest = m2
        r = _restore(ctx, {"optimizer"})
        # region closure: the model's blob is NOT unpickled
        assert "model" not in r.globals_dict
        ro = r.globals_dict["optimizer"]
        rp = ro.param_groups[0]["params"][0]
        assert torch.allclose(rp.detach().float().cpu(), w)          # bytes via referenced SID
        rexp = list(ro.state.values())[0]["exp_avg"]
        assert torch.allclose(rexp.detach().float().cpu(), exp)      # owned optimizer state

    def test_optimizer_param_is_model_param(self, ctx) -> None:
        model, opt = self._model_opt()
        _save(ctx, globals_dict={"model": model}, defs=["model"], refs=[])
        _save(ctx, globals_dict={"model": model, "optimizer": opt},
              defs=["optimizer"], refs=["model"])
        m2 = PersistenceManifest.from_json(ctx.manifest.to_json())
        ctx.manifest = m2
        r = _restore(ctx, {"model", "optimizer"})
        rm_w = r.globals_dict["model"][0].weight
        ro_p = r.globals_dict["optimizer"].param_groups[0]["params"][0]
        # canonical cache: same storage → same Parameter object
        assert ro_p is rm_w
        assert isinstance(ro_p, nn.Parameter)

    def test_buffer_survives(self, ctx) -> None:
        # BatchNorm running_mean/var are registered buffers (nn.Buffer),
        # exercising the buffer reconstructor path.
        model = nn.Sequential(nn.Linear(16, 16), nn.BatchNorm1d(16)).cuda()
        model.train()
        model(torch.randn(8, 16, device="cuda")).sum().backward()
        rm = model[1].running_mean.detach().float().cpu().clone()
        _save(ctx, globals_dict={"model": model}, defs=["model"], refs=[])
        m2 = PersistenceManifest.from_json(ctx.manifest.to_json())
        ctx.manifest = m2
        r = _restore(ctx, {"model"})
        assert torch.allclose(
            r.globals_dict["model"][1].running_mean.detach().float().cpu(), rm
        )

    def test_shared_param_within_unit_is_one_object(self, ctx) -> None:
        # Weight tying: two module attributes are the SAME Parameter; after
        # restore they must remain one object (canonical within a unit).
        class Tied(nn.Module):
            def __init__(self):
                super().__init__()
                self.a = nn.Linear(16, 16)
                self.b = nn.Linear(16, 16)
                self.b.weight = self.a.weight   # tie
        model = Tied().cuda()
        _save(ctx, globals_dict={"model": model}, defs=["model"], refs=[])
        m2 = PersistenceManifest.from_json(ctx.manifest.to_json())
        ctx.manifest = m2
        r = _restore(ctx, {"model"})
        rm = r.globals_dict["model"]
        assert rm.a.weight is rm.b.weight

    def test_float8_roundtrip_v3(self, ctx) -> None:
        # float8 pickles via _rebuild_tensor_v3 (untyped storage, dtype arg).
        x = (torch.randn(32, device="cuda") * 4).to(torch.float8_e4m3fn)
        holder = nn.Module()
        holder.register_buffer("w", x)
        _save(ctx, globals_dict={"holder": holder}, defs=["holder"], refs=[])
        m2 = PersistenceManifest.from_json(ctx.manifest.to_json())
        ctx.manifest = m2
        r = _restore(ctx, {"holder"})
        rw = r.globals_dict["holder"].w
        assert rw.dtype == torch.float8_e4m3fn
        # bitwise-exact via the raw bytes (float8 has no allclose-friendly cast)
        assert torch.equal(rw.view(torch.uint8).cpu(), x.view(torch.uint8).cpu())

    def test_tensor_subclass_roundtrip_from_type_v2(self, ctx) -> None:
        x = MyTensor(torch.randn(16, device="cuda"))
        holder = {"t": x}
        _save(ctx, globals_dict={"holder": holder}, defs=["holder"], refs=[])
        m2 = PersistenceManifest.from_json(ctx.manifest.to_json())
        ctx.manifest = m2
        r = _restore(ctx, {"holder"})
        rt = r.globals_dict["holder"]["t"]
        assert type(rt) is MyTensor                              # subclass preserved
        assert torch.allclose(rt.float().cpu(), x.float().cpu())

    def test_subclass_shared_across_units_is_one_object(self, ctx) -> None:
        # A subclass tensor referenced by two units must canonicalise to one
        # object (the from_type_v2 wrapper keys the inner tensor, not func).
        x = MyTensor(torch.randn(16, device="cuda"))
        a = {"t": x}
        _save(ctx, globals_dict={"a": a}, defs=["a"], refs=[])
        b = {"same": x}
        _save(ctx, globals_dict={"a": a, "b": b}, defs=["b"], refs=["a"])
        m2 = PersistenceManifest.from_json(ctx.manifest.to_json())
        ctx.manifest = m2
        r = _restore(ctx, {"a", "b"})
        assert r.globals_dict["a"]["t"] is r.globals_dict["b"]["same"]
        assert type(r.globals_dict["a"]["t"]) is MyTensor


@CUDA_ONLY
class TestFuAGpu:
    """docs/design/08 §Wave-3 Part A on GPU: a referenced GPU unit's
    skeleton mutations and in-place tensor writes both persist."""

    def test_model_eval_skeleton_persists(self, ctx) -> None:
        model = nn.Sequential(nn.Linear(16, 16), nn.Dropout(0.5)).cuda()
        model.train()
        _save(ctx, globals_dict={"model": model}, defs=["model"], refs=[])
        assert model.training
        # flip to eval IN PLACE, in a cell that only refs model
        model.eval()
        _save(ctx, globals_dict={"model": model}, defs=[], refs=["model"])
        m2 = PersistenceManifest.from_json(ctx.manifest.to_json())
        ctx.manifest = m2
        r = _restore(ctx, {"model"})
        # the eval() flag (a skeleton/structure change, not bytes) survived
        assert not r.globals_dict["model"].training
        assert not any(sm.training for sm in r.globals_dict["model"].modules())

    def test_optimizer_updates_model_param_bytes(self, ctx) -> None:
        model = nn.Sequential(nn.Linear(16, 16), nn.Linear(16, 4)).cuda()
        opt = torch.optim.SGD(model.parameters(), lr=0.5)
        _save(ctx, globals_dict={"model": model}, defs=["model"], refs=[])
        _save(ctx, globals_dict={"model": model, "optimizer": opt},
              defs=["optimizer"], refs=["model"])
        w_before = model[0].weight.detach().float().cpu().clone()

        # Fresh worker: restore ONLY the optimizer (model blob skipped), take
        # a step that updates the model params in place through the shared
        # storage, then save (refs=optimizer) and restore the model elsewhere.
        m2 = PersistenceManifest.from_json(ctx.manifest.to_json())
        ctx.manifest = m2
        r = _restore(ctx, {"optimizer"})
        ro = r.globals_dict["optimizer"]
        rp = ro.param_groups[0]["params"][0]
        # fabricate a gradient and step → in-place param update
        rp.grad = torch.ones_like(rp)
        ro.step()
        w_after = rp.detach().float().cpu().clone()
        assert not torch.allclose(w_after, w_before)          # actually changed

        _save(ctx, globals_dict=r.globals_dict, defs=[], refs=["optimizer"])
        m3 = PersistenceManifest.from_json(ctx.manifest.to_json())
        ctx.manifest = m3
        r2 = _restore(ctx, {"model"})
        # the model's stored param bytes reflect the optimizer's in-place step
        assert torch.allclose(
            r2.globals_dict["model"][0].weight.detach().float().cpu(), w_after
        )
