# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
from __future__ import annotations

import gc
import tempfile

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn

from looseleaf_backend.manifest import ObjRef, RootRef
from looseleaf_backend.segments import SegmentRegistry
from looseleaf_backend.unit_pickler import (
    UnitPickler,
    pickle_semantic_unit,
    unpickle_semantic_unit,
)

SHM_DIR = tempfile.mkdtemp(prefix="test_unit_pickler_v2_")


def _seed(owner, obj, idx=0, xid=None, next_xid=0):
    """A session registry whose projection holds ``obj`` owned by
    ``owner`` (optionally already anchored under ``xid``)."""
    reg = SegmentRegistry()
    reg.replace("s", owner, {id(obj): (idx, obj)})
    if xid is not None:
        reg.anchor("s", xid, obj)
    reg.begin_save("s", next_xid)
    return reg


class TestGpuSemanticPickler:
    def test_root_ref_emission(self) -> None:
        model = nn.Linear(4, 2)
        blob, pickler = pickle_semantic_unit(
            {"model": model, "x": 42},
            SHM_DIR,
            backend="checkpoint",
            known_roots={id(model): (0, "model")},
            prev_key_to_sid={},
        )
        root_refs = [ref for ref in pickler._emitted_refs if isinstance(ref, RootRef)]
        assert blob
        assert root_refs == [RootRef(0, "model")]

    def test_objref_via_anchored_xid(self) -> None:
        shared_obj = [1, 2, 3]
        reg = _seed(0, shared_obj, idx=0, xid=5)
        _, pickler = pickle_semantic_unit(
            {"items": shared_obj, "x": 42},
            SHM_DIR,
            backend="checkpoint",
            projection=reg.proj_of("s"), uid=1, exclude_uids={1}, rows={},
            prev_key_to_sid={},
        )
        obj_refs = [ref for ref in pickler._emitted_refs if isinstance(ref, ObjRef)]
        assert obj_refs == [ObjRef(5)]

    def test_root_ref_priority_over_candidate(self) -> None:
        model = nn.Linear(4, 2)
        reg = _seed(0, model, idx=0, xid=10)
        _, pickler = pickle_semantic_unit(
            {"m": model},
            SHM_DIR,
            backend="checkpoint",
            known_roots={id(model): (0, "model")},
            projection=reg.proj_of("s"), uid=1, exclude_uids={1}, rows={},
            prev_key_to_sid={},
        )
        root_refs = [ref for ref in pickler._emitted_refs if isinstance(ref, RootRef)]
        obj_refs = [ref for ref in pickler._emitted_refs if isinstance(ref, ObjRef)]
        assert root_refs == [RootRef(0, "model")]
        assert obj_refs == []

    def test_sid_passthrough(self) -> None:
        if not torch.cuda.is_available():
            pytest.skip("No CUDA")
        _, pickler = pickle_semantic_unit(
            {"t": torch.randn(4, device="cuda")},
            SHM_DIR,
            backend="checkpoint",
            prev_key_to_sid={},
        )
        assert pickler._encountered_sids


class TestCpuSemanticPickler:
    def test_root_ref_emission(self) -> None:
        obj = {"a": 1}
        _, pickler = pickle_semantic_unit(
            {"ref": obj},
            SHM_DIR,
            backend="ray",
            known_roots={id(obj): (0, "config")},
        )
        root_refs = [ref for ref in pickler._emitted_refs if isinstance(ref, RootRef)]
        assert len(root_refs) == 1
        assert isinstance(pickler, UnitPickler)

    def test_objref_emission(self) -> None:
        shared = [10, 20, 30]
        reg = _seed(0, shared, idx=0, xid=3)
        _, pickler = pickle_semantic_unit(
            {"items": shared},
            SHM_DIR,
            backend="ray",
            projection=reg.proj_of("s"), uid=1, exclude_uids={1}, rows={},
        )
        obj_refs = [ref for ref in pickler._emitted_refs if isinstance(ref, ObjRef)]
        assert obj_refs == [ObjRef(3)]

    def test_no_sid_interception(self) -> None:
        _, pickler = pickle_semantic_unit(
            {"t": torch.randn(4)},
            SHM_DIR,
            backend="ray",
        )
        assert pickler._encountered_sids
        assert pickler.gpu_keys == set()


class TestSemanticUnitUnpickler:
    def test_root_ref_roundtrip(self) -> None:
        model = nn.Linear(4, 2)
        blob, _ = pickle_semantic_unit(
            {"model_ref": model, "x": 42},
            SHM_DIR,
            backend="checkpoint",
            known_roots={id(model): (0, "model")},
            prev_key_to_sid={},
        )
        result, _ = unpickle_semantic_unit(
            blob,
            {},
            SHM_DIR,
            "cpu",
            restored_roots={(0, "model"): model},
        )
        assert result["model_ref"] is model
        assert result["x"] == 42

    def test_objref_resolves_through_resolver(self) -> None:
        shared = [1, 2, 3]
        reg = _seed(0, shared, idx=0, xid=5)
        blob, _ = pickle_semantic_unit(
            {"items": shared},
            SHM_DIR,
            backend="checkpoint",
            projection=reg.proj_of("s"), uid=1, exclude_uids={1}, rows={},
            prev_key_to_sid={},
        )
        result, _ = unpickle_semantic_unit(
            blob,
            {},
            SHM_DIR,
            "cpu",
            resolve_objref={5: shared}.__getitem__,
        )
        assert result["items"] is shared

    def test_unresolvable_xid_raises(self) -> None:
        shared = [1, 2, 3]
        reg = _seed(0, shared, idx=0, xid=5)
        blob, _ = pickle_semantic_unit(
            {"items": shared},
            SHM_DIR,
            backend="checkpoint",
            projection=reg.proj_of("s"), uid=1, exclude_uids={1}, rows={},
            prev_key_to_sid={},
        )
        with pytest.raises(Exception):
            unpickle_semantic_unit(
                blob, {}, SHM_DIR, "cpu", resolve_objref={}.__getitem__,
            )
        with pytest.raises(Exception, match="no resolver"):
            unpickle_semantic_unit(blob, {}, SHM_DIR, "cpu")

    def test_trainer_model_identity(self) -> None:
        model = nn.Linear(4, 2)

        class SimpleTrainer:
            def __init__(self, inner_model: nn.Linear) -> None:
                self.model = inner_model
                self.steps = 0

        trainer = SimpleTrainer(model)
        blob, _ = pickle_semantic_unit(
            {"trainer": trainer},
            SHM_DIR,
            backend="checkpoint",
            known_roots={id(model): (0, "model")},
            prev_key_to_sid={},
        )
        result, _ = unpickle_semantic_unit(
            blob,
            {},
            SHM_DIR,
            "cpu",
            restored_roots={(0, "model"): model},
        )
        assert result["trainer"].model is model

    def test_missing_root_ref_raises(self) -> None:
        model = nn.Linear(4, 2)
        blob, _ = pickle_semantic_unit(
            {"m": model},
            SHM_DIR,
            backend="checkpoint",
            known_roots={id(model): (0, "model")},
            prev_key_to_sid={},
        )
        with pytest.raises(Exception):
            unpickle_semantic_unit(blob, {}, SHM_DIR, "cpu", restored_roots={})


class TestXidAllocation:
    """xids are allocated in C inside persistent_id and rows are written
    into the manifest dict (docs/design/08 §3.4 ③)."""

    def test_xid_allocated_once_per_object(self) -> None:
        shared = {"k": 1}
        payload = {"many": [shared] * 200}
        reg = _seed(0, shared, idx=9, next_xid=42)
        rows: dict = {}
        _, pickler = pickle_semantic_unit(
            payload, SHM_DIR, backend="ray",
            projection=reg.proj_of("s"), uid=1, exclude_uids={1}, rows=rows,
        )
        # one row written, at the owner's (owner, idx); one deduped edge.
        assert rows == {42: (0, 9, 0)}
        assert pickler._emitted_refs == [ObjRef(42)]
        assert reg.next_xid("s") == 43
        assert reg.anchored("s", 42) is shared
        # hits fire per occurrence; the growable array must keep them all
        assert len(pickler._fast_pid.get_hits()) == 200

    def test_no_xid_for_immutables(self) -> None:
        shared = ("a", "b")
        reg = _seed(0, shared, idx=3, next_xid=1)
        rows: dict = {}
        blob, pickler = pickle_semantic_unit(
            {"t": shared, "u": [shared]}, SHM_DIR, backend="ray",
            projection=reg.proj_of("s"), uid=1, exclude_uids={1}, rows=rows,
        )
        assert rows == {}
        assert pickler._emitted_refs == []
        result, _ = unpickle_semantic_unit(blob, {}, SHM_DIR, "cpu")
        assert result["t"] == ("a", "b")

    def test_excluded_owner_is_inlined(self) -> None:
        shared = {"k": 1}
        reg = _seed(7, shared, idx=3, next_xid=1)
        rows: dict = {}
        blob, pickler = pickle_semantic_unit(
            {"x": shared}, SHM_DIR, backend="ray",
            projection=reg.proj_of("s"), uid=1, exclude_uids={7}, rows=rows,
        )
        assert rows == {} and pickler._emitted_refs == []
        result, _ = unpickle_semantic_unit(blob, {}, SHM_DIR, "cpu")
        assert result["x"] == {"k": 1} and result["x"] is not shared

    def test_cached_xid_entry_emits_directly(self) -> None:
        shared = [1]
        reg = _seed(0, shared, idx=0, xid=11, next_xid=50)
        rows: dict = {}
        _, pickler = pickle_semantic_unit(
            {"x": shared}, SHM_DIR, backend="ray",
            projection=reg.proj_of("s"), uid=1, exclude_uids={1}, rows=rows,
        )
        # already anchored → emits its xid, allocates nothing, writes no row.
        assert pickler._emitted_refs == [ObjRef(11)]
        assert rows == {}
        assert reg.next_xid("s") == 50


class TestWideExclusionSet:
    """Regression for the old ``MAX_EXCLUDE = 64`` cap in the C extension:
    exclude uids past the 64th slot were silently dropped, so a wide
    save's dump could emit ObjRef against a pending unit's about-to-be-
    replaced old segment (review 16·D6). The array is dynamic now."""

    def test_owner_past_64th_slot_is_still_excluded(self) -> None:
        from looseleaf_backend._memo_ext_impl import FastPersistentId, Projection

        proj = Projection()
        sentinel = object()
        proj.put_segment(999, {id(sentinel): (7, sentinel)})

        # 999 sits at index 100 — dropped under the old fixed-size cap.
        excludes = list(range(100)) + [999]
        rows: dict = {}
        fpid = FastPersistentId(
            {}, proj, 5, excludes, (), (), None, (), rows,
        )
        assert fpid(sentinel) is None       # excluded → inline (delegate/None)
        assert rows == {}                    # no xid row for an excluded owner

        # Sanity: without the exclusion the same hit emits an objref.
        fpid2 = FastPersistentId({}, proj, 5, [1, 2], (), (), None, (), rows)
        res = fpid2(sentinel)
        assert res is not None and res[0] == "objref"
        assert len(rows) == 1

    def test_zero_arg_call_raises_typeerror(self) -> None:
        from looseleaf_backend._memo_ext_impl import FastPersistentId, Projection

        fpid = FastPersistentId({}, Projection(), 0, set(), (), (), None, (), {})
        with pytest.raises(TypeError):
            fpid()
