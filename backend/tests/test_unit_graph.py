# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
from __future__ import annotations

import tempfile

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn

from looseleaf_backend.manifest import (
    ObjRef,
    PersistenceManifest,
    RootRef,
    SemanticUnitEntry,
)
from looseleaf_backend.segments import SegmentRegistry
from looseleaf_backend.unit_graph import (
    _build_known_roots,
    _check_cycles,
    _detect_aliases,
    _ProvisionalUnit,
    save_semantic_units,
)


class TestDetectAliases:
    def test_no_alias(self) -> None:
        manifest = PersistenceManifest.empty()
        globals_dict = {"a": [1], "b": [2]}
        units = _detect_aliases(["a", "b"], globals_dict, manifest)
        assert len(units) == 2

    def test_same_object_alias(self) -> None:
        manifest = PersistenceManifest.empty()
        obj = [1, 2, 3]
        globals_dict = {"a": obj, "b": obj}
        units = _detect_aliases(["a", "b"], globals_dict, manifest)
        assert len(units) == 1
        unit = next(iter(units.values()))
        assert set(unit.root_names) == {"a", "b"}


class TestBuildKnownRoots:
    def test_existing_plus_new(self) -> None:
        manifest = PersistenceManifest.empty()
        existing = SemanticUnitEntry(
            unit_id=0,
            root_names=["model"],
            backend="ray",
        )
        manifest.upsert_unit(existing)

        model = nn.Linear(4, 2)
        config = {"lr": 0.01}
        globals_dict = {"model": model, "config": config}

        provisional = {
            1: _ProvisionalUnit(unit_id=1, root_names=["config"]),
        }
        known = _build_known_roots(globals_dict, manifest, provisional)
        assert known[id(model)] == (0, "model")
        assert known[id(config)] == (1, "config")

    def test_cross_cell_alias_no_overwrite(self) -> None:
        manifest = PersistenceManifest.empty()
        existing = SemanticUnitEntry(
            unit_id=0,
            root_names=["base_model"],
            backend="ray",
        )
        manifest.upsert_unit(existing)

        model = nn.Linear(4, 2)
        globals_dict = {"base_model": model, "model": model}
        provisional = {
            1: _ProvisionalUnit(unit_id=1, root_names=["model"]),
        }
        known = _build_known_roots(globals_dict, manifest, provisional)
        assert known[id(model)] == (0, "base_model")


class TestCheckCycles:
    def test_no_cycle(self) -> None:
        units = {
            0: SemanticUnitEntry(unit_id=0, root_names=["a"], backend="ray"),
            1: SemanticUnitEntry(
                unit_id=1,
                root_names=["b"],
                backend="ray",
                imports=[RootRef(0, "a")],
            ),
        }
        _check_cycles(units)

    def test_cycle_detected(self) -> None:
        units = {
            0: SemanticUnitEntry(
                unit_id=0,
                root_names=["a"],
                backend="ray",
                imports=[RootRef(1, "b")],
            ),
            1: SemanticUnitEntry(
                unit_id=1,
                root_names=["b"],
                backend="ray",
                imports=[RootRef(0, "a")],
            ),
        }
        with pytest.raises(RuntimeError):
            _check_cycles(units)

    def test_cycle_combines_manifest_with_new_units(self) -> None:
        """Regression: a cycle that spans an OLD unit (already in
        manifest from a previous save) and a NEW unit (this round)
        must still be detected. Previous code passed only ``saved_units``
        to ``_check_cycles`` and missed cross-save cycles, leading to
        silent restore-time failures.

        Simulate: manifest has old unit 100 (e.g., base_model from
        cell 2) whose imports got mutated by ``_repickle_cpu_ref`` to
        include ObjRef(200, ...) (singleton-induced back-edge).
        saved_units this round has new unit 200 (e.g., trainer) with
        RootRef(100). Combined check should detect the cycle."""
        old_unit = SemanticUnitEntry(
            unit_id=100, root_names=["base_model"], backend="checkpoint",
            imports=[ObjRef(87)],   # back-edge added by _repickle_cpu_ref
        )
        new_unit = SemanticUnitEntry(
            unit_id=200, root_names=["trainer"], backend="checkpoint",
            imports=[RootRef(100, "base_model")],  # forward edge (legit)
        )
        # Combined view = what save-side now passes to _check_cycles.
        combined = {100: old_unit, 200: new_unit}
        xids = {87: (200, 87, 1)}   # xid 87 is owned by the NEW unit
        with pytest.raises(RuntimeError, match="Cycle detected"):
            _check_cycles(combined, xids)
        # And the OLD narrow view (saved_units only) would have missed
        # it — confirms why the fix is needed.
        saved_only = {200: new_unit}
        _check_cycles(saved_only, xids)  # no cycle within saved_units alone

    def test_cycle_message_includes_endpoint_provenance(self) -> None:
        """Regression: when the cycle fires, the error must dump
        both endpoints' root_names + backend + imports list so the
        next intermittent failure tells us *which two roots* are
        circular instead of just ``uid X → uid Y``. The bench has
        seen this fire at e.g. ``trainer (uid=11) → uid=15`` where
        uid=15 was an unnamed sub-unit — without the dump we have
        no way to identify it."""
        units = {
            11: SemanticUnitEntry(
                unit_id=11,
                root_names=["trainer"],
                backend="checkpoint",
                imports=[RootRef(15, "_optimizer_state")],
            ),
            15: SemanticUnitEntry(
                unit_id=15,
                root_names=["_optimizer_state"],
                backend="ray",
                imports=[RootRef(11, "trainer")],
            ),
        }
        with pytest.raises(RuntimeError) as exc_info:
            _check_cycles(units)
        msg = str(exc_info.value)
        # Closing edge text
        assert "Cycle detected" in msg
        # Both endpoints' identity must be present
        assert "trainer" in msg
        assert "_optimizer_state" in msg
        assert "uid=11" in msg
        assert "uid=15" in msg
        # Imports list shown so reader can see the back-edge tail
        # ("imports→[15]" on uid 11, "imports→[11]" on uid 15).
        assert "imports→" in msg
        # Cycle path shown (not just the closing edge).
        assert "cycle path:" in msg


class TestSaveSemanticUnits:
    def test_first_save_new_defs(self) -> None:
        manifest = PersistenceManifest.empty()
        shm_dir = tempfile.mkdtemp(prefix="test_unit_graph_v2_")

        result = save_semantic_units(
            globals_dict={"config": {"lr": 0.01}, "items": [1, 2, 3]},
            defs=["config", "items"],
            refs=[],
            manifest=manifest,
            shm_dir=shm_dir,
        )
        assert result is not None
        assert len(result.saved_units) == 2
        assert "config" in manifest.root_to_unit
        assert "items" in manifest.root_to_unit

    def test_cross_unit_root_ref(self) -> None:
        model = nn.Linear(4, 2)

        class Trainer:
            def __init__(self, inner_model: nn.Linear) -> None:
                self.model = inner_model
                self.steps = 0

        trainer = Trainer(model)
        manifest = PersistenceManifest.empty()
        shm_dir = tempfile.mkdtemp(prefix="test_unit_graph_v2_")

        result = save_semantic_units(
            globals_dict={"model": model, "trainer": trainer},
            defs=["model", "trainer"],
            refs=[],
            manifest=manifest,
            shm_dir=shm_dir,
        )
        assert result is not None
        assert len(result.saved_units) == 2
        trainer_unit = next(
            entry for entry in result.saved_units.values() if "trainer" in entry.root_names
        )
        root_refs = [ref for ref in trainer_unit.imports if isinstance(ref, RootRef)]
        assert root_refs

    def test_same_cell_alias(self) -> None:
        obj = [1, 2, 3]
        manifest = PersistenceManifest.empty()
        shm_dir = tempfile.mkdtemp(prefix="test_unit_graph_v2_")

        result = save_semantic_units(
            globals_dict={"a": obj, "b": obj},
            defs=["a", "b"],
            refs=[],
            manifest=manifest,
            shm_dir=shm_dir,
        )
        assert result is not None
        assert len(result.saved_units) == 1
        unit = next(iter(result.saved_units.values()))
        assert set(unit.root_names) == {"a", "b"}

    def test_redefinition_deletes_old_unit(self) -> None:
        manifest = PersistenceManifest.empty()
        old_entry = SemanticUnitEntry(
            unit_id=manifest.allocate_unit_id(),
            root_names=["config"],
            backend="ray",
            blob_ref="/tmp/old.pkl",
        )
        manifest.upsert_unit(old_entry)
        old_uid = old_entry.unit_id

        shm_dir = tempfile.mkdtemp(prefix="test_unit_graph_v2_")
        result = save_semantic_units(
            globals_dict={"config": {"lr": 0.02}},
            defs=["config"],
            refs=[],
            manifest=manifest,
            shm_dir=shm_dir,
        )
        assert result is not None
        assert old_uid not in manifest.units
        assert "config" in manifest.root_to_unit
        new_uid = manifest.root_to_unit["config"]
        assert new_uid in manifest.units

    def test_refs_only_siblings_no_cycle(self) -> None:
        """Regression: two refs_only ray siblings that share heavy
        internal state must not form an import cycle when both are
        repickled in the same save round.

        Bench scenario: ``train_data`` (uid=7) and ``val_data`` (uid=9)
        are ``datasets.Dataset`` slices over the same parent table. At
        restore, candidate_index has entries for both, each pointing
        to whichever unit the restore-pass labelled as owner of each
        shared PyArrow table/buffer. During the deferred save's
        refs_only loop:

          1. train_data repickles. Its ``filtered(7)`` excludes only
             uid=7's own entries; uid=9's entries are still present.
             The pickle traverses train_data's shared objects, hits
             uid=9 entries, emits ``ObjRef(9, *)``. Then
             ``add_from_exported_pickler`` adds new uid=7 entries.
          2. val_data repickles. Filter excludes uid=9. Pickle hits
             the new uid=7 entries from step 1, emits ``ObjRef(7, *)``.

        Result: train_data.imports has uid=9 refs, val_data.imports
        has uid=7 refs → cycle. ``_check_cycles`` raises and the
        deferred save crashes — silent from the bench's perspective
        because the cells themselves already returned ok.

        Fix: front-load candidate_index removal of all ray refs_only
        siblings before the loop. The first sibling sees no sibling
        candidates and inlines its share; later siblings dedup forward
        only → DAG, no cycle."""
        shared_payload = list(range(50))  # heavy enough to be tracked

        train_data = {"data": shared_payload, "split": "train"}
        val_data = {"data": shared_payload, "split": "val"}

        manifest = PersistenceManifest.empty()
        shm_dir = tempfile.mkdtemp(prefix="test_unit_graph_v2_")

        result1 = save_semantic_units(
            globals_dict={"train_data": train_data, "val_data": val_data},
            defs=["train_data", "val_data"],
            refs=[],
            manifest=manifest,
            shm_dir=shm_dir,
        )
        assert result1 is not None
        train_uid = manifest.root_to_unit["train_data"]
        val_uid = manifest.root_to_unit["val_data"]

        result2 = save_semantic_units(
            globals_dict={"train_data": train_data, "val_data": val_data},
            defs=[],
            refs=["train_data", "val_data"],
            manifest=manifest,
            shm_dir=shm_dir,
        )
        assert result2 is not None

        train_entry = manifest.units[train_uid]
        val_entry = manifest.units[val_uid]
        t_to_v = sum(
            1 for ref in train_entry.imports
            if getattr(ref, "unit_id", None) == val_uid
        )
        v_to_t = sum(
            1 for ref in val_entry.imports
            if getattr(ref, "unit_id", None) == train_uid
        )
        assert not (t_to_v > 0 and v_to_t > 0), (
            f"Sibling repickle cycle: train_data(uid={train_uid}) "
            f"→ val_data {t_to_v} refs; val_data(uid={val_uid}) "
            f"→ train_data {v_to_t} refs"
        )

    def test_redefine_does_not_emit_self_rootref(self) -> None:
        """Regression: when a root variable is redefined, the new unit's
        pickle must NOT contain a ``RootRef(old_uid, name)`` to the
        soon-to-be-deleted old unit. Previously ``_build_known_roots``
        mapped ``id(new_obj) → (old_uid, name)`` because it iterated
        ``manifest.root_to_unit`` (which still held the OLD uid for the
        name) without skipping names being redefined this round. The
        pickler then emitted a self-RootRef pointing at the doomed old
        uid; on restore, ``persistent_load`` failed with
        ``RootRef(old_uid, name) not found in restored_roots`` because
        the old unit had been deleted by ``save_semantic_units`` and no
        one ever populated ``restored_roots[(old_uid, name)]``."""
        from looseleaf_backend.manifest import RootRef

        manifest = PersistenceManifest.empty()
        old_entry = SemanticUnitEntry(
            unit_id=manifest.allocate_unit_id(),
            root_names=["prompt"],
            backend="ray",
            blob_ref="/tmp/old_prompt.pkl",
        )
        manifest.upsert_unit(old_entry)
        old_uid = old_entry.unit_id

        shm_dir = tempfile.mkdtemp(prefix="test_unit_graph_v2_")
        result = save_semantic_units(
            globals_dict={"prompt": "redefined value"},
            defs=["prompt"],
            refs=[],
            manifest=manifest,
            shm_dir=shm_dir,
        )
        assert result is not None
        new_uid = manifest.root_to_unit["prompt"]
        assert new_uid != old_uid
        new_entry = manifest.units[new_uid]
        # The new unit must not import the old (now-deleted) uid.
        bad = [
            ref for ref in new_entry.imports
            if isinstance(ref, RootRef) and ref.unit_id == old_uid
        ]
        assert not bad, (
            f"new unit {new_uid} (prompt) emitted stale self-RootRef "
            f"to deleted old uid {old_uid}: {bad}"
        )

    def test_segment_registered_after_save(self) -> None:
        manifest = PersistenceManifest.empty()
        shm_dir = tempfile.mkdtemp(prefix="test_unit_graph_v2_")
        model = nn.Linear(4, 2)
        reg = SegmentRegistry()
        result = save_semantic_units(
            globals_dict={"model": model},
            defs=["model"],
            refs=[],
            manifest=manifest,
            shm_dir=shm_dir,
            registry=reg,
        )
        assert result is not None
        uid = manifest.root_to_unit["model"]
        seg = reg.segment("", uid)
        assert seg  # the unit's memo is anchored as its segment
        assert seg[id(model)][1] is model

    def test_tensors_excluded_from_projection(self) -> None:
        # docs/design/08 §Wave-2, 2.3: tensors/Parameters never enter the
        # xid/ObjRef discovery projection — their bytes go through SIDs.
        # The model's storages are recorded as owned_sids instead.
        manifest = PersistenceManifest.empty()
        shm_dir = tempfile.mkdtemp(prefix="test_unit_graph_v2_")
        model = nn.Linear(4, 2)
        reg = SegmentRegistry()
        result = save_semantic_units(
            globals_dict={"model": model},
            defs=["model"],
            refs=[],
            manifest=manifest,
            shm_dir=shm_dir,
            registry=reg,
        )
        assert result is not None
        model_uid = manifest.root_to_unit["model"]
        for param in model.parameters():
            assert reg.locate("", id(param)) is None      # not shareable via xid
        assert (manifest.units[model_uid].owned_sids or [])  # bytes via SID

    def test_cross_unit_tensor_referenced_by_sid_same_save(self) -> None:
        manifest = PersistenceManifest.empty()
        shm_dir = tempfile.mkdtemp(prefix="test_unit_graph_v2_")
        model = nn.Linear(4, 2)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        result = save_semantic_units(
            globals_dict={"model": model, "optimizer": optimizer},
            defs=["model", "optimizer"],
            refs=[],
            manifest=manifest,
            shm_dir=shm_dir,
        )

        assert result is not None
        optimizer_unit = next(
            entry for entry in result.saved_units.values() if "optimizer" in entry.root_names
        )
        model_unit = next(
            entry for entry in result.saved_units.values() if "model" in entry.root_names
        )
        # docs/design/08 §Wave-2: the optimizer references the model's
        # parameter storages by SID, NOT by ObjRef — no owner-blob pull.
        assert [r for r in optimizer_unit.imports if isinstance(r, ObjRef)] == []
        assert optimizer_unit.referenced_sids
        assert set(optimizer_unit.referenced_sids) <= set(model_unit.owned_sids or [])
        assert not (set(optimizer_unit.owned_sids or []) & set(model_unit.owned_sids or []))


class TestLifecycleGC:
    """docs/design/08 §3.3 / Wave-3: per-name detach + refcounted GC."""

    def _save(self, m, g, defs, refs):
        import tempfile
        r = save_semantic_units(
            globals_dict=g, defs=list(defs), refs=list(refs),
            manifest=m, shm_dir=tempfile.mkdtemp(prefix="gc_"),
        )
        assert r is not None
        for e in r.saved_units.values():
            m.upsert_unit(e)
        return r

    def test_redefine_one_alias_keeps_sibling(self) -> None:
        # a = obj; b = a  → one unit, two names. Redefine a → b must survive.
        m = PersistenceManifest.empty()
        obj = {"k": 1}
        g = {"a": obj, "b": obj}
        self._save(m, g, defs=["a", "b"], refs=[])
        uid = m.root_to_unit["a"]
        assert m.root_to_unit["b"] == uid and sorted(m.units[uid].root_names) == ["a", "b"]
        # redefine a
        g["a"] = 5
        self._save(m, g, defs=["a"], refs=[])
        assert "b" in m.root_to_unit                       # sibling survived
        assert m.units[m.root_to_unit["b"]].root_names == ["b"]
        assert m.root_to_unit["a"] != uid                  # a is a new unit

    def test_rootless_rootref_target_is_kept_then_cascade_gc(self) -> None:
        # trainer holds model (RootRef). Redefine model's name → the old
        # model unit is rootless but still RootRef'd by trainer → kept.
        m = PersistenceManifest.empty()

        class Trainer:
            def __init__(self, mdl):
                self.model = mdl

        model = {"w": [1, 2, 3]}
        g = {"model": model}
        self._save(m, g, defs=["model"], refs=[])
        model_uid = m.root_to_unit["model"]
        g["trainer"] = Trainer(model)
        self._save(m, g, defs=["trainer"], refs=["model"])
        # trainer RootRefs model
        assert any(
            isinstance(i, RootRef) and i.unit_id == model_uid
            for i in m.unit_of("trainer").imports
        )
        # redefine model's name WITHOUT touching trainer → trainer's frozen
        # RootRef(old model) stays; old model unit is rootless but kept.
        g["model"] = 5
        self._save(m, g, defs=["model"], refs=[])
        assert model_uid in m.units                        # kept: incoming RootRef
        assert m.units[model_uid].root_names == []         # rootless
        assert m.unit_of("trainer") is not None            # trainer untouched
        # now redefine trainer away → its RootRef drops → old model GC'd
        g["trainer"] = 0
        self._save(m, g, defs=["trainer"], refs=[])
        assert model_uid not in m.units                    # cascade GC

    def test_gc_prunes_dead_unit_from_live_storages(self) -> None:
        # A GC'd unit's owned SIDs must be dropped from manifest.live_storages
        # so torch can free the VRAM; a SID owned by a surviving unit stays.
        m = PersistenceManifest.empty()
        m.upsert_unit(SemanticUnitEntry(
            unit_id=1, root_names=["a"], backend="checkpoint",
            owned_sids=[10, 11],
        ))
        m.upsert_unit(SemanticUnitEntry(
            unit_id=2, root_names=["b"], backend="checkpoint", owned_sids=[20],
        ))
        m.live_storages = {10: object(), 11: object(), 20: object()}
        m.detach_roots({"a"})                 # unit 1 → rootless, unreferenced
        dead = m.gc_units()
        assert {e.unit_id for e in dead} == {1}
        assert 10 not in m.live_storages and 11 not in m.live_storages
        assert 20 in m.live_storages          # surviving unit's storage kept


class TestDeadUnitRelease:
    """docs/design/08 §Wave-3 Part C: a GC'd unit's bytes are freed."""

    class _Store:
        def __init__(self):
            self.d = {}
            self.n = 0
            self.unpinned = []

        def put(self, blob, pin_keys=None):
            k = f"b{self.n}"
            self.n += 1
            self.d[k] = blob
            return k

        def get(self, ref, pin_key=None):
            return self.d[ref]

        def unpin(self, key):
            self.unpinned.append(key)

    def test_dead_ray_unit_is_unpinned(self) -> None:
        import tempfile
        m = PersistenceManifest.empty()
        store = self._Store()
        shm = tempfile.mkdtemp(prefix="dead_")
        g = {"x": {"k": 1}}                       # a plain dict → ray backend
        r = save_semantic_units(
            globals_dict=g, defs=["x"], refs=[], manifest=m,
            shm_dir=shm, object_store=store,
        )
        for e in r.saved_units.values():
            m.upsert_unit(e)
        old_uid = m.root_to_unit["x"]
        assert m.units[old_uid].backend == "ray"
        # redefine x → old ray unit is GC'd → its pin must be released
        g["x"] = 5
        r2 = save_semantic_units(
            globals_dict=g, defs=["x"], refs=[], manifest=m,
            shm_dir=shm, object_store=store,
        )
        for e in r2.saved_units.values():
            m.upsert_unit(e)
        assert any(f"su:unit:{old_uid}" in k for k in store.unpinned)
        assert old_uid in {e.unit_id for e in r2.dead_units}


    def test_dead_checkpoint_unit_pkl_deleted(self) -> None:
        import os
        if not torch.cuda.is_available():
            pytest.skip("checkpoint-backend .pkl delete needs a GPU unit")
        import tempfile
        m = PersistenceManifest.empty()
        shm = tempfile.mkdtemp(prefix="dead_ckpt_")
        model = nn.Linear(16, 16).cuda()          # owns SIDs → checkpoint backend
        g = {"model": model}
        r = save_semantic_units(
            globals_dict=g, defs=["model"], refs=[], manifest=m, shm_dir=shm,
        )
        for e in r.saved_units.values():
            m.upsert_unit(e)
        uid = m.root_to_unit["model"]
        entry = m.units[uid]
        assert entry.backend == "checkpoint"
        pkl = entry.blob_ref
        assert os.path.exists(pkl)                 # skeleton file written
        # redefine model's name → old checkpoint unit GC'd → its .pkl deleted
        g["model"] = 5
        r2 = save_semantic_units(
            globals_dict=g, defs=["model"], refs=[], manifest=m, shm_dir=shm,
        )
        assert uid not in m.units
        assert uid in {e.unit_id for e in r2.dead_units}
        assert not os.path.exists(pkl)             # .pkl reclaimed


class TestPreCommitCycleAbort:
    """16·A2 regression: a cycle detected at save time must abort BEFORE
    the transaction commits, leaving registry segments, xid rows, and
    re-pickled refs entries exactly as the save found them (the old
    post-commit check raised with the store half-mutated)."""

    def test_abort_leaves_store_untouched(self, monkeypatch) -> None:
        import copy
        from looseleaf_backend import unit_graph as ug

        shm_dir = tempfile.mkdtemp(prefix="test_unit_graph_abort_")
        manifest = PersistenceManifest.empty()
        reg = SegmentRegistry()

        shared = {"k": 1}
        shared2 = {"m": 2}
        a = {"s": shared, "t": shared2}
        b = {"s": shared}

        r1 = save_semantic_units(
            globals_dict={"a": a, "b": b},
            defs=["a", "b"], refs=[],
            manifest=manifest, shm_dir=shm_dir,
            session_key="s", registry=reg,
        )
        assert r1 is not None and len(r1.saved_units) == 2

        # Snapshot the store state the failed save must preserve.
        xids_before = dict(manifest.xids)
        units_before = set(manifest.units)
        n_entries_before = reg.n_entries("s")
        n_anchors_before = reg.n_anchors("s")
        b_uid = manifest.root_to_unit["b"]
        b_entry_before = (
            manifest.units[b_uid].backend,
            manifest.units[b_uid].blob_ref,
            list(manifest.units[b_uid].imports),
        )

        # Force the pre-commit cycle check to fire on the next save.
        def _boom(*args, **kwargs):
            raise RuntimeError("forced cycle (test)")
        monkeypatch.setattr(ug, "_check_cycles", _boom)

        # Save 2: a new def sharing shared2 (issues a fresh xid row) plus
        # b as a ref (re-pickled in place, snapshot/revert path).
        c = {"s2": shared2}
        with pytest.raises(RuntimeError, match="forced cycle"):
            save_semantic_units(
                globals_dict={"a": a, "b": b, "c": c},
                defs=["c"], refs=["b"],
                manifest=manifest, shm_dir=shm_dir,
                session_key="s", registry=reg,
            )

        # Store exactly as before the failed save:
        assert manifest.xids == xids_before          # issued rows dropped
        assert set(manifest.units) == units_before   # no upsert, no GC
        assert "c" not in manifest.root_to_unit
        assert reg.n_entries("s") == n_entries_before
        assert reg.n_anchors("s") == n_anchors_before
        assert (
            manifest.units[b_uid].backend,
            manifest.units[b_uid].blob_ref,
            list(manifest.units[b_uid].imports),
        ) == b_entry_before                          # refs entry reverted
