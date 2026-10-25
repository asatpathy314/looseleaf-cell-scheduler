# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""Fail-safe save semantics (FU-B / FU-E hardening).

FU-B: a refs_only re-pickle must never overwrite a unit's previous blob
with a payload derived from a failed/partial restore (missing roots or
an explicit ``restore_failed_uids`` flag).

FU-E: one unpicklable def must not abort the whole cell's save — the
failing unit is skipped, sibling units persist.
"""
from __future__ import annotations

import tempfile
import threading

import pytest

torch = pytest.importorskip("torch")

from looseleaf_backend import unit_graph
from looseleaf_backend.manifest import (
    PersistenceManifest,
    SemanticUnitEntry,
)
from looseleaf_backend.segments import SegmentRegistry
from looseleaf_backend.unit_graph import (
    _SaveTxn,
    _repickle_ref,
    save_semantic_units,
)
from looseleaf_backend.unit_pickler import pickle_semantic_unit


def _mk_entry(uid: int = 7) -> SemanticUnitEntry:
    return SemanticUnitEntry(
        unit_id=uid,
        root_names=["x"],
        backend="ray",
        blob_ref="OLD_REF",
        imports=[],
    )


def _repickle(entry, globals_dict, **kwargs) -> None:
    manifest = PersistenceManifest.empty()
    txn = _SaveTxn(manifest=manifest, registry=SegmentRegistry(), session="")
    _repickle_ref(
        entry,
        globals_dict,
        manifest,
        {},  # known_roots
        txn,
        None,  # object_store
        "",  # session_key
        [],  # _ray_refs
        shm_dir=tempfile.mkdtemp(prefix="test_failsafe_"),
        **kwargs,
    )


class TestFuBRepickleGuard:
    def test_missing_root_keeps_old_blob(self) -> None:
        entry = _mk_entry()
        _repickle(entry, globals_dict={})  # root "x" absent
        assert entry.blob_ref == "OLD_REF"
        assert entry.imports == []

    def test_restore_failed_flag_keeps_old_blob(self) -> None:
        entry = _mk_entry(uid=7)
        _repickle(
            entry,
            globals_dict={"x": [1, 2, 3]},  # payload complete ...
            restore_failed_uids={7},  # ... but restore was flagged
        )
        assert entry.blob_ref == "OLD_REF"

    def test_complete_payload_still_repickles(self, monkeypatch) -> None:
        monkeypatch.setattr(
            unit_graph, "_store_blob",
            lambda *a, **k: "NEW_REF",
        )
        entry = _mk_entry()
        _repickle(entry, globals_dict={"x": [1, 2, 3]})
        assert entry.blob_ref == "NEW_REF"


class TestFuEPerUnitIsolation:
    def test_unpicklable_def_does_not_abort_save(self) -> None:
        manifest = PersistenceManifest.empty()
        shm_dir = tempfile.mkdtemp(prefix="test_failsafe_e_")
        result = save_semantic_units(
            globals_dict={
                "good": torch.randn(4),
                "bad": threading.Lock(),
            },
            defs=["good", "bad"],
            refs=[],
            manifest=manifest,
            shm_dir=shm_dir,
        )
        assert result is not None
        assert "good" in manifest.root_to_unit
        assert "bad" not in manifest.root_to_unit
        roots_saved = [
            name
            for u in result.saved_units.values()
            for name in u.root_names
        ]
        assert roots_saved == ["good"]

    def test_all_good_defs_unaffected(self) -> None:
        manifest = PersistenceManifest.empty()
        shm_dir = tempfile.mkdtemp(prefix="test_failsafe_e2_")
        result = save_semantic_units(
            globals_dict={"a": torch.randn(2), "b": [1, 2]},
            defs=["a", "b"],
            refs=[],
            manifest=manifest,
            shm_dir=shm_dir,
        )
        assert result is not None
        assert "a" in manifest.root_to_unit
        assert "b" in manifest.root_to_unit


# ---------------------------------------------------------------------------
# Not-persisted state (docs/design/06 §5): present-or-absent invariant,
# reference contagion, root-level process-bound types, module strip-on-copy.
# ---------------------------------------------------------------------------

import io as _io
import pickle as _std_pickle
import types as _types


def _toplevel_hook(mod, inp, out):  # picklable (no <locals>): must travel
    return None


def _save(globals_dict, defs, refs=(), manifest=None):
    manifest = manifest if manifest is not None else PersistenceManifest.empty()
    result = save_semantic_units(
        globals_dict=globals_dict,
        defs=list(defs),
        refs=list(refs),
        manifest=manifest,
        shm_dir=tempfile.mkdtemp(prefix="test_np_"),
    )
    return result, manifest


class TestNotPersistedAbsent:
    def test_unpicklable_def_marked_absent(self) -> None:
        result, manifest = _save(
            {"good": [1, 2], "bad": threading.Lock()}, ["good", "bad"],
        )
        assert "good" in manifest.root_to_unit
        assert "bad" not in manifest.root_to_unit
        assert "cannot pickle" in manifest.absent["bad"]
        assert "cannot pickle" in result.not_persisted["bad"]

    def test_root_level_generator_absent_not_none(self) -> None:
        # A root that IS a process-bound type must be absent — previously
        # the ("skip", ...) tier saved it as a None placeholder.
        result, manifest = _save(
            {"g": (i for i in [1, 2]), "it": iter([3]), "ok": {"a": 1}},
            ["g", "it", "ok"],
        )
        assert "ok" in manifest.root_to_unit
        for name in ("g", "it"):
            assert name not in manifest.root_to_unit
            assert "process-bound" in manifest.absent[name]

    def test_same_cell_rootref_contagion(self) -> None:
        # mon references proc's (provisional) root → RootRef would dangle.
        lock = threading.Lock()
        result, manifest = _save({"proc": lock, "mon": [lock]}, ["proc", "mon"])
        assert "proc" not in manifest.root_to_unit
        assert "mon" not in manifest.root_to_unit
        assert "cannot pickle" in manifest.absent["proc"]
        assert "proc" in manifest.absent["mon"]  # "references proc, ..."
        assert result.saved_units == {}
        # No committed unit may reference a skipped uid.
        for entry in manifest.units.values():
            for ref in entry.imports:
                assert ref.unit_id in manifest.units

    def test_inline_reference_fails_naturally(self) -> None:
        # proc was never saved (absent from manifest): a later def holding
        # it inlines the lock, fails its own pickle, and goes absent too.
        lock = threading.Lock()
        result, manifest = _save({"mon": [lock]}, ["mon"])
        assert "mon" not in manifest.root_to_unit
        assert "cannot pickle" in manifest.absent["mon"]

    def test_redefine_to_unpicklable_absent(self) -> None:
        _, manifest = _save({"x": [1]}, ["x"])
        assert "x" in manifest.root_to_unit
        _save({"x": threading.Lock()}, ["x"], manifest=manifest)
        assert "x" not in manifest.root_to_unit  # old unit deleted (step 8)
        assert "cannot pickle" in manifest.absent["x"]

    def test_absent_healed_by_successful_redefine(self) -> None:
        _, manifest = _save({"x": threading.Lock()}, ["x"])
        assert "x" in manifest.absent
        _save({"x": [5]}, ["x"], manifest=manifest)
        assert "x" in manifest.root_to_unit
        assert "x" not in manifest.absent

    def test_absent_survives_json_roundtrip(self) -> None:
        _, manifest = _save({"x": threading.Lock(), "y": [1]}, ["x", "y"])
        m2 = PersistenceManifest.from_json(manifest.to_json())
        assert m2.absent == manifest.absent
        assert "x" in m2.absent

    def test_present_absent_invariant(self) -> None:
        lock = threading.Lock()
        _, manifest = _save(
            {"a": [1], "bad": lock, "mon": [lock], "g": (i for i in [1])},
            ["a", "bad", "mon", "g"],
        )
        for name in ("a", "bad", "mon", "g"):
            present = name in manifest.root_to_unit
            absent = name in manifest.absent
            assert present != absent, f"{name}: present={present} absent={absent}"


class TestNotPersistedRepickle:
    def test_repickle_failure_reported_previous_value_kept(self) -> None:
        _, manifest = _save({"cfg": {"a": 1}}, ["cfg"])
        entry = manifest.unit_of("cfg")
        old_blob = entry.blob_ref
        # In-place mutation makes cfg unpicklable; re-pickle must fail,
        # keep the previous blob, report — and NOT mark absent.
        result, _ = _save(
            {"cfg": {"a": 1, "p": threading.Lock()}}, [], refs=["cfg"],
            manifest=manifest,
        )
        assert "previous value" in result.not_persisted["cfg"]
        assert "cfg" not in manifest.absent
        assert manifest.unit_of("cfg").blob_ref == old_blob

    def test_repickled_ref_reverted_on_contagion(self) -> None:
        _, manifest = _save({"cfg": {"a": 1}}, ["cfg"])
        entry = manifest.unit_of("cfg")
        old = (entry.blob_ref, list(entry.imports))
        # Same cell: proc (unpicklable) is a NEW def; cfg mutated to hold
        # the same lock → its re-pickle emits RootRef(uid_proc) and
        # succeeds — then proc's unit fails, so cfg must revert.
        lock = threading.Lock()
        result, _ = _save(
            {"proc": lock, "cfg": {"a": 1, "p": lock}},
            ["proc"], refs=["cfg"], manifest=manifest,
        )
        assert "proc" in manifest.absent
        assert "cfg" not in manifest.absent          # still present ...
        assert manifest.unit_of("cfg").blob_ref == old[0]   # ... at old blob
        assert list(manifest.unit_of("cfg").imports) == old[1]
        assert "proc" in result.not_persisted["cfg"]
        for ref in manifest.unit_of("cfg").imports:
            assert ref.unit_id in manifest.units


class TestModuleStripOnCopy:
    """The nn.Module runtime-attachment strip happens on a COPY of the
    pickle state — the live model keeps its hooks / instance forward."""

    def _module(self):
        class M(torch.nn.Module):
            def forward(self, x):
                return x

        m = M()

        def _mk():
            def h(mod, inp, out):  # <locals> closure → stripped in blob
                return None
            return h

        m.register_forward_hook(_mk())
        m.register_forward_hook(_toplevel_hook)  # picklable → travels
        m.forward = _types.MethodType(lambda self, x: x, m)
        m._hf_hook = object()
        return m

    def test_live_module_untouched_and_blob_stripped(self) -> None:
        m = self._module()
        blob, _pickler = pickle_semantic_unit(
            {"m": m}, tempfile.mkdtemp(prefix="test_strip_"),
        )
        # Live object: everything still attached after save.
        assert "forward" in m.__dict__
        assert "_hf_hook" in m.__dict__
        assert len(m._forward_hooks) == 2

        class _U(_std_pickle.Unpickler):
            def persistent_load(self, pid):
                return None

        m2 = _U(_io.BytesIO(blob)).load()["m"]
        # Blob: runtime attachments stripped, picklable hook kept.
        assert "forward" not in m2.__dict__
        assert "_hf_hook" not in m2.__dict__
        kept = list(m2._forward_hooks.values())
        assert kept == [_toplevel_hook] or (
            len(kept) == 1 and kept[0].__name__ == "_toplevel_hook"
        )

    def test_save_semantic_units_module_with_hooks(self) -> None:
        m = self._module()
        _, manifest = _save({"m": m}, ["m"])
        assert "m" in manifest.root_to_unit  # strip made it picklable
        assert len(m._forward_hooks) == 2    # live object untouched
