# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
from __future__ import annotations

import pytest

import json
import os
import tempfile

from looseleaf_backend.manifest import (
    ObjRef,
    PersistenceManifest,
    RootRef,
    SemanticUnitEntry,
    _import_ref_from_dict,
)


class TestImportRefs:
    def test_root_ref_roundtrip(self) -> None:
        ref = RootRef(unit_id=1, root_name="model")
        data = ref.to_dict()
        assert data["type"] == "root"
        assert RootRef.from_dict(data) == ref

    def test_obj_ref_roundtrip(self) -> None:
        ref = ObjRef(xid=42)
        data = ref.to_dict()
        assert data["type"] == "obj"
        assert data["xid"] == 42
        assert ObjRef.from_dict(data) == ref

    def test_old_objref_wire_format_rejected(self) -> None:
        # Pre-redesign manifests froze (unit_id, memo_idx); they must fail
        # loudly, not resolve to garbage (docs/design/08 §3).
        with pytest.raises(ValueError, match="pre-xid"):
            ObjRef.from_dict({"type": "obj", "unit_id": 2, "memo_idx": 42})

    def test_import_ref_dispatch(self) -> None:
        root = RootRef(1, "model")
        obj = ObjRef(7)
        assert _import_ref_from_dict(root.to_dict()) == root
        assert _import_ref_from_dict(obj.to_dict()) == obj

    def test_refs_are_hashable(self) -> None:
        refs = {RootRef(1, "a"), ObjRef(5), RootRef(1, "a")}
        assert len(refs) == 2


class TestSemanticUnitEntry:
    def test_basic_creation(self) -> None:
        entry = SemanticUnitEntry(
            unit_id=0,
            root_names=["model"],
            backend="checkpoint",
            owned_sids=[0, 1, 2],
            blob_ref="/dev/shm/ckpt/unit_0.pkl",
            imports=[RootRef(1, "base_model")],
        )
        assert entry.unit_id == 0
        assert entry.root_names == ["model"]
        assert len(entry.imports) == 1

    def test_cpu_unit_no_sids(self) -> None:
        entry = SemanticUnitEntry(
            unit_id=5,
            root_names=["tokenizer", "config"],
            backend="ray",
            blob_ref="ray_ref_abc",
        )
        assert entry.owned_sids is None
        assert entry.imports == []

    def test_arena_layout_roundtrip(self) -> None:
        """ARENA_POOL_DESIGN Phase 3: per-unit GPU SID layout in slice."""
        from looseleaf_backend.manifest import (
            _unit_entry_from_dict,
            _unit_entry_to_dict,
        )
        entry = SemanticUnitEntry(
            unit_id=7,
            root_names=["model"],
            backend="checkpoint",
            owned_sids=[5, 7, 13],
            arena_layout={5: (0, 1024), 7: (4096, 8192), 13: (12288, 256)},
        )
        d = _unit_entry_to_dict(entry)
        assert d["arena_layout"] == {
            "5": [0, 1024], "7": [4096, 8192], "13": [12288, 256],
        }
        loaded = _unit_entry_from_dict(7, d)
        assert loaded.arena_layout == {
            5: (0, 1024), 7: (4096, 8192), 13: (12288, 256),
        }

    def test_oob_layout_roundtrip(self) -> None:
        """ARENA_POOL_DESIGN Phase 3: per-unit OOB buf_idx layout in slice."""
        from looseleaf_backend.manifest import (
            _unit_entry_from_dict,
            _unit_entry_to_dict,
        )
        entry = SemanticUnitEntry(
            unit_id=8,
            root_names=["dataset"],
            backend="checkpoint",
            oob_range=(42, 44),
            oob_layout={42: (0, 100), 43: (256, 200)},
        )
        d = _unit_entry_to_dict(entry)
        assert d["oob_layout"] == {"42": [0, 100], "43": [256, 200]}
        loaded = _unit_entry_from_dict(8, d)
        assert loaded.oob_layout == {42: (0, 100), 43: (256, 200)}

    def test_layouts_optional_when_none(self) -> None:
        """Empty / None layouts must not appear in the JSON."""
        from looseleaf_backend.manifest import (
            _unit_entry_from_dict,
            _unit_entry_to_dict,
        )
        entry = SemanticUnitEntry(
            unit_id=9, root_names=["x"], backend="ray",
        )
        d = _unit_entry_to_dict(entry)
        assert "arena_layout" not in d
        assert "oob_layout" not in d
        loaded = _unit_entry_from_dict(9, d)
        assert loaded.arena_layout is None
        assert loaded.oob_layout is None

    def test_layouts_legacy_load_compat(self) -> None:
        """Manifest entries written before Phase 3 must load with None layouts."""
        from looseleaf_backend.manifest import _unit_entry_from_dict
        legacy = {
            "root_names": ["legacy"],
            "backend": "checkpoint",
            "owned_sids": [1, 2],
        }
        entry = _unit_entry_from_dict(1, legacy)
        assert entry.arena_layout is None
        assert entry.oob_layout is None
        assert entry.owned_sids == [1, 2]

    def test_phase4_fields_roundtrip(self) -> None:
        """Phase 4: arena_host + slice sizes serialize cleanly."""
        from looseleaf_backend.manifest import (
            _unit_entry_from_dict,
            _unit_entry_to_dict,
        )
        entry = SemanticUnitEntry(
            unit_id=7,
            root_names=["model"],
            backend="checkpoint",
            arena_layout={1: (0, 512), 2: (512, 256)},
            oob_layout={10: (0, 1024)},
            arena_host="gpu-iad1",
            arena_slice_size=768,
            oob_slice_size=1024,
            oob_host="cpu-iad2",
        )
        d = _unit_entry_to_dict(entry)
        assert d["arena_host"] == "gpu-iad1"
        assert d["arena_slice_size"] == 768
        assert d["oob_slice_size"] == 1024
        loaded = _unit_entry_from_dict(7, d)
        assert loaded.arena_host == "gpu-iad1"
        assert loaded.arena_slice_size == 768
        assert loaded.oob_slice_size == 1024
        assert loaded.oob_host == "cpu-iad2"

    def test_phase4_fields_optional_when_none(self) -> None:
        """Phase 4 fields default to None and are omitted from JSON."""
        from looseleaf_backend.manifest import (
            _unit_entry_from_dict,
            _unit_entry_to_dict,
        )
        entry = SemanticUnitEntry(
            unit_id=8, root_names=["x"], backend="ray",
        )
        d = _unit_entry_to_dict(entry)
        assert "arena_host" not in d
        assert "arena_slice_size" not in d
        assert "oob_slice_size" not in d
        loaded = _unit_entry_from_dict(8, d)
        assert loaded.arena_host is None
        assert loaded.arena_slice_size is None
        assert loaded.oob_slice_size is None

    def test_phase4_legacy_load_compat(self) -> None:
        """Phase 3 manifests (no Phase 4 fields) deserialize without error."""
        from looseleaf_backend.manifest import _unit_entry_from_dict
        # Mimics a Phase 3 entry that already had arena_layout but no
        # arena_host / slice sizes (Phase 4 fields).
        phase3_entry = {
            "root_names": ["model"],
            "backend": "checkpoint",
            "owned_sids": [1, 2],
            "arena_layout": {"1": [0, 512], "2": [512, 256]},
            "oob_host": "gpu-iad1",
        }
        entry = _unit_entry_from_dict(3, phase3_entry)
        assert entry.arena_host is None
        assert entry.arena_slice_size is None
        assert entry.oob_slice_size is None
        # Phase 3 fields still present.
        assert entry.arena_layout == {1: (0, 512), 2: (512, 256)}
        assert entry.oob_host == "gpu-iad1"


class TestManifestSemanticFields:
    def test_encoding_kind_default(self) -> None:
        manifest = PersistenceManifest.empty()
        assert manifest.encoding_kind == "semantic_unit"

    def test_allocate_unit_id(self) -> None:
        manifest = PersistenceManifest.empty()
        assert manifest.allocate_unit_id() == 0
        assert manifest.allocate_unit_id() == 1
        assert manifest.allocate_unit_id() == 2

    def test_upsert_unit(self) -> None:
        manifest = PersistenceManifest.empty()
        entry = SemanticUnitEntry(
            unit_id=0,
            root_names=["model", "base_model"],
            backend="checkpoint",
        )
        manifest.upsert_unit(entry)
        assert manifest.unit_of("model") is entry
        assert manifest.unit_of("base_model") is entry
        assert manifest.unit_of("unknown") is None

    def test_remove_unit_roots(self) -> None:
        manifest = PersistenceManifest.empty()
        entry = SemanticUnitEntry(
            unit_id=0,
            root_names=["a", "b"],
            backend="ray",
        )
        manifest.upsert_unit(entry)
        manifest.remove_unit_roots({"a"})
        assert manifest.unit_of("a") is None
        assert manifest.unit_of("b") is entry

        manifest.remove_unit_roots({"b"})
        assert 0 not in manifest.units

    def test_save_load_roundtrip(self) -> None:
        manifest = PersistenceManifest.empty()
        manifest.encoding_kind = "semantic_unit"
        entry = SemanticUnitEntry(
            unit_id=manifest.allocate_unit_id(),
            root_names=["model"],
            backend="checkpoint",
            owned_sids=[0, 1],
            blob_ref="/dev/shm/ckpt/unit_0.pkl",
            imports=[RootRef(1, "base_model"), ObjRef(42)],
        )
        manifest.upsert_unit(entry)
        manifest.key_to_sid = {"0_123_456": 0}
        manifest.sid_devices = {0: "cuda:0"}
        manifest.xids[42] = (1, 17, 1)
        manifest.next_xid = 43

        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
            path = tmp.name
        try:
            manifest.save(path)
            loaded = PersistenceManifest.load(path)
            assert loaded.encoding_kind == "semantic_unit"
            assert len(loaded.units) == 1
            unit = loaded.units[0]
            assert unit.root_names == ["model"]
            assert unit.owned_sids == [0, 1]
            assert len(unit.imports) == 2
            assert isinstance(unit.imports[0], RootRef)
            assert isinstance(unit.imports[1], ObjRef)
            assert unit.imports[1].xid == 42
            assert loaded.xids == {42: (1, 17, 1)}
            assert loaded.next_xid == 43
            assert loaded.import_target(unit.imports[1]) == 1
            assert loaded.root_to_unit == {"model": 0}
            assert loaded.next_unit_id == 1
        finally:
            os.unlink(path)

    def test_to_from_json_roundtrip(self) -> None:
        manifest = PersistenceManifest.empty()
        manifest.encoding_kind = "semantic_unit"
        entry = SemanticUnitEntry(
            unit_id=manifest.allocate_unit_id(),
            root_names=["tokenizer"],
            backend="ray",
            blob_ref="00ff1234",
            imports=[RootRef(0, "model")],
        )
        manifest.upsert_unit(entry)
        loaded = PersistenceManifest.from_json(manifest.to_json())
        assert loaded.encoding_kind == "semantic_unit"
        assert len(loaded.units) == 1
        unit = loaded.units[0]
        assert unit.root_names == ["tokenizer"]
        assert unit.blob_ref == "00ff1234"
        assert len(unit.imports) == 1
        assert isinstance(unit.imports[0], RootRef)

    def test_backward_compat_no_encoding_kind_loads_empty_units(self) -> None:
        data = {
            "root_to_component": {},
            "components": {},
            "next_component_id": 0,
            "key_to_sid": {},
            "sid_devices": {},
        }
        with tempfile.NamedTemporaryFile(
            suffix=".json",
            mode="w",
            delete=False,
        ) as tmp:
            json.dump(data, tmp)
            path = tmp.name
        try:
            loaded = PersistenceManifest.load(path)
            assert loaded.encoding_kind == "semantic_unit"
            assert len(loaded.units) == 0
        finally:
            os.unlink(path)


class TestXidTable:
    def test_next_xid_written_unconditionally(self) -> None:
        # Like next_unit_id / next_oob_idx: an empty manifest snapshot must
        # not reset the counter (xids are permanent ids).
        m = PersistenceManifest.empty()
        m.allocate_xid(); m.allocate_xid()
        loaded = PersistenceManifest.from_json(m.to_json())
        assert loaded.next_xid == 2
        assert loaded.xids == {}

    def test_rows_owned_by_and_json_roundtrip(self) -> None:
        m = PersistenceManifest.empty()
        m.xids = {1: (7, 3, 2), 2: (7, 9, 1), 3: (8, 0, 1)}
        loaded = PersistenceManifest.from_json(m.to_json())
        assert loaded.xids == m.xids
        assert sorted(loaded.rows_owned_by(7)) == [(1, 3), (2, 9)]
        assert loaded.import_target(ObjRef(3)) == 8
        assert loaded.import_target(ObjRef(99)) is None
