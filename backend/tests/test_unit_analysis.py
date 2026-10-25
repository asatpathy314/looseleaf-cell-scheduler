# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn

from looseleaf_backend.manifest import (
    PersistenceManifest,
    SemanticUnitEntry,
)
from looseleaf_backend.unit_analysis import classify_accessed_vars


class TestClassification:
    def test_all_new(self) -> None:
        manifest = PersistenceManifest.empty()
        result = classify_accessed_vars(
            defs=["model", "tokenizer", "config"],
            refs=[],
            manifest=manifest,
        )
        assert result.new_defs == ["model", "tokenizer", "config"]
        assert result.redefined == []
        assert result.refs_only == []

    def test_refs_only(self) -> None:
        manifest = PersistenceManifest.empty()
        entry = SemanticUnitEntry(
            unit_id=0,
            root_names=["model"],
            backend="checkpoint",
        )
        manifest.upsert_unit(entry)
        result = classify_accessed_vars(
            defs=["trainer"],
            refs=["model"],
            manifest=manifest,
        )
        assert result.refs_only == ["model"]
        assert result.new_defs == ["trainer"]

    def test_redefined(self) -> None:
        manifest = PersistenceManifest.empty()
        entry = SemanticUnitEntry(
            unit_id=0,
            root_names=["model"],
            backend="checkpoint",
        )
        manifest.upsert_unit(entry)
        result = classify_accessed_vars(
            defs=["model"],
            refs=[],
            manifest=manifest,
        )
        assert result.redefined == ["model"]
        assert result.new_defs == []
