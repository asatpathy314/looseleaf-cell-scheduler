# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""Unit analysis: classification of a cell's defs/refs against the manifest.

Only ``classify_accessed_vars`` is live. The pre-pickle unit-construction
algorithm that used to live here (``analyze_units``, live export
candidates, provisional imports, SID ownership validation) had no callers
and was deleted with the identity redesign (docs/design/08 §4).
"""
from __future__ import annotations

from dataclasses import dataclass

from looseleaf_backend.manifest import PersistenceManifest


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------

@dataclass
class ClassificationResult:
    """Result of classify_accessed_vars."""
    refs_only: list[str]      # existing persisted roots touched only via refs
    redefined: list[str]      # existing persisted roots now in defs
    new_defs: list[str]       # brand-new variables


def classify_accessed_vars(
    defs: list[str],
    refs: list[str],
    manifest: PersistenceManifest,
) -> ClassificationResult:
    """Classify defs ∪ refs into refs-only, redefined, and new defs."""
    defs_set = set(defs)
    refs_only = []
    redefined = []
    new_defs = []

    for name in refs:
        if name not in defs_set:
            if manifest.unit_of(name) is not None:
                refs_only.append(name)
            # refs to non-persisted vars are ignored (local/transient)

    for name in defs:
        if manifest.unit_of(name) is not None:
            redefined.append(name)
        else:
            new_defs.append(name)

    return ClassificationResult(
        refs_only=refs_only,
        redefined=redefined,
        new_defs=new_defs,
    )


# ---------------------------------------------------------------------------
# Live index builders
# ---------------------------------------------------------------------------
