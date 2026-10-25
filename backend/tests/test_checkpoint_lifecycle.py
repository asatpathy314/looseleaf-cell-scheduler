# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
from __future__ import annotations

from pathlib import Path

import pytest

# Phase 5 removed ``warmup_arena`` / donor-arena reuse, and the flag-day
# pool-only cleanup removed the on-disk-arena pinning (``_pinned_arenas`` /
# ``_unpin_storage`` / ``arena_load_storages``). The tests that exercised that
# legacy orchestration were deleted with the functions they pinned.


def test_topo_sort_raises_on_cycle_with_diag() -> None:
    """Regression: ``_topo_sort_units`` previously returned a partial
    ``result`` (silently dropping cycle members) when the manifest's
    imports graph contained a cycle. The dropped units never made it
    into ``restored_roots``, and a *different* unit's pickle stream
    later raised ``RootRef(X, 'name') not found in restored_roots``
    with no link back to the cycle.

    Now ``_topo_sort_units`` raises explicitly when it can't order
    every required uid, dumping the cycle members + their imports."""
    from looseleaf_backend.checkpoint import _topo_sort_units
    from looseleaf_backend.manifest import (
        ObjRef,
        PersistenceManifest,
        RootRef,
        SemanticUnitEntry,
    )

    manifest = PersistenceManifest.empty()
    # Two units pointing at each other = cycle
    manifest.units[1] = SemanticUnitEntry(
        unit_id=1, root_names=["base_model"], backend="checkpoint",
        imports=[ObjRef(87)],
    )
    manifest.xids[87] = (2, 87, 1)   # xid 87 lives in unit 2 → back-edge
    manifest.units[2] = SemanticUnitEntry(
        unit_id=2, root_names=["trainer"], backend="checkpoint",
        imports=[RootRef(1, "base_model")],
    )
    # Plus an unrelated unit that CAN be sorted (in_degree=0).
    manifest.units[3] = SemanticUnitEntry(
        unit_id=3, root_names=["tokenizer"], backend="ray",
        imports=[],
    )

    with pytest.raises(RuntimeError) as exc_info:
        _topo_sort_units(manifest, {1, 2, 3})
    msg = str(exc_info.value)
    # Tells caller it's a cycle and how many members.
    assert "cycle" in msg.lower()
    assert "2 of 3" in msg
    # Dumps both cycle members with their roots + imports.
    assert "base_model" in msg
    assert "trainer" in msg
    assert "imports→" in msg
    # Unrelated unit (uid=3 tokenizer) is NOT in the dump.
    assert "tokenizer" not in msg


def test_topo_sort_returns_full_order_when_acyclic() -> None:
    """Sanity: happy path still returns all required units in
    dependency order without raising."""
    from looseleaf_backend.checkpoint import _topo_sort_units
    from looseleaf_backend.manifest import (
        PersistenceManifest, RootRef, SemanticUnitEntry,
    )

    manifest = PersistenceManifest.empty()
    # 1 → 2 → 3 (linear chain)
    manifest.units[1] = SemanticUnitEntry(
        unit_id=1, root_names=["a"], backend="ray",
        imports=[RootRef(2, "b")],
    )
    manifest.units[2] = SemanticUnitEntry(
        unit_id=2, root_names=["b"], backend="ray",
        imports=[RootRef(3, "c")],
    )
    manifest.units[3] = SemanticUnitEntry(
        unit_id=3, root_names=["c"], backend="ray",
        imports=[],
    )

    order = _topo_sort_units(manifest, {1, 2, 3})
    assert set(order) == {1, 2, 3}
    # Topo invariant: each uid comes after all its deps.
    pos = {uid: i for i, uid in enumerate(order)}
    assert pos[3] < pos[2] < pos[1]


def test_region_closure_includes_referenced_owners() -> None:
    """docs/design/08 §Wave-2, 2.5: the region closure adds the owners of
    SIDs a closure unit references (their bytes are needed) without adding
    them to the unpickle closure (their blobs are not)."""
    from looseleaf_backend.checkpoint import (
        _compute_region_closure,
        _compute_unit_closure,
    )
    from looseleaf_backend.manifest import PersistenceManifest, SemanticUnitEntry

    m = PersistenceManifest.empty()
    m.upsert_unit(SemanticUnitEntry(0, ["model"], "checkpoint", owned_sids=[1, 2, 3]))
    m.upsert_unit(SemanticUnitEntry(
        1, ["optimizer"], "checkpoint", owned_sids=[4],
        referenced_sids=[1, 2],       # references model's storages, no ObjRef
    ))
    # optimizer has no import edge to the model → unit closure is just itself
    assert _compute_unit_closure(m, {"optimizer"}) == {1}
    # region closure pulls in the model (owner of the referenced SIDs)
    assert _compute_region_closure(m, {"optimizer"}) == {0, 1}
    # a unit that references nothing external → region == unit closure
    assert _compute_region_closure(m, {"model"}) == {0}


def test_dtype_map_covers_every_torch_dtype_and_errors_clearly() -> None:
    """The dynamic _DTYPE_MAP must resolve every dtype this torch build knows
    (float8/complex32/uint16-64/quantized/…), and an unknown string must raise
    a clear restore error rather than a bare KeyError."""
    import torch
    from looseleaf_backend.checkpoint import _DTYPE_MAP, _dtype_from_str

    for _name in dir(torch):
        _obj = getattr(torch, _name, None)
        if isinstance(_obj, torch.dtype):
            assert _dtype_from_str(str(_obj)) is _obj, str(_obj)
    # float8 / complex32 were absent from the old hand-maintained map.
    assert "torch.complex32" in _DTYPE_MAP
    with pytest.raises(Exception):
        _dtype_from_str("torch.definitely_not_a_dtype")
