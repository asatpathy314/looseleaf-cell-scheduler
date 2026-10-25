# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""Semantic traversal: type-dispatched child enumeration for unit construction.

Unlike gc.get_referents() which follows C-level tp_traverse pointers,
semantic_children() follows Python-visible structure only.  The key win is
NOT fewer nodes per se (tokenizer's 151K BPE tuples are Python objects),
but incremental traversal: once a unit boundary is hit (stop_at_ids),
traversal stops — e.g. trainer (247K nodes) becomes ~6 owned + imports.

Design notes are inline throughout this module.
"""
from __future__ import annotations

import types
from dataclasses import dataclass, field

# Leaf types: never traverse into these
_LEAF_TYPES: tuple[type, ...] = (
    int, float, str, bytes, bool, type(None),
    complex, bytearray, memoryview,
    type,
    types.FunctionType,
    types.BuiltinFunctionType,
    types.BuiltinMethodType,
    types.MethodType,
    types.ModuleType,
)

# Try to add torch/numpy leaf types
try:
    import torch as _torch
    _LEAF_TYPES = _LEAF_TYPES + (
        _torch.dtype,
        _torch.device,
        _torch.layout,
    )
except Exception:
    _torch = None  # type: ignore[assignment]

try:
    import numpy as _np
except Exception:
    _np = None  # type: ignore[assignment]


def semantic_children(obj: object) -> list[object]:
    """Return Python-visible children of *obj* for semantic traversal.

    Type dispatch rules (Design §8.2):
    - dict → keys + values
    - list/tuple/set/frozenset → elements
    - Tensor → record storage externally, return [] (don't traverse internals)
    - ndarray → [base] if base present, else []
    - __dict__ → values
    - __slots__ → populated slot values
    - functions/modules/types/scalars → [] (leaf)
    - unknown C-extension → [] (leaf)
    """
    if isinstance(obj, _LEAF_TYPES):
        return []

    # torch.Tensor: record storage externally, leaf for traversal
    if _torch is not None and isinstance(obj, _torch.Tensor):
        return []

    # torch.UntypedStorage / TypedStorage: leaf
    if _torch is not None and isinstance(obj, (_torch.UntypedStorage, _torch.storage.TypedStorage)):
        return []

    # numpy.ndarray: only traverse base
    if _np is not None and isinstance(obj, _np.ndarray):
        if obj.base is not None:
            return [obj.base]
        return []

    # dict: keys + values
    if isinstance(obj, dict):
        children: list[object] = []
        children.extend(obj.keys())
        children.extend(obj.values())
        return children

    # list / tuple / set / frozenset: elements
    if isinstance(obj, (list, tuple, set, frozenset)):
        return list(obj)

    # General objects: __dict__ values + __slots__ values
    children = []

    # __dict__
    try:
        d = obj.__dict__
        if isinstance(d, dict):
            children.extend(d.values())
    except AttributeError:
        pass

    # __slots__
    for cls in type(obj).__mro__:
        slots = getattr(cls, "__slots__", ())
        if isinstance(slots, str):
            slots = (slots,)
        for slot in slots:
            try:
                children.append(getattr(obj, slot))
            except AttributeError:
                pass  # unpopulated slot

    return children


def _get_tensor_storage_sid(
    obj: object,
    sid_lookup: dict[tuple[int, int], int] | None,
) -> int | None:
    """If *obj* is a Tensor, resolve its SID via sid_lookup (ptr_to_sid)."""
    if _torch is None or sid_lookup is None:
        return None
    if not isinstance(obj, _torch.Tensor):
        return None
    try:
        us = obj.untyped_storage()
        dev_idx = us.device.index if us.device.type == "cuda" else -1
        if dev_idx is None:
            dev_idx = 0
        ptr_key = (us.data_ptr(), dev_idx)
        return sid_lookup.get(ptr_key)
    except Exception:
        return None


@dataclass
class TraversalResult:
    """Result of bounded semantic traversal."""
    visited_ids: set[int] = field(default_factory=set)
    storage_sids: set[int] = field(default_factory=set)
    boundary_hits: dict[int, str] = field(default_factory=dict)
    # id(obj) → "root" | "export" | "provisional" for debugging


def semantic_traverse(
    roots: list[object],
    *,
    stop_at_ids: set[int] | None = None,
    sid_lookup: dict[tuple[int, int], int] | None = None,
) -> TraversalResult:
    """Iterative DFS over Python-visible object graph with boundary stopping.

    Args:
        roots: Starting objects for traversal.
        stop_at_ids: Set of id(obj) at which to stop descent (unit boundaries).
            Objects matching stop_at_ids are NOT added to visited_ids.
        sid_lookup: ptr_to_sid mapping for resolving Tensor → SID.

    Returns:
        TraversalResult with visited ids, collected SIDs, and boundary hits.
    """
    stop = stop_at_ids or set()
    result = TraversalResult()
    stack: list[object] = list(roots)

    while stack:
        obj = stack.pop()
        oid = id(obj)

        if oid in result.visited_ids:
            continue

        # Boundary check: stop at known roots/exports
        if oid in stop:
            result.boundary_hits[oid] = "boundary"
            continue

        # Skip leaf types entirely (don't record id, don't traverse)
        if isinstance(obj, _LEAF_TYPES):
            continue

        result.visited_ids.add(oid)

        # Record tensor SID
        sid = _get_tensor_storage_sid(obj, sid_lookup)
        if sid is not None:
            result.storage_sids.add(sid)

        # Expand children
        stack.extend(semantic_children(obj))

    return result
