# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""Cross-unit sharing of interior objects through anchored memo segments
(docs/design/08 §3.1 row 4, §3.4 ③-④, §3.5 ③) at the pickler level.

No walkers, no export gate: an interior object is shareable iff it sits in
another unit's segment; the consumer emits ``ObjRef(xid)`` and restore
resolves the xid through the anchor table.
"""
from __future__ import annotations

import tempfile

import pytest

torch = pytest.importorskip("torch")

from looseleaf_backend.manifest import ObjRef
from looseleaf_backend.segments import SegmentRegistry
from looseleaf_backend.unit_pickler import (
    pickle_semantic_unit,
    unpickle_semantic_unit,
)

SHM_DIR = tempfile.mkdtemp(prefix="test_segment_share_")


class Holder:
    def __init__(self) -> None:
        self.items = [1, 2, 3]
        self.cfg = {"lr": 0.1, "name": "run1"}


class WithCustomReduce:
    def __init__(self) -> None:
        self.payload = {"k": [9, 9]}

    def __reduce__(self):
        return (WithCustomReduce, ())


class TestCrossUnitShareRoundtrip:
    def test_attr_handle_share_and_restore(self) -> None:
        """A second unit that holds ``holder.items`` emits ObjRef(xid)
        against the owner's anchored segment, and restore resolves the
        xid back to the same object."""
        holder = Holder()
        payload = {"holder": holder}
        _, p1 = pickle_semantic_unit(payload, SHM_DIR, backend="ray")
        reg = SegmentRegistry()
        reg.replace_from_pickler("s", 0, p1)
        loc = reg.locate("s", id(holder.items))
        assert loc[0] == 0
        reg.begin_save("s", 7)

        rows: dict = {}
        blob2, p2 = pickle_semantic_unit(
            {"ref": holder.items}, SHM_DIR, backend="ray",
            projection=reg.proj_of("s"), uid=1, exclude_uids={1}, rows=rows,
        )
        # first share of holder.items → xid 7 allocated, row at (owner 0, idx)
        assert rows == {7: (0, loc[1], 0)}
        assert ObjRef(7) in p2._emitted_refs
        assert reg.anchored("s", 7) is holder.items

        result, _ = unpickle_semantic_unit(
            blob2, {}, SHM_DIR, "cpu",
            resolve_objref={7: holder.items}.__getitem__,
        )
        assert result["ref"] is holder.items

    def test_repickle_re_anchors_same_object(self) -> None:
        """Row slots are re-derivable: after the owner re-pickles, the
        shared object is found again in the fresh segment (possibly at a
        different memo index — the row is rewritten, not the consumer)."""
        holder = Holder()
        payload = {"holder": holder}
        reg = SegmentRegistry()
        _, p1 = pickle_semantic_unit(payload, SHM_DIR, backend="ray")
        reg.replace_from_pickler("s", 0, p1)
        idx1 = reg.locate("s", id(holder.items))[1]

        holder.extra = list(range(10))          # restructure the owner
        _, p2 = pickle_semantic_unit(payload, SHM_DIR, backend="ray")
        reg.replace_from_pickler("s", 0, p2)
        uid, idx2 = reg.locate("s", id(holder.items))
        assert uid == 0
        assert reg.segment("s", 0)[id(holder.items)] == (idx2, holder.items)
        assert isinstance(idx1, int) and isinstance(idx2, int)

    def test_custom_reduce_object_is_shareable_as_a_whole(self) -> None:
        """No walker boundary any more: a custom-reduce object in the
        owner's memo is a share candidate like any other memo entry."""
        holder = Holder()
        holder.cr = WithCustomReduce()
        _, p1 = pickle_semantic_unit({"holder": holder}, SHM_DIR, backend="ray")
        reg = SegmentRegistry()
        reg.replace_from_pickler("s", 0, p1)
        assert reg.locate("s", id(holder.cr)) is not None

    def test_reduce_transients_do_not_alias_live_objects(self) -> None:
        """Transients from ``__reduce__`` sit in the segment (anchored,
        inert). A fresh live object can never collide with one by id
        while the segment is alive — that is the anchoring invariant."""
        holder = Holder()
        holder.cr = WithCustomReduce()
        _, p1 = pickle_semantic_unit({"holder": holder}, SHM_DIR, backend="ray")
        reg = SegmentRegistry()
        seg = reg.replace_from_pickler("s", 0, p1)
        fresh = [object() for _ in range(1000)]
        for f in fresh:
            assert id(f) not in seg or seg[id(f)][1] is f
