# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""SegmentRegistry — anchored memo segments (docs/design/08 §3.1 row 4).

Behavioural tests only: what the projection resolves, what stays alive,
what gets evicted. No dependence on the pickler wiring (wave-1 C2).
"""
from __future__ import annotations

import gc
import io
import pickle
import weakref

from looseleaf_backend.segments import SegmentRegistry


def _seg(*objs, start: int = 0):
    return {id(o): (start + i, o) for i, o in enumerate(objs)}


class TestProjection:
    def test_replace_projects_entries(self) -> None:
        r = SegmentRegistry()
        a, b = {"a": 1}, [1, 2]
        r.replace("s", 1, _seg(a, b))
        assert r.locate("s", id(a)) == (1, 0)
        assert r.locate("s", id(b)) == (1, 1)
        assert r.segment("s", 1)[id(a)][1] is a

    def test_replace_is_wholesale(self) -> None:
        r = SegmentRegistry()
        a, b = {"a": 1}, [1, 2]
        r.replace("s", 1, _seg(a, b))
        c = {"c": 3}
        r.replace("s", 1, _seg(c))
        assert r.locate("s", id(a)) is None and r.locate("s", id(b)) is None
        assert r.locate("s", id(c)) == (1, 0)

    def test_most_recent_generation_wins(self) -> None:
        r = SegmentRegistry()
        shared = [0]
        r.replace("s", 1, _seg(shared))
        r.replace("s", 2, _seg(shared))
        assert r.locate("s", id(shared)) == (2, 0)
        r.replace("s", 1, _seg({"x": 1}, shared))
        assert r.locate("s", id(shared)) == (1, 1)
        # Dropping the loser must not remove the winner's entry.
        r.drop_unit("s", 2)
        assert r.locate("s", id(shared)) == (1, 1)

    def test_locate_reflects_latest_state(self) -> None:
        r = SegmentRegistry()
        a = {"a": 1}
        assert r.locate("s", id(a)) is None
        r.replace("s", 1, _seg(a))
        assert r.locate("s", id(a)) == (1, 0)


class TestAnchors:
    def test_anchor_xid_roundtrip(self) -> None:
        r = SegmentRegistry()
        obj = {"k": 1}
        r.anchor("s", 42, obj)
        assert r.anchored("s", 42) is obj
        assert r.xid_of("s", obj) == 42
        # xids never appear as projection values: the projection carries
        # owner coordinates only, so the owner's re-dump can inline.
        assert r.locate("s", id(obj)) is None

    def test_anchor_survives_owner_replace(self) -> None:
        # The owner dropped the object from its structure; consumers still
        # reference xid 42 — the anchor keeps it alive and resolvable by
        # xid_of, while it is no longer discoverable through the owner.
        r = SegmentRegistry()
        obj = {"k": 1}
        r.replace("s", 1, _seg(obj))
        r.anchor("s", 42, obj)
        r.replace("s", 1, _seg({"other": 2}))
        assert r.locate("s", id(obj)) is None
        assert r.anchored("s", 42) is obj
        assert r.xid_of("s", obj) == 42

    def test_anchored_object_projects_to_its_owner(self) -> None:
        r = SegmentRegistry()
        obj = {"k": 1}
        r.anchor("s", 42, obj)
        r.replace("s", 1, _seg(obj))
        assert r.locate("s", id(obj)) == (1, 0)
        assert r.xid_of("s", obj) == 42

    def test_release_clears_everything(self) -> None:
        r = SegmentRegistry()
        obj = {"k": 1}
        r.anchor("s", 42, obj)
        r.release("s", 42)
        assert r.anchored("s", 42) is None
        assert r.xid_of("s", obj) is None

    def test_anchor_keeps_object_alive_release_frees_it(self) -> None:
        class Foo:
            pass

        r = SegmentRegistry()
        obj = Foo()
        ref = weakref.ref(obj)
        r.anchor("s", 7, obj)
        del obj
        gc.collect()
        assert ref() is not None
        r.release("s", 7)
        gc.collect()
        assert ref() is None

    def test_segment_replacement_frees_transients(self) -> None:
        class Foo:
            pass

        r = SegmentRegistry()
        transient = Foo()
        ref = weakref.ref(transient)
        r.replace("s", 1, _seg(transient))
        del transient
        gc.collect()
        assert ref() is not None          # alive: anchored by the segment
        r.replace("s", 1, _seg({"new": 1}))
        gc.collect()
        assert ref() is None              # died with its segment


class TestLifecycle:
    def test_prune_drops_dead_units(self) -> None:
        r = SegmentRegistry()
        a, b = {"a": 1}, {"b": 2}
        r.replace("s", 1, _seg(a))
        r.replace("s", 2, _seg(b))
        r.prune("s", {2})
        assert r.segment("s", 1) is None
        assert r.locate("s", id(a)) is None
        assert r.locate("s", id(b)) == (2, 0)

    def test_drop_unit_keeps_anchors(self) -> None:
        r = SegmentRegistry()
        obj = {"k": 1}
        r.replace("s", 1, _seg(obj))
        r.anchor("s", 42, obj)
        r.drop_unit("s", 1)
        assert r.anchored("s", 42) is obj
        assert r.xid_of("s", obj) == 42
        assert r.locate("s", id(obj)) is None

    def test_drop_session_and_drop_all(self) -> None:
        r = SegmentRegistry()
        r.replace("s1", 1, _seg({"a": 1}))
        r.anchor("s1", 1, {"x": 1})
        r.replace("s2", 1, _seg({"b": 2}))
        r.drop_session("s1")
        assert r.n_entries("s1") == 0 and r.anchored("s1", 1) is None
        assert r.n_entries("s2") == 1
        r.drop_all()
        assert r.n_entries() == 0

    def test_cap_evicts_least_recently_replaced(self) -> None:
        r = SegmentRegistry(cap_entries=4)
        r.replace("s", 1, _seg({"a": 1}, {"b": 2}))
        r.replace("s", 2, _seg({"c": 3}, {"d": 4}))
        r.replace("s", 3, _seg({"e": 5}, {"f": 6}))      # over cap → evict uid 1
        assert r.segment("s", 1) is None
        assert r.segment("s", 2) is not None and r.segment("s", 3) is not None
        assert r.n_entries("s") == 4

    def test_cap_never_evicts_protected_or_just_replaced(self) -> None:
        r = SegmentRegistry(cap_entries=3)
        r.replace("s", 1, _seg({"a": 1}, {"b": 2}))
        r.replace("s", 2, _seg({"c": 3}, {"d": 4}), protect={1})   # both protected
        assert r.segment("s", 1) is not None and r.segment("s", 2) is not None
        assert r.n_entries("s") == 4                                # over cap, tolerated


class TestPickleShapes:
    def test_pickler_and_unpickler_segments(self) -> None:
        # The segment is exactly pickler.memo.copy(): id → (memo_idx, obj)
        # with the live object anchored; the unpickler side gives the same
        # memo index for the restored counterpart (row idx portability).
        shared = [1, 2, 3]
        payload = {"a": shared, "b": shared}
        buf = io.BytesIO()
        p = pickle.Pickler(buf, protocol=5)
        p.dump(payload)
        r = SegmentRegistry()
        seg = r.replace_from_pickler("s", 1, p)
        idx, obj = seg[id(shared)]
        assert obj is shared
        assert r.locate("s", id(shared)) == (1, idx)

        u = pickle.Unpickler(io.BytesIO(buf.getvalue()))
        restored = u.load()
        useg = r.replace_from_unpickler("s2", 1, u)
        ridx, robj = useg[id(restored["a"])]
        assert robj is restored["a"] is restored["b"]
        assert ridx == idx
