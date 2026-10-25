# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""Anchored memo segments — the discovery table for cross-unit identity.

docs/design/08-identity-and-the-pickler.md §3.1 (row 4), §3.4 ④, §3.5 ③.

A *segment* is one unit's last pickle memo, kept whole::

    Segment = {id(obj): (memo_idx, obj)}      # == pickler.memo.copy()

Keeping ``obj`` in the value is the *anchor*: while the segment lives the
object cannot be freed, so its address cannot be recycled, so ``id``
equality between a live object and a segment entry is object identity.
That is what lets ``persistent_id`` treat a hit as a proof (no walker, no
verification, no budget): the memo is a free by-product of the dump and
already enumerates every object pickle gave an identity to.

Per worker process there is one registry; state is keyed by session key.
The hot tables live in a C ``Projection`` object (one per session) — the C
``FastPersistentId`` queries it in place, so nothing is copied per dump:

* ``pmap`` — ``id(obj) → (owner_uid, memo_idx)``, owner coordinates only
  (an object's xid is looked up on ``xmap``/``amap``, never a pmap value —
  the owner's own re-dump must inline, and exclusion is by owner uid).
* ``xmap`` — ``id(obj) → xid`` and ``amap`` — ``xid → obj`` (one strong ref
  per row). Rows outlive segments (the owner may drop the object while
  consumers still reference it — see escrow in unit_graph), so xid anchors
  are held separately and released only when the row is dropped.

The Python side keeps the segment dicts (for staging, re-slotting and the
cap) and maintains the C ``Projection`` incrementally through
``replace``/``stage``/``drop_unit`` — never rebuilt per save.

Safety valve (08 §3.8): a per-session entry cap over the resident segments.
On overflow the least recently replaced segments are evicted; those units'
interiors simply stop being discoverable (consumers inline copies). It is a
resource cap, not a semantic threshold.
"""
from __future__ import annotations

import os
import threading
from typing import Any, Iterable

import torch

from looseleaf_backend._log import dlog
from looseleaf_backend._memo_ext import Projection

Segment = dict[int, tuple[int, Any]]
Loc = tuple[int, int]

_DEFAULT_CAP = int(os.environ.get("LOOSELEAF_SEGMENT_CAP_ENTRIES", "2000000"))


def drop_tensors(segment: Segment) -> Segment:
    """Remove torch tensors/Parameters from a segment (docs/design/08
    §Wave-2, 2.3). Tensors never enter the xid/ObjRef system — their bytes
    go through SIDs and their structure is re-serialised by each unit — so
    they must not be discoverable as shareable interior objects. Excluding
    them here is the single point that keeps them out of the projection."""
    return {
        oid: (idx, obj)
        for oid, (idx, obj) in segment.items()
        if not isinstance(obj, torch.Tensor)
    }


class SegmentRegistry:
    """Worker-local registry of anchored memo segments and xid anchors.

    The discovery tables (pmap/xmap/amap + the xid allocator) live in a C
    ``Projection`` per session; the Python side holds the segment dicts and
    orchestrates staging, re-slotting and the cap.
    """

    def __init__(self, cap_entries: int | None = None) -> None:
        self._cap = _DEFAULT_CAP if cap_entries is None else int(cap_entries)
        self._lock = threading.RLock()
        self._segments: dict[str, dict[int, Segment]] = {}
        self._proj: dict[str, Projection] = {}
        self._order: dict[str, dict[int, int]] = {}
        self._tick = 0

    # ------------------------------------------------------------------
    # projection handle (for the pickler) + xid allocator
    # ------------------------------------------------------------------

    def proj_of(self, session: str) -> Projection:
        """The session's live C ``Projection`` (handed to the pickler)."""
        with self._lock:
            p = self._proj.get(session)
            if p is None:
                p = Projection()
                self._proj[session] = p
            return p

    def begin_save(self, session: str, next_xid: int) -> None:
        self.proj_of(session).begin_save(int(next_xid))

    def next_xid(self, session: str) -> int:
        return self.proj_of(session).next_xid()

    def locate(self, session: str, obj_id: int) -> Loc | None:
        return self.proj_of(session).locate(obj_id)

    # ------------------------------------------------------------------
    # segments
    # ------------------------------------------------------------------

    def replace_from_pickler(
        self, session: str, uid: int, pickler: Any, protect: Iterable[int] = (),
    ) -> Segment:
        """Install ``pickler.memo`` as the unit's live segment (after a dump)."""
        return self.replace(
            session, uid, drop_tensors(dict(pickler.memo.copy())), protect,
        )

    def replace_from_unpickler(
        self, session: str, uid: int, unpickler: Any, protect: Iterable[int] = (),
    ) -> Segment:
        """Install ``unpickler.memo`` as the unit's live segment (after a load)."""
        memo = unpickler.memo.copy()
        segment: Segment = {
            id(obj): (idx, obj)
            for idx, obj in memo.items()
            if not isinstance(obj, torch.Tensor)
        }
        return self.replace(session, uid, segment, protect)

    def replace(
        self, session: str, uid: int, segment: Segment, protect: Iterable[int] = (),
    ) -> Segment:
        """Install ``segment`` as unit ``uid``'s current live segment.

        The fresh segment's objects are set into the projection as
        ``(uid, memo_idx)`` (most recent generation wins); the previous
        segment's entries for objects that left the unit are then removed.
        """
        with self._lock:
            proj = self.proj_of(session)
            segs = self._segments.setdefault(session, {})
            old = segs.get(uid)
            proj.put_segment(uid, segment)
            if old:
                proj.del_segment_stale(uid, old, segment)
            segs[uid] = segment
            self._touch(session, uid)
            self._enforce_cap(session, keep={uid, *protect})
            return segment

    def segment(self, session: str, uid: int) -> Segment | None:
        with self._lock:
            return self._segments.get(session, {}).get(uid)

    def drop_unit(self, session: str, uid: int) -> None:
        """Forget a unit's segment (its xid anchors are untouched)."""
        with self._lock:
            segs = self._segments.get(session)
            if not segs:
                return
            old = segs.pop(uid, None)
            self._order.get(session, {}).pop(uid, None)
            if old:
                self.proj_of(session).del_segment(uid, old)

    def prune(self, session: str, live_uids: Iterable[int]) -> None:
        """Drop segments of units that are no longer in the manifest."""
        live = set(live_uids)
        with self._lock:
            for uid in list(self._segments.get(session, {})):
                if uid not in live:
                    self.drop_unit(session, uid)

    def drop_session(self, session: str) -> None:
        with self._lock:
            for table in (self._segments, self._proj, self._order):
                table.pop(session, None)

    def drop_all(self) -> None:
        with self._lock:
            for table in (self._segments, self._proj, self._order):
                table.clear()

    # ------------------------------------------------------------------
    # staging (save path — revertible, discoverable to later dumps)
    # ------------------------------------------------------------------

    def stage(self, session: str, uid: int, segment: Segment) -> None:
        """Make ``segment`` discoverable to units dumped later in this save
        (not yet installed as the unit's live segment; ``commit_segment``
        finalizes, ``unstage`` reverts)."""
        with self._lock:
            self.proj_of(session).put_segment(uid, segment)

    def unstage(self, session: str, uid: int, segment: Segment) -> None:
        """Revert a staged generation (unit skipped or reverted this save)."""
        with self._lock:
            proj = self.proj_of(session)
            proj.del_segment_exact(uid, segment)
            live = self._segments.get(session, {}).get(uid)
            if live:
                proj.put_segment_absent(uid, live)

    def commit_segment(
        self, session: str, uid: int, segment: Segment, protect: Iterable[int] = (),
    ) -> None:
        """Install a staged segment as the unit's live segment (its objects
        are already in the projection from ``stage``)."""
        with self._lock:
            proj = self.proj_of(session)
            segs = self._segments.setdefault(session, {})
            old = segs.get(uid)
            if old:
                proj.del_segment_stale(uid, old, segment)
            segs[uid] = segment
            self._touch(session, uid)
            self._enforce_cap(session, keep={uid, *protect})

    # ------------------------------------------------------------------
    # anchors (one strong ref per xid row) — delegated to the C Projection
    # ------------------------------------------------------------------

    def anchor(self, session: str, xid: int, obj: Any) -> None:
        self.proj_of(session).anchor(int(xid), obj)

    def anchored(self, session: str, xid: int) -> Any | None:
        return self.proj_of(session).anchored(int(xid))

    def xid_of(self, session: str, obj: Any) -> int | None:
        return self.proj_of(session).xid_of(obj)

    def release(self, session: str, xid: int) -> None:
        self.proj_of(session).release(int(xid))

    def n_anchors(self, session: str) -> int:
        return self.proj_of(session).n_anchors()

    # ------------------------------------------------------------------
    # accounting / cap
    # ------------------------------------------------------------------

    def n_entries(self, session: str | None = None) -> int:
        with self._lock:
            if session is not None:
                return sum(len(s) for s in self._segments.get(session, {}).values())
            return sum(
                len(s) for segs in self._segments.values() for s in segs.values()
            )

    def _touch(self, session: str, uid: int) -> None:
        self._tick += 1
        self._order.setdefault(session, {})[uid] = self._tick

    def _enforce_cap(self, session: str, keep: set[int]) -> None:
        # Called under the lock.
        if self._cap is None or self._cap <= 0:
            return
        segs = self._segments.get(session, {})
        order = self._order.get(session, {})
        while self.n_entries(session) > self._cap:
            victims = [uid for uid in sorted(order, key=order.get) if uid not in keep]
            if not victims:
                break
            victim = victims[0]
            n = len(segs.get(victim, ()))
            self.drop_unit(session, victim)
            dlog(
                level=0, depth=2, tag="SEGMENT-EVICT",
                msg=(
                    f"session={session!r} uid={victim} entries={n} "
                    f"(cap {self._cap}); its interiors are no longer shareable"
                ),
            )


REGISTRY = SegmentRegistry()
