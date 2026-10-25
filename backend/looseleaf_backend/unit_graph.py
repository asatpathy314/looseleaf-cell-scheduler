# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""Unit graph save orchestrator (docs/design/08 §3.4).

Implements the semantic unit save pipeline:
1. Classify defs/refs; same-cell alias detection; known_roots
2. GPU refs: blob reuse + dirty SID registration
3. CPU refs: re-pickle (every save — no dirty signal for Python objects)
4. New/redefined defs: pickle
   Each dump discovers shared interior objects through the registry's
   projection of the other units' anchored memo segments and emits
   ``ObjRef(xid)``; the per-save ``_SaveTxn`` stages segments and xid
   slot updates and commits them once, after contagion/redefinition.
5. Reference contagion (06 §5), redefinition, txn commit, cycle check,
   manifest upsert, absence commit, invariants.
"""
from __future__ import annotations

import gc
import io
import os
import time as _time
from dataclasses import dataclass, field
from typing import Any

import torch

from looseleaf_backend._log import dlog
from looseleaf_backend.checkpoint import SharedPicklerState, _UNPICKLABLE_TYPES
from looseleaf_backend.manifest import (
    ObjRef,
    PersistenceManifest,
    RootRef,
    SemanticUnitEntry,
)
from looseleaf_backend.unit_analysis import (
    ClassificationResult,
    classify_accessed_vars,
)
from looseleaf_backend.segments import REGISTRY, SegmentRegistry, drop_tensors
from looseleaf_backend.unit_pickler import (
    pickle_semantic_unit,
    _INTERN_PRONE_ROOT_TYPES,
)


# ---------------------------------------------------------------------------
# Provisional unit (internal, before persist)
# ---------------------------------------------------------------------------

@dataclass
class _ProvisionalUnit:
    """Temporary unit during save, before manifest persistence."""
    unit_id: int
    root_names: list[str]
    backend: str = "checkpoint"   # "checkpoint" or "ray"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_known_roots(
    globals_dict: dict[str, Any],
    manifest: PersistenceManifest,
    provisional_units: dict[int, _ProvisionalUnit],
) -> dict[int, tuple[int, str]]:
    """Build known_roots: id(obj) → (unit_id, root_name).

    Existing roots from manifest first, then new defs.
    Cross-cell alias: if id(new_def) already in known_roots, DO NOT overwrite.

    Redefine guard: names being redefined this round (i.e., present in
    ``provisional_units``) are SKIPPED in the manifest loop. Their
    manifest entry still points at the OLD uid, but ``globals_dict[name]``
    is the NEW object — mapping ``id(new_obj) → (old_uid, name)`` would
    cause the pickler to emit a self-referencing ``RootRef(old_uid, name)``
    when it pickles the new unit. The OLD uid is deleted by
    ``save_semantic_units`` after this, so on restore the stale RootRef
    can't resolve and unpickling fails with
    ``RootRef(old_uid, name) not found in restored_roots``.

    Intern-prone filter: roots whose value is an intern-prone immutable
    (``int`` / ``bool`` / ``None`` / ``str`` / ``float``) are skipped so
    their ``id()`` doesn't collide with literal-equal values appearing
    inside unrelated unit blobs (e.g. ``size=(3,)`` inside a tensor's
    pickle metadata sharing ``id(3)`` with a root ``yy = 3``). Such
    collisions would bake stale ``RootRef`` into the other unit's blob;
    when the colliding root is later redefined and its old uid removed,
    restore fails. See ``_INTERN_PRONE_ROOT_TYPES`` in ``unit_pickler``.
    """
    redefined_names = {
        name for pu in provisional_units.values() for name in pu.root_names
    }

    known: dict[int, tuple[int, str]] = {}

    # Existing roots from manifest (restored units), excluding redefines.
    for name, uid in manifest.root_to_unit.items():
        if name in redefined_names:
            continue
        obj = globals_dict.get(name)
        if obj is None or isinstance(obj, _INTERN_PRONE_ROOT_TYPES):
            continue
        known[id(obj)] = (uid, name)

    # New defs as provisional roots — no overwrite (cross-cell alias handling)
    for uid, pu in provisional_units.items():
        for name in pu.root_names:
            obj = globals_dict.get(name)
            if obj is None or isinstance(obj, _INTERN_PRONE_ROOT_TYPES):
                continue
            if id(obj) not in known:
                known[id(obj)] = (uid, name)

    return known


def _detect_aliases(
    new_defs: list[str],
    globals_dict: dict[str, Any],
    manifest: PersistenceManifest,
) -> dict[int, _ProvisionalUnit]:
    """Same-cell alias detection: merge defs with same id(obj) into one unit.

    Returns provisional units for this cell's defs.
    """
    seen_ids: dict[int, int] = {}  # id(obj) → unit_id
    units: dict[int, _ProvisionalUnit] = {}

    for var_name in new_defs:
        if var_name not in globals_dict:
            continue
        obj = globals_dict[var_name]
        oid = id(obj)
        if oid in seen_ids:
            # Alias: merge into existing unit
            uid = seen_ids[oid]
            units[uid].root_names.append(var_name)
        else:
            uid = manifest.allocate_unit_id()
            seen_ids[oid] = uid
            units[uid] = _ProvisionalUnit(unit_id=uid, root_names=[var_name])

    return units




def _import_target(ref: Any, xids: dict[int, tuple[int, int, int]]) -> int | None:
    """Unit an import edge points at (RootRef → unit; ObjRef → row owner)."""
    if isinstance(ref, RootRef):
        return ref.unit_id
    row = xids.get(ref.xid)
    return row[0] if row is not None else None


def _check_cycles(
    saved_units: dict[int, SemanticUnitEntry],
    xids: dict[int, tuple[int, int, int]] | None = None,
) -> None:
    """DFS cycle detection on import edges. Raises on cycle.

    Diag (when raising): dump both endpoints' identity + adjacency
    so the next failure shows ``which two roots are circular``
    instead of just ``uid X → uid Y``. The cycle reproduces
    intermittently (pickle-traversal-order dependent on
    PYTHONHASHSEED + memo state); without the per-endpoint
    provenance it's impossible to pin which trainer / model /
    tokenizer relationship introduced the back-edge. Walks the
    parent path so the full cycle (not just the closing edge) is
    visible.
    """
    xids = xids or {}
    # Build adjacency. Self-edges are skipped: pre-commit, a re-pickled
    # unit's ObjRef can point at a row whose owner is still (stale-)self
    # — commit's re-slot pass moves it to the object's actual holder.
    # A self-reference is never an ordering constraint for restore
    # either (``incoming_refs`` ignores self-edges the same way).
    adj: dict[int, set[int]] = {uid: set() for uid in saved_units}
    for uid, entry in saved_units.items():
        for imp in entry.imports:
            dep_uid = _import_target(imp, xids)
            if dep_uid is not None and dep_uid in adj and dep_uid != uid:
                adj[uid].add(dep_uid)

    # DFS with gray/black coloring + parent tracking for full-cycle dump.
    WHITE, GRAY, BLACK = 0, 1, 2
    color: dict[int, int] = {uid: WHITE for uid in adj}
    parent: dict[int, int] = {}

    def _fmt(u: int) -> str:
        e = saved_units.get(u)
        if e is None:
            return f"uid={u} (not in saved_units)"
        imp_uids = [_import_target(i, xids) for i in e.imports]
        return (
            f"uid={u} roots={e.root_names} backend={e.backend} "
            f"imports→{imp_uids}"
        )

    def _walk_cycle(start: int, end: int) -> str:
        """Reconstruct the path end → ... → start (DFS parents) to
        show the full cycle, not just the closing edge."""
        path = [start]
        cur = end
        # Bound the walk by len(saved_units) so a broken parent chain
        # can't loop forever.
        for _ in range(len(saved_units) + 1):
            path.append(cur)
            if cur == start:
                break
            nxt = parent.get(cur)
            if nxt is None:
                break
            cur = nxt
        return " → ".join(str(u) for u in reversed(path))

    def dfs(u: int) -> None:
        color[u] = GRAY
        for v in adj[u]:
            if color[v] == GRAY:
                # Build human-readable diagnostic before raising.
                cycle_path = _walk_cycle(v, u)
                lines = [
                    f"Cycle detected in semantic unit imports: {u} → {v}",
                    f"  cycle path: {cycle_path}",
                    f"  back-edge tail: {_fmt(u)}",
                    f"  back-edge head: {_fmt(v)}",
                ]
                # Also dump the two endpoints' full saved_units rows
                # so we can see what other refs they emitted (helps
                # tell "real bidirectional" from "shared transitive
                # dep that creates a loop through a third unit").
                raise RuntimeError("\n".join(lines))
            if color[v] == WHITE:
                parent[v] = u
                dfs(v)
        color[u] = BLACK

    for uid in adj:
        if color[uid] == WHITE:
            dfs(uid)


# ---------------------------------------------------------------------------
# Save pipeline result
# ---------------------------------------------------------------------------

@dataclass
class SaveSemanticUnitsResult:
    """Result of the full semantic unit save pipeline."""
    saved_units: dict[int, SemanticUnitEntry]
    shared_state: SharedPicklerState
    sid_fallback: bool = False
    _ray_refs: list = field(default_factory=list)
    # xid bookkeeping counters for this save (issued / claimed / dropped /
    # tombstoned) — diagnostics only.
    xid_stats: dict[str, int] = field(default_factory=dict)
    # Names this cell defined or mutated whose state did NOT commit:
    # name → reason. Superset of what went into ``manifest.absent`` (an
    # in-place-mutated ref that failed re-pickle keeps its previous blob,
    # so it is reported here but stays *present* in the manifest). The
    # worker surfaces this on the run stream + ``done.not_persisted``.
    not_persisted: dict[str, str] = field(default_factory=dict)
    # Units garbage-collected this save (no root_names, no incoming ref).
    # Their skeleton bytes were released (ray unpin / .pkl delete); the
    # worker uses this to prune per-unit state. docs/design/08 §Wave-3.
    dead_units: list = field(default_factory=list)
    # Previous-generation blobs of re-pickled refs units (backend,
    # blob_ref, uid, gen). Released by ``release_stale_blobs`` AFTER the
    # manifest is durably persisted (16·A1) — never before.
    stale_blobs: list = field(default_factory=list)


# ---------------------------------------------------------------------------
# Main save pipeline
# ---------------------------------------------------------------------------

@dataclass
class _SaveTxn:
    """Per-save staging of segments and xid rows (docs/design/08 §3.4 ④).

    Rows are *issued* immediately (the xid must be in the consumer's
    stream), everything else — the owner's slot updates, ownership claims,
    refcount deltas, segment replacement — is staged and applied once in
    ``commit`` after 06 §5 contagion and redefinition have settled, so a
    skipped or reverted unit never leaves a row pointing at a discarded
    generation.
    """
    manifest: PersistenceManifest
    registry: SegmentRegistry
    session: str
    # This save's generation (16·A1): blob files / ray pins are written
    # under ``g{gen}``; ``manifest.save_seq`` advances to it only on a
    # successful commit.
    gen: int = 0
    # uids whose OLD segment must stay invisible until they are re-dumped
    # this save (refs-only siblings, old uids of redefined names): the
    # forward-only ownership order that replaces the old sibling pins.
    pending: set[int] = field(default_factory=set)
    processed: set[int] = field(default_factory=set)
    # uid → fresh segment (``pickler.memo.copy()``), applied at commit
    fresh: dict[int, dict] = field(default_factory=dict)
    prev_imports: dict[int, list] = field(default_factory=dict)
    # xids present before this save began; anything in ``manifest.xids`` and
    # not here was issued this save (its row is already correctly slotted).
    pre_xids: set[int] = field(default_factory=set)
    # What pickling + storing a rootless escrow unit needs (08 §3.6 row 3);
    # set by save_semantic_units before commit. None → tombstone only.
    escrow: dict[str, Any] | None = None
    # SID ownership (docs/design/08 §Wave-2, 2.2): manifest owners at
    # begin, plus first-claimants this save. A storage is owned by exactly
    # one unit; every other unit that encounters it merely references it.
    sid_owner: dict[int, int] = field(default_factory=dict)
    sid_claimed: dict[int, int] = field(default_factory=dict)
    # The set of existing units to re-pickle this save (docs/design/08
    # §Wave-3, Part A): the transitive closure of ``refs_only`` over import
    # edges (RootRef + ObjRef), minus units whose only role this save is
    # being redefined. GPU units included — their skeleton rebuilds, tensor
    # bytes stay on the dirty-chunk path.
    repickle_uids: list[int] = field(default_factory=list)
    stats: dict[str, int] = field(default_factory=lambda: {
        "issued": 0, "claimed": 0, "dropped": 0, "escrowed": 0,
        "tombstoned": 0, "gc_units": 0,
    })

    @classmethod
    def begin(
        cls, manifest: PersistenceManifest, registry: SegmentRegistry,
        session: str, classification: ClassificationResult,
    ) -> "_SaveTxn":
        registry.prune(session, set(manifest.units))
        # Seed the C xid allocator from the manifest so ids stay unique and
        # monotonic across workers (written back after commit).
        registry.begin_save(session, manifest.next_xid)
        # Re-pickle closure: everything reachable from the cell's refs over
        # import edges could have been mutated through an alias, so its owner
        # must be re-serialised (closes FU-A). SID edges are NOT followed —
        # tensor byte mutations ride the dirty-chunk path. Ordered BFS
        # seeded in ``refs`` order so ownership of a shared object migrates
        # predictably to the first-dumped referrer (deterministic, no churn).
        redefined_uids = {
            uid for uid in (
                manifest.root_to_unit.get(n) for n in classification.redefined
            ) if uid is not None
        }
        seen: set[int] = set()
        repickle_uids: list[int] = []
        worklist = [
            manifest.root_to_unit[n] for n in classification.refs_only
            if n in manifest.root_to_unit
        ]
        while worklist:
            uid = worklist.pop(0)
            if uid in seen or uid not in manifest.units:
                continue
            seen.add(uid)
            entry = manifest.units[uid]
            # Rootless units (escrow, §3.6) can't be rebuilt from globals —
            # their object is only reachable through a consumer. Keep them in
            # ``pending`` (so a re-pickled consumer excludes their old segment
            # and inlines the object, migrating ownership and self-healing the
            # escrow), but never re-pickle them here.
            if uid not in redefined_uids and entry.root_names:
                repickle_uids.append(uid)
            for imp in entry.imports:
                t = manifest.import_target(imp)
                if t is not None and t not in seen:
                    worklist.append(t)
        # Every unit re-dumped or replaced this save (incl. rootless closure
        # members) is pending, so a dump excludes their about-to-be-replaced
        # OLD segments (forward-only DAG).
        pending: set[int] = seen | redefined_uids
        return cls(
            manifest, registry, session,
            gen=manifest.save_seq + 1,
            pending=pending, repickle_uids=repickle_uids,
            pre_xids=set(manifest.xids),
            sid_owner=manifest.sid_owner_index(),
        )

    @property
    def proj(self) -> Any:
        """The session's C ``Projection`` handed to the pickler."""
        return self.registry.proj_of(self.session)

    def split_sids(
        self, uid: int, encountered: Any
    ) -> tuple[list[int] | None, list[int] | None]:
        """Split the SIDs a unit encountered into (owned, referenced)
        (docs/design/08 §Wave-2, 2.2). A SID already owned — by a manifest
        unit or by an earlier unit dumped this save — is *referenced*;
        anything else this unit claims and *owns* (first claimant wins).
        Returns ``(None, None)``-friendly sorted lists (None when empty)."""
        owned: list[int] = []
        referenced: list[int] = []
        for sid in sorted(encountered or ()):
            owner = self.sid_claimed.get(sid, self.sid_owner.get(sid))
            if owner is not None and owner != uid:
                referenced.append(sid)
            else:
                self.sid_claimed[sid] = uid
                owned.append(sid)
        return (owned or None, referenced or None)

    def excludes(self, uid: int) -> set[int]:
        return {uid} | (self.pending - self.processed)

    def after_dump(self, uid: int, pickler: Any) -> None:
        """Stage the unit's fresh segment and make it discoverable to the
        units dumped after it in this save. xids are already allocated in C
        by ``persistent_id``; here we only capture the memo."""
        memo = dict(pickler.memo.copy())
        # ``drop_tensors`` only removes torch.Tensor objects, and a tensor
        # cannot be in the memo without its storage having been intercepted
        # (→ a SID in ``_encountered_sids``). A unit that touched no tensor
        # storage therefore has none to drop, so skip the O(memo) isinstance
        # filter — it otherwise dominates the save of a large non-tensor unit
        # (e.g. an HF tokenizer: ~300ms of pure waste over a 565k-entry memo
        # that holds zero tensors).
        seg = drop_tensors(memo) if pickler._encountered_sids else memo
        self.fresh[uid] = seg
        self.registry.stage(self.session, uid, seg)
        self.processed.add(uid)

    def unstage(self, uid: int) -> None:
        """Discard a staged generation (unit skipped or reverted)."""
        seg = self.fresh.pop(uid, None)
        if seg is None:
            return
        self.registry.unstage(self.session, uid, seg)

    def abort(self) -> None:
        """Roll the whole transaction back without committing (16·A2).

        Unstages every staged generation (restoring the previous live
        segments in the projection) and drops the xid rows issued this
        save (releasing their C-side anchors), so an aborted save leaves
        the registry/manifest exactly as ``begin`` found them. The
        caller is responsible for reverting any in-place field writes it
        made on manifest entries (it holds the snapshots)."""
        for uid in list(self.fresh):
            self.unstage(uid)
        for xid in set(self.manifest.xids) - self.pre_xids:
            self._drop(xid)

    def _bump(self, xid: int, delta: int) -> None:
        row = self.manifest.xids.get(xid)
        if row is None:
            return
        self.manifest.xids[xid] = (row[0], row[1], row[2] + delta)

    def _drop(self, xid: int) -> None:
        self.manifest.xids.pop(xid, None)
        self.registry.release(self.session, xid)
        self.stats["dropped"] += 1

    def commit(
        self,
        saved_units: dict[int, SemanticUnitEntry],
        deleted_entries: list[SemanticUnitEntry],
        skipped_uids: set[int],
        reverted_uids: set[int],
    ) -> None:
        m = self.manifest
        for uid in list(reverted_uids) + [u for u in skipped_uids if u in self.fresh]:
            self.unstage(uid)
        committed = list(self.fresh)          # dump order
        committed_set = set(committed)
        deleted_uids = {e.unit_id for e in deleted_entries}

        def _xids_of(imports: list) -> set[int]:
            return {r.xid for r in imports if isinstance(r, ObjRef)}

        # xids issued during this save: their row was written by C with the
        # owner's fresh (owner, idx) already correct, so re-slotting skips
        # them. Everything else is a row from a prior save.
        issued = set(m.xids) - self.pre_xids
        self.stats["issued"] = len(issued)

        # 1. slot updates / ownership claims (08 §3.6 rows 1-2). Only rows
        # whose owner re-dumped this save can have moved; find which
        # committed unit's fresh segment now holds the anchored object (dump
        # order, last wins), re-slot or transfer ownership. New rows are
        # already correct.
        claimed: set[int] = set()
        for xid, (owner, _idx, rc) in list(m.xids.items()):
            if xid in issued:
                claimed.add(xid)
                continue
            obj = self.registry.anchored(self.session, xid)
            if obj is None:
                continue
            new_loc: tuple[int, int] | None = None
            for uid in committed:              # dump order → last wins
                ent = self.fresh[uid].get(id(obj))
                if ent is not None and ent[1] is obj:
                    new_loc = (uid, ent[0])
            if new_loc is not None:
                if new_loc[0] != owner:
                    self.stats["claimed"] += 1
                m.xids[xid] = (new_loc[0], new_loc[1], rc)
                claimed.add(xid)

        # 2. refcount deltas from import-list diffs
        for uid in committed:
            entry = saved_units.get(uid) or m.units.get(uid)
            if entry is None:
                continue
            new = _xids_of(entry.imports)
            old = _xids_of(self.prev_imports.get(uid, []))
            for x in new - old:
                self._bump(x, +1)
            for x in old - new:
                self._bump(x, -1)
        for entry in deleted_entries:
            for x in _xids_of(entry.imports):
                self._bump(x, -1)

        # 3. segments — before the lost-row pass, which needs the
        # post-save projection (stale entries of replaced generations gone).
        for uid in committed:
            self.registry.commit_segment(
                self.session, uid, self.fresh[uid], protect=committed_set,
            )
        for uid in deleted_uids:
            self.registry.drop_unit(self.session, uid)

        # 4. lost rows: owner re-dumped/deleted/skipped without the object
        # (08 §3.6 rows 3-4): re-claim it from whichever live segment still
        # holds it, else escrow it, else tombstone.
        for xid, (owner, _idx, rc) in list(m.xids.items()):
            if xid in claimed:
                continue
            lost = (
                owner in deleted_uids
                or owner in committed_set
                or owner in skipped_uids
                or (owner in reverted_uids and xid in issued)
            )
            if not lost:
                continue
            if rc <= 0:
                self._drop(xid)
                continue
            obj = self.registry.anchored(self.session, xid)
            loc = self.registry.locate(self.session, id(obj)) if obj is not None else None
            if loc is not None:
                seg = self.registry.segment(self.session, loc[0])
                ent = seg.get(id(obj)) if seg else None
                if ent is not None and ent[1] is obj:
                    m.xids[xid] = (loc[0], loc[1], rc)
                    self.stats["claimed"] += 1
                    continue
            if (
                obj is not None
                and self.escrow is not None
                and self._escrow_row(xid, obj, rc, owner, saved_units, skipped_uids)
            ):
                continue
            self.stats["tombstoned"] += 1
            dlog(
                level=0, depth=2, tag="XID-TOMBSTONE",
                msg=(
                    f"xid={xid} owner={owner} refcount={rc}: the object left "
                    f"its owner and could not be escrowed; consumers will "
                    f"fail to resolve it until they are re-saved"
                ),
            )
            self._drop(xid)

        # 5. GC to fixpoint: drop rows nobody references; then drop any unit
        # with no root_names AND no incoming reference. Liveness counts ALL
        # edge kinds (docs/design/08 §3.3): RootRef, ObjRef(owned xid), and
        # referenced_sids(owned SID) — the old test kept a unit only if it
        # owned a live xid row, wrongly GC-ing a rootless RootRef target
        # (cross-cell alias ``c=a``) or a SID owner referenced by a consumer.
        changed = True
        while changed:
            changed = False
            for xid, row in list(m.xids.items()):
                if row[2] <= 0:
                    self._drop(xid)
                    changed = True
            counts = m.incoming_refs(extra_units=saved_units)
            for table in (saved_units, m.units):
                for uid, entry in list(table.items()):
                    if entry.root_names or counts.get(uid, 0) > 0:
                        continue
                    table.pop(uid, None)
                    saved_units.pop(uid, None)
                    m.units.pop(uid, None)
                    self.registry.drop_unit(self.session, uid)
                    for x in _xids_of(entry.imports):
                        self._bump(x, -1)
                    deleted_entries.append(entry)
                    self.stats["gc_units"] += 1
                    changed = True

    def _escrow_row(
        self,
        xid: int,
        obj: Any,
        rc: int,
        owner: int,
        saved_units: dict[int, SemanticUnitEntry],
        skipped_uids: set[int],
    ) -> bool:
        """08 §3.6 row 3: the anchored object left its owner while
        consumers still reference it (Python semantics — they keep the OLD
        object). Serialise it as a rootless unit ``{"#escrow": obj}`` and
        re-point the row at it. Returns False (caller tombstones) if the
        pickle fails or would import a unit skipped this save."""
        ctx = self.escrow
        assert ctx is not None
        m = self.manifest
        proj = self.proj
        # Never RootRef the object itself (a root that is also an xid'd
        # interior gets a private copy — reconciled by wave 3 "prefer the
        # xid") and hide its projection entry so the escrow dump inlines it
        # (bytes go into the escrow blob) instead of emitting a self-ObjRef.
        roots = {k: v for k, v in ctx["known_roots"].items() if k != id(obj)}
        stale = proj.pmap_pop(id(obj))
        euid = m.allocate_unit_id()
        try:
            blob, pk = pickle_semantic_unit(
                {"#escrow": obj}, ctx["shm_dir"],
                known_roots=roots,
                projection=proj,
                uid=euid,
                exclude_uids={euid},
                rows=m.xids,
                shared_state=ctx["shared_state"],
            )
        except Exception as exc:  # noqa: BLE001 — any pickle failure → tombstone
            if stale is not None:
                proj.pmap_set(id(obj), stale[0], stale[1])
            dlog(
                level=0, depth=2, tag="XID-ESCROW-FAIL",
                msg=f"xid={xid} owner={owner}: {type(exc).__name__}: {exc}",
            )
            return False
        for ref in pk._emitted_refs:
            target = ref.unit_id if isinstance(ref, RootRef) else m.import_target(ref)
            if target in skipped_uids:
                if stale is not None:
                    proj.pmap_set(id(obj), stale[0], stale[1])
                dlog(
                    level=0, depth=2, tag="XID-ESCROW-FAIL",
                    msg=(
                        f"xid={xid} owner={owner}: escrow would import unit "
                        f"{target}, which was not persisted this save (06 §5)"
                    ),
                )
                return False
        seg = self.registry.replace_from_pickler(
            self.session, euid, pk, protect=set(saved_units),
        )
        ent = seg.get(id(obj))
        if ent is None or ent[1] is not obj:
            self.registry.drop_unit(self.session, euid)
            if stale is not None:
                proj.pmap_set(id(obj), stale[0], stale[1])
            dlog(
                level=0, depth=2, tag="XID-ESCROW-FAIL",
                msg=f"xid={xid} owner={owner}: object not memoized by its own escrow dump",
            )
            return False
        backend = unit_backend(pk)
        blob_ref = _store_blob(
            euid, blob, backend, ctx["shm_dir"], ctx["object_store"],
            ctx["session_key"], ctx["_ray_refs"], self.gen,
        )
        oob = pk.get_oob_range()
        _e_owned, _e_ref = self.split_sids(euid, pk._encountered_sids)
        entry = SemanticUnitEntry(
            unit_id=euid,
            root_names=[],
            backend=backend,
            owned_sids=_e_owned,
            referenced_sids=_e_ref,
            blob_ref=blob_ref,
            gen=self.gen,
            imports=list(pk._emitted_refs),
            oob_range=oob,
            oob_host=ctx["host_id"] if oob else None,
        )
        saved_units[euid] = entry
        m.xids[xid] = (euid, ent[0], rc)
        for r in entry.imports:
            if isinstance(r, ObjRef):
                self._bump(r.xid, +1)
        self.stats["escrowed"] += 1
        dlog(
            level=0, depth=2, tag="XID-ESCROW",
            msg=(
                f"xid={xid} refcount={rc}: object left unit {owner}; kept as "
                f"rootless unit {euid} ({len(blob)}B, {backend}, "
                f"imports={len(entry.imports)})"
            ),
        )
        return True


def unit_backend(pickler: Any) -> str:
    """``"checkpoint"`` iff the unit owns bytes in the host pool (torch
    storage SIDs or PEP-574 OOB buffers); ``"ray"`` for a self-contained
    blob. Single home of the rule — docs/design/06 §3.2."""
    if pickler._encountered_sids or pickler.get_oob_range():
        return "checkpoint"
    return "ray"


def save_semantic_units(
    globals_dict: dict[str, Any],
    defs: list[str],
    refs: list[str],
    manifest: PersistenceManifest,
    shm_dir: str,
    shared_state: SharedPicklerState | None = None,
    object_store: Any = None,
    session_key: str = "",
    # Worker-local anchored-segment registry (docs/design/08 §3.1); the
    # module default is the per-process registry, keyed by session_key.
    registry: SegmentRegistry | None = None,
    # Host running this save; recorded into every saved unit's ``oob_host``
    # (Fix 2) so dispatcher knows which host to pull OOB bytes from on a
    # remote-host restore. Defaults to LOOSELEAF_HOST_ID env.
    host_id: str | None = None,
    # Units whose restore failed/was partial this cell — their refs_only
    # re-pickle is skipped so the previous (consistent) blob survives.
    restore_failed_uids: set[int] | None = None,
) -> SaveSemanticUnitsResult | None:
    """Semantic unit save pipeline (docs/design/08 §3.4).

    Returns None if nothing to save.
    """
    _t0 = _time.perf_counter()

    if shared_state is None:
        # Hydrate from manifest so next_sid + next_oob_idx continue from
        # the last save (prevents SID reuse on cold-fork, prevents
        # buf_idx collision across saves — see Fix 3).
        _prev_k2s = dict(manifest.key_to_sid)
        shared_state = SharedPicklerState(
            prev_key_to_sid=_prev_k2s,
            next_sid=max(_prev_k2s.values(), default=-1) + 1,
            next_oob_idx=manifest.next_oob_idx,
        )
    if host_id is None:
        import os as _os
        host_id = _os.environ.get("LOOSELEAF_HOST_ID", "").strip()
        if not host_id:
            # A silent "local" here poisons every saved unit's oob_host,
            # sending remote-restore OOB pulls to a phantom host
            # (09-config-contract 1.4). Workers always have the env
            # (zygote hard-fails without it); tests set it in conftest.
            raise RuntimeError(
                "LOOSELEAF_HOST_ID is required for save (oob_host "
                "attribution); see docs/design/09-config-contract.md"
            )
    if registry is None:
        registry = REGISTRY

    # Step 1: Classify
    classification = classify_accessed_vars(defs, refs, manifest)
    all_defs = classification.new_defs + classification.redefined

    # Step 2: Alias detection + provisional units for new/redefined defs
    provisional_units = _detect_aliases(all_defs, globals_dict, manifest)

    # Step 3: Build known_roots
    known_roots = _build_known_roots(globals_dict, manifest, provisional_units)

    # Step 3.5: open the per-save transaction (segments + xid rows are
    # staged here and committed once after contagion / redefinition).
    txn = _SaveTxn.begin(manifest, registry, session_key, classification)

    _t_prep = _time.perf_counter()

    # Step 4: register the re-pickle closure's live GPU storages (owned AND
    # referenced) for dirty tracking under their ORIGINAL SIDs.
    _register_gpu_refs(txn.repickle_uids, manifest, shared_state)

    # Step 5: Handle CPU refs (re-pickle).
    #
    # Sibling ordering is structural now: a refs-only unit that has not
    # yet been re-dumped this save is in ``txn.pending``, and every dump
    # excludes the pending units' OLD segments (``txn.excludes``), so the
    # first sibling inlines its share and later siblings dedup against the
    # first via forward-only ObjRef(xid) → DAG, no cycle, no pins.
    # Not-persisted bookkeeping (docs/design/06 §5). ``_absent_reasons``
    # feeds ``manifest.absent`` (name has NO value in the store);
    # ``_not_persisted`` is the full user-facing report (also covers
    # kept-previous-value re-pickle failures). ``_skipped_uids`` drives
    # the reference-contagion pass after step 6.
    _not_persisted: dict[str, str] = {}
    _absent_reasons: dict[str, str] = {}
    _skipped_uids: set[int] = set()
    _skipped_uid_names: dict[int, list[str]] = {}
    _repickled_refs: list[tuple[SemanticUnitEntry, tuple | None]] = []
    _reverted_uids: set[int] = set()

    _ray_refs: list = []
    for _repickle_uid in txn.repickle_uids:
        ref_unit = manifest.units.get(_repickle_uid)
        # Re-pickle every unit in the import closure of the cell's refs
        # (docs/design/08 §Wave-3, Part A). Includes GPU units now (the old
        # ``ref_unit.owned_sids`` gate is gone): their skeleton rebuilds so
        # structure/state mutations (``model.eval()``, ``model.config``) are
        # captured; tensor bytes stay on the SID dirty-chunk path
        # (``_repickle_ref`` preserves ``arena_layout``, and the unit is not
        # added to ``saved_units`` so the new-unit full-DMA path can't see it).
        if ref_unit is None:
            continue
        # Snapshot the fields _repickle_ref overwrites on success, so
        # the contagion pass below can revert this unit to its last-good
        # blob if its NEW blob turns out to reference a unit that could
        # not be saved (RootRef into a skipped provisional uid).
        _ref_snapshot = (
            ref_unit.backend, ref_unit.blob_ref, list(ref_unit.imports),
            ref_unit.oob_range, ref_unit.oob_host,
            ref_unit.owned_sids, ref_unit.referenced_sids,
            ref_unit.gen,
        )
        txn.prev_imports[ref_unit.unit_id] = list(ref_unit.imports)
        _ref_t0 = _time.perf_counter()
        try:
            _repickle_ref(
                ref_unit, globals_dict, manifest, known_roots, txn,
                object_store, session_key, _ray_refs,
                shared_state=shared_state,
                shm_dir=shm_dir,
                host_id=host_id,
                restore_failed_uids=restore_failed_uids,
            )
        except Exception as _repickle_err:
            # FU-E symmetry for the refs path: a failing re-pickle keeps
            # the unit's previous blob (field writes happen only after a
            # successful pickle) instead of aborting the whole save.
            dlog(
                level=0, depth=2, tag="REPICKLE-UNIT-SKIPPED",
                msg=(
                    f"uid={ref_unit.unit_id} roots={ref_unit.root_names} "
                    f"err={type(_repickle_err).__name__}: {_repickle_err}"
                ),
            )
            # Report, but do NOT mark absent: the previous blob is kept,
            # so the name still resolves — to the pre-mutation value.
            for _rn in ref_unit.root_names:
                _not_persisted[_rn] = (
                    f"modified in this cell but could not be re-saved "
                    f"({type(_repickle_err).__name__}: {_repickle_err}); "
                    f"other workers see its previous value"
                )
            continue
        _repickled_refs.append((ref_unit, _ref_snapshot))
        _ref_ms = (_time.perf_counter() - _ref_t0) * 1000
        if _ref_ms > 1:
            _blob_size = len(ref_unit.blob_ref) if ref_unit.blob_ref else 0
            # L1 — per-unit re-pickle summary (refs_only path).
            # Symmetric with the new-unit [UNIT] line below: same
            # depth (2, child of [SAVE]) and same headline schema
            # so a reader can see save-side per-unit timing in one
            # uniform stream regardless of new-vs-refs path.
            dlog(
                level=1, depth=2, tag="UNIT",
                msg=(
                    f"refs uid={ref_unit.unit_id} "
                    f"roots={ref_unit.root_names} "
                    f"pickle={_ref_ms:.1f}ms blob={_blob_size}B"
                ),
            )

    _t_refs = _time.perf_counter()

    # Step 6: Pickle new/redefined defs
    # Disable GC during serialization to prevent gc.collect() from traversing
    # inherited (COW) objects and triggering page faults in forked workers.
    import gc as _gc
    _gc_was_enabled = _gc.isenabled()
    _gc.disable()
    try:

        saved_units: dict[int, SemanticUnitEntry] = {}

        for uid, pu in provisional_units.items():
            _u_t0 = _time.perf_counter()

            # Self-exclusion by unit_id
            pickler_roots = {k: v for k, v in known_roots.items()
                             if v[0] != uid}

            payload = {name: globals_dict[name] for name in pu.root_names
                       if name in globals_dict}

            # Root-level process-bound check: a root whose VALUE is itself an
            # always-unpicklable type (generator, iterator, cuda.Stream, ...)
            # must not be "saved" as the pickler's in-graph None placeholder —
            # the root IS the value the user named, so substituting it is not
            # a save. Such a unit is absent, like any other unpicklable def.
            _pb_roots = [
                (name, type(payload[name]).__qualname__)
                for name in pu.root_names
                if name in payload and isinstance(payload[name], _UNPICKLABLE_TYPES)
            ]
            if _pb_roots:
                _pb_reason = ", ".join(f"{t} is process-bound" for _, t in _pb_roots)
                for name in pu.root_names:
                    _absent_reasons[name] = f"cannot be serialized: {_pb_reason}"
                _skipped_uids.add(uid)
                _skipped_uid_names[uid] = list(pu.root_names)
                dlog(
                    level=0, depth=2, tag="SAVE-UNIT-SKIPPED",
                    msg=f"uid={uid} roots={pu.root_names} err=process-bound root: {_pb_reason}",
                )
                continue
            _u_t_pre = _time.perf_counter()

            # Pickle (unified pickler: SID interception for any GPU tensors)
            #
            # FU-E isolation: one unpicklable def must not abort the whole
            # cell's save (previously the uncaught error propagated out of
            # save_semantic_units, so step 8/9 never ran and every OTHER
            # def of the cell was lost too). Skip the failing unit — its
            # own def is absent (same user-visible outcome as before, a
            # NameError on cross-worker access), the siblings survive.
            try:
                blob, pickler = pickle_semantic_unit(
                    payload, shm_dir,
                    known_roots=pickler_roots,
                    projection=txn.proj,
                    uid=uid,
                    exclude_uids=txn.excludes(uid),
                    rows=manifest.xids,
                    shared_state=shared_state,
                )
            except Exception as _pickle_err:
                dlog(
                    level=0, depth=2, tag="SAVE-UNIT-SKIPPED",
                    msg=(
                        f"uid={uid} roots={pu.root_names} "
                        f"err={type(_pickle_err).__name__}: {_pickle_err}"
                    ),
                )
                for name in pu.root_names:
                    _absent_reasons[name] = (
                        f"{type(_pickle_err).__name__}: {_pickle_err}"
                    )
                _skipped_uids.add(uid)
                _skipped_uid_names[uid] = list(pu.root_names)
                continue
            _u_t_after_pickle = _time.perf_counter()

            # Backend = ownership of pool bytes (docs/design/06 §3.2): a unit
            # that externalized anything into the host pool — torch storages
            # (SIDs) or PEP-574 OOB buffers — is a hand-off unit whose skeleton
            # lives next to its regions; a self-contained blob is a fan-out
            # unit and goes to Ray. Merely *referencing* another unit's pool
            # bytes (RootRef/ObjRef) does not flip the referrer.
            backend = unit_backend(pickler)
            _u_t_export = _time.perf_counter()

            # Store blob
            blob_ref = _store_blob(
                uid, blob, backend, shm_dir, object_store, session_key,
                _ray_refs, txn.gen,
            )
            _u_t_after_store = _time.perf_counter()

            # Stage this unit's fresh segment (the memo) + xid slot updates.
            txn.after_dump(uid, pickler)

            # Collect imports
            imports = list(pickler._emitted_refs)

            _oob_range = pickler.get_oob_range()
            _owned_sids, _referenced_sids = txn.split_sids(uid, pickler._encountered_sids)
            entry = SemanticUnitEntry(
                unit_id=uid,
                root_names=list(pu.root_names),
                backend=backend,
                owned_sids=_owned_sids,
                referenced_sids=_referenced_sids,
                blob_ref=blob_ref,
                gen=txn.gen,
                imports=imports,
                oob_range=_oob_range,
                oob_host=host_id if _oob_range else None,
            )
            saved_units[uid] = entry

            _u_total = (_u_t_after_store - _u_t0) * 1000
            # L1 — new-unit save summary (depth 2, child of [SAVE]).
            # Symmetric with restore side's [UNIT] tag. Replaces the
            # old [SERIALIZE-UNIT] tag which used a save-specific
            # name; ``new`` qualifier distinguishes from the
            # ``refs`` flavor emitted by _repickle_ref above.
            # No time threshold: LEVEL=1 is already an explicit opt-in
            # to per-unit detail, and a fast (<5ms) unit is still a
            # data point a per-var analysis needs (unit ≈ var modulo
            # same-cell aliases). Aggregating tools like
            # parse_dlog.py also expect every unit, not a tail-cut.
            dlog(
                level=1, depth=2, tag="UNIT",
                msg=(
                    f"new uid={uid} roots={pu.root_names} "
                    f"backend={backend} "
                    f"pickle={(_u_t_after_pickle - _u_t_pre)*1000:.1f}ms "
                    f"export={(_u_t_export - _u_t_after_pickle)*1000:.1f}ms "
                    f"store={(_u_t_after_store - _u_t_export)*1000:.1f}ms "
                    f"total={_u_total:.1f}ms "
                    f"blob={len(blob)}B sids={len(pickler._encountered_sids)} "
                    f"segment={len(txn.fresh[uid])}"
                ),
            )

        _t_serialize = _time.perf_counter()

    finally:
        # Always re-enable GC even if serialization/restore raises,
        # else a forked worker keeps GC off for its whole lifetime.
        if _gc_was_enabled:
            _gc.enable()

    # Step 6.5: Reference contagion. A unit whose blob carries a
    # RootRef/ObjRef into a skipped uid would restore with
    # "RootRef(...) not found" far from the failing cell — so it fails
    # here instead, with the cause. Same rule as ElasticNotebook's
    # linked-variables constraint: move together or not at all.
    # Fixpoint over this save's writes only (typically < 10 units).
    if _skipped_uids:
        _changed = True
        while _changed:
            _changed = False
            for _uid, _entry in list(saved_units.items()):
                _bad = {
                    t for t in (_import_target(r, manifest.xids) for r in _entry.imports)
                    if t is not None
                } & _skipped_uids
                if not _bad:
                    continue
                _cause = ", ".join(
                    n for b in sorted(_bad) for n in _skipped_uid_names.get(b, [])
                ) or "another unit"
                for _n in _entry.root_names:
                    _absent_reasons[_n] = (
                        f"references {_cause}, which could not be saved"
                    )
                _skipped_uids.add(_uid)
                _skipped_uid_names[_uid] = list(_entry.root_names)
                _release_blob(
                    _entry.backend, _entry.blob_ref, _uid, _entry.gen,
                    object_store, session_key,
                )
                del saved_units[_uid]
                _changed = True
                dlog(
                    level=0, depth=2, tag="SAVE-UNIT-SKIPPED",
                    msg=(
                        f"uid={_uid} roots={_entry.root_names} "
                        f"err=references skipped unit(s) {sorted(_bad)}"
                    ),
                )
            # Re-pickled refs-only units: revert to the last-good blob
            # (their old blob predates this cell, so it cannot reference a
            # uid skipped this round). The unit stays present-with-previous
            # -value; report only. A same-save NEW unit that emitted an
            # ObjRef against this unit's (discarded) fresh segment is
            # handled by the transaction: the staged segment is unstaged
            # and the row is escrowed or tombstoned at commit (08 §3.6) —
            # never a silent wrong value.
            for _i, (_ref_unit, _snap) in enumerate(_repickled_refs):
                if _snap is None:
                    continue  # already reverted
                _bad = {
                    t for t in (_import_target(r, manifest.xids) for r in _ref_unit.imports)
                    if t is not None
                } & _skipped_uids
                if not _bad:
                    continue
                _cause = ", ".join(
                    n for b in sorted(_bad) for n in _skipped_uid_names.get(b, [])
                ) or "another unit"
                # The discarded new-generation blob is released; the old
                # generation was never touched (16·A1), so the restored
                # blob_ref points at intact bytes.
                _discarded = (
                    _ref_unit.backend, _ref_unit.blob_ref,
                    _ref_unit.unit_id, _ref_unit.gen,
                )
                (_ref_unit.backend, _ref_unit.blob_ref, _ref_unit.imports,
                 _ref_unit.oob_range, _ref_unit.oob_host,
                 _ref_unit.owned_sids, _ref_unit.referenced_sids,
                 _ref_unit.gen) = _snap
                _release_blob(*_discarded, object_store, session_key)
                _repickled_refs[_i] = (_ref_unit, None)
                _reverted_uids.add(_ref_unit.unit_id)
                for _n in _ref_unit.root_names:
                    _not_persisted[_n] = (
                        f"modified in this cell but references {_cause}, "
                        f"which could not be saved; other workers see its "
                        f"previous value"
                    )
                dlog(
                    level=0, depth=2, tag="REPICKLE-UNIT-REVERTED",
                    msg=(
                        f"uid={_ref_unit.unit_id} roots={_ref_unit.root_names} "
                        f"references skipped unit(s) {sorted(_bad)}"
                    ),
                )

    # Step 7: Cycle detection on the COMBINED graph (already-in-manifest
    # units + this round's saved_units), BEFORE the transaction commits
    # (16·A2). A cycle detected here aborts the save with the store
    # untouched: staged segments are unstaged, this save's xid rows are
    # dropped, and the in-place field writes on re-pickled refs units
    # are reverted from their snapshots. (The old placement — after
    # ``txn.commit`` — raised with segments/xids already re-slotted and
    # dead units' bytes already released: a half-committed store.)
    # Combined view catches cross-cell cycles too: a re-pickled old unit
    # gaining a back-edge into a unit newly created this round.
    _combined_pre: dict[int, SemanticUnitEntry] = {
        **manifest.units, **saved_units,
    }
    try:
        _check_cycles(_combined_pre, manifest.xids)
    except Exception:
        for _uid, _entry in saved_units.items():
            _release_blob(
                _entry.backend, _entry.blob_ref, _uid, _entry.gen,
                object_store, session_key,
            )
        for _ref_unit, _snap in _repickled_refs:
            if _snap is None:
                continue
            _discarded = (
                _ref_unit.backend, _ref_unit.blob_ref,
                _ref_unit.unit_id, _ref_unit.gen,
            )
            (_ref_unit.backend, _ref_unit.blob_ref, _ref_unit.imports,
             _ref_unit.oob_range, _ref_unit.oob_host,
             _ref_unit.owned_sids, _ref_unit.referenced_sids,
             _ref_unit.gen) = _snap
            _release_blob(*_discarded, object_store, session_key)
        txn.abort()
        raise

    # Step 8: Redefinition — detach the redefined NAME only (docs/design/08
    # §3.3 / §Wave-3). Not the whole unit: an alias sibling (``a=model; b=a``
    # is one unit, redefining ``a`` must keep ``b``) and any unit still
    # referenced (RootRef / owned xid row / referenced SID) must survive.
    # The now-rootless-and-unreferenced units are reaped by the commit's
    # GC-to-fixpoint (which uses ``manifest.incoming_refs`` liveness) and
    # collected into ``deleted_entries``.
    _deleted_entries: list[SemanticUnitEntry] = []
    manifest.detach_roots(set(classification.redefined))

    # Step 8.5: commit the transaction — xid slot updates, ownership
    # claims, refcounts, segment replacement — now that contagion and
    # redefinition have settled which generations are real.
    txn.escrow = dict(
        known_roots=known_roots, shm_dir=shm_dir, object_store=object_store,
        session_key=session_key, _ray_refs=_ray_refs,
        shared_state=shared_state, host_id=host_id,
    )
    txn.commit(saved_units, _deleted_entries, _skipped_uids, _reverted_uids)
    # Persist the xid allocator (C-side) back to the manifest so ids stay
    # unique and monotonic across workers; includes any escrow allocations.
    manifest.next_xid = registry.next_xid(session_key)
    # 16·A1: this generation committed — advance the counter.
    manifest.save_seq = txn.gen
    # Free the bytes of units the commit garbage-collected (redefinition,
    # cascade). ``_deleted_entries`` accumulated every reaped unit.
    _release_dead_units(_deleted_entries, object_store, session_key)

    # Step 8.6: re-check cycles over the POST-commit graph, log-only.
    # Commit's ownership re-slotting (lost-row re-claim, escrow) can move
    # an ObjRef edge's target, so in rare cases a cycle appears only in
    # the final rows. Raising here would leave the store half-mutated
    # (the commit already happened), so this is diagnostics: the
    # restore-side topo sort remains the hard gate and fail-fasts with
    # per-unit provenance if such a cycle is ever hit.
    try:
        combined_units: dict[int, SemanticUnitEntry] = {
            **manifest.units, **saved_units,
        }
        _check_cycles(combined_units, manifest.xids)
    except RuntimeError as _cycle_exc:
        dlog(
            level=0, depth=1, tag="SAVE-INVARIANT",
            msg=f"post-commit cycle (ownership re-slot): {_cycle_exc}",
        )

    # Step 9: Persist new units to manifest
    for uid, entry in saved_units.items():
        manifest.upsert_unit(entry)

    # Step 9.5: Commit absence. Every def this cell produced that did not
    # make it into the manifest gets a durable reason, so a different
    # worker's FETCH can raise a precise error instead of the exec-time
    # NameError. (upsert_unit above already cleared absence for names
    # that saved successfully — including a redefinition healing an
    # earlier absent record.)
    for _n, _reason in _absent_reasons.items():
        if _n not in manifest.root_to_unit:
            manifest.absent[_n] = _reason
    _not_persisted.update(_absent_reasons)

    # Save invariant (this save's writes only): every def is either
    # present or absent, never both/neither; every committed unit's refs
    # resolve inside the manifest. Violations are logged, not raised —
    # the save itself already succeeded for the surviving units.
    for _n in all_defs:
        _present = _n in manifest.root_to_unit
        if _present == (_n in manifest.absent):
            dlog(
                level=0, depth=2, tag="SAVE-INVARIANT",
                msg=(
                    f"def {_n!r} is "
                    f"{'both present and absent' if _present else 'neither present nor absent'}"
                ),
            )
    for _uid, _entry in saved_units.items():
        _dangling = {
            t for t in (_import_target(r, manifest.xids) for r in _entry.imports)
            if t is not None
        } - set(manifest.units)
        if _dangling:
            dlog(
                level=0, depth=2, tag="SAVE-INVARIANT",
                msg=f"unit {_uid} roots={_entry.root_names} has refs to missing units {sorted(_dangling)}",
            )

    manifest.encoding_kind = "semantic_unit"

    _t_end = _time.perf_counter()

    # Logging
    _n_ckpt = sum(1 for u in saved_units.values() if u.backend == "checkpoint")
    _n_ray = len(saved_units) - _n_ckpt
    _n_refs = len(classification.refs_only)
    _n_imports = sum(len(u.imports) for u in saved_units.values())
    _n_sids = sum(len(u.owned_sids or []) for u in saved_units.values())
    _n_registered = len(shared_state.storages)

    # L0 — pipeline aggregate. Note: gpu_worker emits the outer
    # ``[SAVE] end`` already; this is the more detailed pipeline
    # breakdown right next to it. Kept at L0 because the
    # prep/refs/serialize phase split is the primary view for
    # "what dominated this save?" (gpu_worker's [SAVE] end shows
    # only total/units/dirty_bytes).
    dlog(
        level=0, depth=1, tag="SAVE-PIPELINE",
        msg=(
            f"prep={(_t_prep - _t0)*1000:.1f}ms "
            f"refs={(_t_refs - _t_prep)*1000:.1f}ms "
            f"serialize={(_t_serialize - _t_refs)*1000:.1f}ms "
            f"total={(_t_end - _t0)*1000:.1f}ms "
            f"units={_n_ckpt}ckpt+{_n_ray}ray "
            f"refs_only={_n_refs} "
            f"imports={_n_imports} "
            f"owned_sids={_n_sids} "
            f"registered_sids={_n_registered} "
            f"xids={txn.stats} segments={registry.n_entries(session_key)}"
        ),
    )

    # 16·A1: previous-generation blobs of successfully re-pickled refs
    # units. NOT released here — the durable manifest in Redis still
    # points at them until the caller persists the new one; the worker
    # calls ``release_stale_blobs`` after ``save_redis`` succeeds.
    _stale_blobs: list[tuple[str, str | None, int, int]] = []
    for _ref_unit, _snap in _repickled_refs:
        if _snap is None:
            continue
        _old_backend, _old_blob_ref, _old_gen = _snap[0], _snap[1], _snap[7]
        if _old_blob_ref and _old_blob_ref != _ref_unit.blob_ref:
            _stale_blobs.append(
                (_old_backend, _old_blob_ref, _ref_unit.unit_id, _old_gen)
            )

    return SaveSemanticUnitsResult(
        saved_units=saved_units,
        shared_state=shared_state,
        _ray_refs=_ray_refs,
        not_persisted=_not_persisted,
        xid_stats=dict(txn.stats),
        dead_units=list(_deleted_entries),
        stale_blobs=_stale_blobs,
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------



def _register_gpu_refs(
    uids: Any,
    manifest: PersistenceManifest,
    shared_state: SharedPicklerState,
) -> None:
    """Register the live GPU storages of the re-pickle closure's units for
    dirty tracking (docs/design/08 §Wave-3, Part B).

    Restore hands storages NEW ``data_ptr``s; ``manifest.live_storages`` maps
    the ORIGINAL SID → the restored storage. Registering ``owned`` **and**
    ``referenced`` SIDs here makes a subsequent re-pickle re-encounter each
    storage under its original SID (not a freshly allocated one), so:

    * owned SIDs' dirty bytes write to the unit's own region;
    * a *referenced* SID mutated in place (an optimizer stepping a model's
      params it does not own) is dirty-tracked and DMA'd to the OWNER's
      region — even though the owner is not re-pickled.
    """
    if not manifest.live_storages:
        return

    from looseleaf_backend.checkpoint import StorageEntry, _device_index

    for uid in uids:
        ref_unit = manifest.units.get(uid)
        if ref_unit is None or ref_unit.backend != "checkpoint":
            continue
        for sid in list(ref_unit.owned_sids or []) + list(ref_unit.referenced_sids or []):
            storage = manifest.live_storages.get(sid)
            if storage is None:
                continue
            device_tag = str(storage.device) if hasattr(storage, 'device') else "cuda:0"
            dev_idx = _device_index(device_tag)
            ptr_key = (storage.data_ptr(), dev_idx)
            if ptr_key not in shared_state.ptr_to_sid:
                physical_key = f"{dev_idx}_{storage.data_ptr()}_{storage.nbytes()}"
                shared_state.ptr_to_sid[ptr_key] = sid
                shared_state.key_to_sid[physical_key] = sid
                shared_state.sid_devices[sid] = device_tag
                shared_state.storages[ptr_key] = StorageEntry(
                    storage=storage, nbytes=storage.nbytes(),
                )


def _release_dead_units(
    dead: list[SemanticUnitEntry],
    object_store: Any,
    session_key: str,
) -> None:
    """Free a GC'd unit's skeleton bytes (docs/design/08 §Wave-3, Part C).

    Ray-backend units were pinned under ``{session_key}:su:unit:{uid}`` and
    never unpinned before — leaking in the detached ref-store for the life
    of the session. Checkpoint-backend units left an orphan ``unit_{uid}.pkl``
    (``entry.blob_ref`` is that path). The pool region is reclaimed lazily by
    the next ``save_units_to_pool`` (keyed on manifest membership), so it is
    not freed here. Best-effort: a release failure is logged, not raised."""
    for entry in dead:
        _release_blob(
            entry.backend, entry.blob_ref, entry.unit_id, entry.gen,
            object_store, session_key,
        )


def _repickle_ref(
    ref_unit: SemanticUnitEntry,
    globals_dict: dict[str, Any],
    manifest: PersistenceManifest,
    known_roots: dict[int, tuple[int, str]],
    txn: _SaveTxn,
    object_store: Any,
    session_key: str,
    _ray_refs: list,
    shared_state: Any = None,  # SharedPicklerState
    shm_dir: str = "",
    host_id: str = "local",
    restore_failed_uids: set[int] | None = None,
) -> None:
    """Re-pickle a refs-only unit: a full rebuild of its blob from live
    state (docs/design/08 invariant 1). The fresh memo becomes the unit's
    segment and its xid rows are re-slotted at ``txn.commit``."""
    uid = ref_unit.unit_id
    _t0 = _time.perf_counter()

    # Self-exclusion: never RootRef our own roots.
    pickler_roots = {k: v for k, v in known_roots.items() if v[0] != uid}
    _t1 = _time.perf_counter()

    payload = {name: globals_dict[name] for name in ref_unit.root_names
               if name in globals_dict}

    # FU-B guard: never overwrite a good blob with a payload derived from
    # a failed/partial restore. If any root is missing from globals (the
    # silent-partial restore path leaves it out) or the restore explicitly
    # flagged this unit, keep the old blob untouched — a stale-but-
    # consistent unit restores fine later, an empty re-pickle self-
    # destructs it.
    _missing_roots = [
        n for n in ref_unit.root_names if n not in payload
    ]
    if _missing_roots or (
        restore_failed_uids and uid in restore_failed_uids
    ):
        dlog(
            level=0, depth=2, tag="REPICKLE-SKIP-INCOMPLETE",
            msg=(
                f"uid={uid} roots={ref_unit.root_names} "
                f"missing={_missing_roots} "
                f"restore_failed={bool(restore_failed_uids and uid in restore_failed_uids)} "
                "— keeping previous blob"
            ),
        )
        return
    # Pass the real shm_dir so PEP 574 OOB buffers (numpy/pandas/Arrow
    # bytes) go through ``shared_state.deferred_oob`` → ``_flush_pool``
    # at save end, instead of being inlined into the ray object.
    blob, pickler = pickle_semantic_unit(
        payload, shm_dir,
        known_roots=pickler_roots,
        projection=txn.proj,
        uid=uid,
        exclude_uids=txn.excludes(uid),
        rows=manifest.xids,
        shared_state=shared_state,
    )
    _t2 = _time.perf_counter()

    # Store new blob. The unit's backend follows its *current* content
    # (06 §3.2): a ref that gained/lost OOB buffers moves between the
    # ray and checkpoint stores on re-pickle.
    new_backend = unit_backend(pickler)
    blob_ref = _store_blob(
        uid, blob, new_backend, shm_dir, object_store, session_key,
        _ray_refs, txn.gen,
    )
    _t3 = _time.perf_counter()

    # Stage the fresh segment + xid re-slotting; field writes only after
    # the blob is stored, so a storage failure leaves the entry untouched.
    txn.after_dump(uid, pickler)
    ref_unit.backend = new_backend
    ref_unit.blob_ref = blob_ref
    ref_unit.gen = txn.gen
    ref_unit.imports = list(pickler._emitted_refs)
    # docs/design/08 §Wave-3, Part A: a GPU unit re-pickled here re-derives
    # its owned/referenced SID split (the manifest owner keeps ownership via
    # ``txn.sid_owner``, so order across the closure is irrelevant). The byte
    # layer is preserved: ``arena_layout`` is left untouched and the unit is
    # not added to ``saved_units``, so its dirty bytes ride the existing
    # ``refs_only_with_dirty`` path (``prev_layout=arena_layout``); only the
    # skeleton blob changed. Re-pickling also registers every storage it
    # touched (owned AND referenced) into ``shared_state``, so an in-place
    # mutation of a referenced tensor is dirty-tracked and DMA'd to its
    # owner's region — no separate referenced-SID registration needed.
    _owned_sids, _referenced_sids = txn.split_sids(uid, pickler._encountered_sids)
    ref_unit.owned_sids = _owned_sids
    ref_unit.referenced_sids = _referenced_sids
    _oob_range_refs = pickler.get_oob_range()
    ref_unit.oob_range = _oob_range_refs
    ref_unit.oob_host = host_id if _oob_range_refs else None

    total_ms = (_t3 - _t0) * 1000
    if total_ms > 10:
        dlog(
            level=2, depth=3, tag="REPICKLE-DETAIL",
            msg=(
                f"uid={uid} roots={ref_unit.root_names} "
                f"prep={(_t1-_t0)*1000:.1f}ms "
                f"pickle={(_t2-_t1)*1000:.1f}ms "
                f"store={(_t3-_t2)*1000:.1f}ms "
                f"total={total_ms:.1f}ms "
                f"blob={len(blob)}B"
            ),
        )


def _store_blob(
    uid: int,
    blob: bytes,
    backend: str,
    shm_dir: str,
    object_store: Any,
    session_key: str,
    _ray_refs: list,
    gen: int,
) -> str:
    """Store a unit's skeleton blob; return its ``blob_ref``.

    Generation-qualified (16·A1): ``unit_{uid}.g{gen}.pkl`` files and
    ``{session_key}:su:unit:{uid}:g{gen}`` ray pins. A dump never
    overwrites the previous generation in place — the old blob stays
    intact until the manifest naming the new one is durably persisted
    (``release_stale_blobs``), so contagion-revert restores real bytes
    and a crash mid-save leaves a consistent store.

    ``checkpoint`` (the unit owns pool bytes): a file next to the pool
    regions in the session dir — hand-off unit, moved by the same
    prefetch pull as its regions. ``ray`` (self-contained blob): the Ray
    object store, pinned by the detached ref-store actor so it outlives
    the putting worker. Synchronous in both cases (docs/design/06 §3.1:
    ``done`` = durable).
    """
    if backend == "checkpoint":
        blob_ref = os.path.join(shm_dir, f"unit_{uid}.g{gen}.pkl")
        with open(blob_ref, "wb") as f:
            f.write(blob)
        return blob_ref
    pin_key = f"{session_key}:su:unit:{uid}:g{gen}"
    if object_store is not None:
        return object_store.put(blob, pin_keys=[pin_key])
    try:
        import ray as _ray
        obj_ref = _ray.put(blob)
        _ray_refs.append(obj_ref)
        return obj_ref.hex()
    except ImportError:
        # Test fallback: store in /tmp
        path = os.path.join("/tmp", f"unit_{uid}.g{gen}.pkl")
        with open(path, "wb") as f:
            f.write(blob)
        return path


def _release_blob(
    backend: str,
    blob_ref: str | None,
    uid: int,
    gen: int,
    object_store: Any,
    session_key: str,
) -> None:
    """Best-effort release of one stored blob generation (file unlink or
    ray unpin). Failures are logged, never raised — a leaked generation
    is recoverable garbage; an aborted save must not fail on cleanup."""
    try:
        if backend == "ray":
            if object_store is not None and hasattr(object_store, "unpin"):
                object_store.unpin(f"{session_key}:su:unit:{uid}:g{gen}")
        elif backend == "checkpoint":
            if blob_ref and os.path.exists(blob_ref):
                os.remove(blob_ref)
    except Exception as _exc:  # noqa: BLE001
        dlog(
            level=0, depth=2, tag="BLOB-RELEASE-FAIL",
            msg=(
                f"uid={uid} gen={gen} backend={backend}: "
                f"{type(_exc).__name__}: {_exc}"
            ),
        )


def release_stale_blobs(
    result: "SaveSemanticUnitsResult",
    object_store: Any = None,
    session_key: str = "",
) -> None:
    """Release previous-generation blobs AFTER the manifest is durably
    persisted (16·A1). Calling this any earlier re-opens the crash
    window: the durable manifest would name files that no longer exist.
    Best-effort; a crash before this call leaks at most one generation,
    reclaimed by session teardown."""
    for _backend, _blob_ref, _uid, _gen in (result.stale_blobs or []):
        _release_blob(
            _backend, _blob_ref, _uid, _gen, object_store, session_key,
        )
