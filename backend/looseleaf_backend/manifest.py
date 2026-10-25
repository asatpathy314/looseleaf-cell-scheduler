# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""Persistence manifest for semantic-unit checkpoint ownership.

Pure Python + json.  No torch/numpy dependency.

Design notes are inline throughout this module.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Literal, Union


class StateNotPersistedError(RuntimeError):
    """A requested ref was defined but could not be persisted (manifest.absent).

    Raised at FETCH time on a worker that needs the name, carrying the
    save-time reason — the precise replacement for the bare NameError the
    user would otherwise hit at exec."""


# ---------------------------------------------------------------------------
# Semantic Unit import references
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RootRef:
    """Reference to another unit's root binding."""
    unit_id: int
    root_name: str

    def to_dict(self) -> dict:
        return {"type": "root", "unit_id": self.unit_id, "root_name": self.root_name}

    @classmethod
    def from_dict(cls, d: dict) -> RootRef:
        return cls(unit_id=d["unit_id"], root_name=d["root_name"])


@dataclass(frozen=True)
class ObjRef:
    """Reference to a shared interior object of another unit, by ``xid``.

    The xid is a permanent per-object id (docs/design/08 §3.1); *where* the
    object currently lives — ``(owner_uid, memo_idx)`` — is a row in
    ``PersistenceManifest.xids`` that the owner's save rewrites. Nothing
    generation-dependent is frozen into a consumer blob.
    """
    xid: int

    def to_dict(self) -> dict:
        return {"type": "obj", "xid": self.xid}

    @classmethod
    def from_dict(cls, d: dict) -> ObjRef:
        if "xid" not in d:
            raise ValueError(
                "ObjRef uses the pre-xid (unit_id, memo_idx) wire format; this "
                "session's manifest predates the identity redesign "
                "(docs/design/08) and must be recreated"
            )
        return cls(xid=int(d["xid"]))


ImportRef = Union[RootRef, ObjRef]


def _import_ref_from_dict(d: dict) -> ImportRef:
    if d["type"] == "root":
        return RootRef.from_dict(d)
    elif d["type"] == "obj":
        return ObjRef.from_dict(d)
    raise ValueError(f"Unknown import ref type: {d['type']}")


# ---------------------------------------------------------------------------
# Semantic Unit entry
# ---------------------------------------------------------------------------

@dataclass
class SemanticUnitEntry:
    """One semantic unit in the manifest."""
    unit_id: int
    root_names: list[str]
    backend: Literal["checkpoint", "ray"]
    # SIDs whose bytes THIS unit writes into the pool (it is the canonical
    # owner). docs/design/08 §Wave-2: a storage is owned by exactly one unit.
    owned_sids: list[int] | None = None
    # SIDs this unit's blob structurally references (``("storage", sid)``)
    # but does NOT own — another unit owns the bytes. On save this unit does
    # not write them; on restore it needs them DMA'd (owned ∪ referenced) but
    # does not pull the owner's blob (region closure). Parallel to ``imports``
    # (xid edges) but for the tensor/SID byte layer, and NOT an ObjRef: the
    # reference is the inlined ``("storage", sid)`` tag, identity is carried
    # by the SID + the restore canonical cache, not by a row.
    referenced_sids: list[int] | None = None
    blob_ref: str | None = None
    # Save generation of the current blob (16·A1). Blob files are
    # generation-qualified (``unit_{uid}.g{gen}.pkl``) and ray pins are
    # ``{session}:su:unit:{uid}:g{gen}``: a dump never overwrites the
    # previous generation in place, so contagion-revert really restores
    # the old bytes, a crash mid-save leaves the durable manifest
    # pointing at intact files, and a stale cross-host copy can never
    # be mistaken for the current one (its filename differs).
    gen: int = 0
    imports: list[ImportRef] = field(default_factory=list)
    # PEP-574 OOB buffer slice this unit owns in the session's oob_arena
    # layout: (start, end) — half-open range of absolute buf_idxs; None if
    # unit emitted no buffers.
    oob_range: tuple[int, int] | None = None
    # Host that wrote this unit's OOB buffers. Set by ``save_semantic_units``
    # to the saving host's id. Dispatcher-side kickoff walks the closure's
    # entries to decide which writer host(s) to pull from — the per-entry
    # layout host field is a cache, this is the authoritative source that
    # survives bundle transfer and cross-host migration (Fix 2).
    oob_host: str | None = None
    # ARENA_POOL_DESIGN Phase 3: per-unit byte offsets into pool slices.
    #
    # ``arena_layout`` maps each owned SID → ``(offset, nbytes)`` within this
    # unit's GPU slice (allocated via
    # ``actor.pool_alloc_region(sid, unit_id, ...)``). Mirrors the existing
    # session-wide ``arena_layout.json`` schema so the restore path can
    # allocate exact-sized DMA destinations without an out-of-band nbytes
    # lookup. Computed by ``compute_arena_layout(unit.entries)`` at save
    # time. None when the unit has no GPU storages.
    arena_layout: dict[int, tuple[int, int]] | None = None
    # ``oob_layout`` maps each ``buf_idx`` in ``oob_range`` → (offset, size)
    # within this unit's OOB slice (allocated via
    # ``actor.pool_alloc_region(sid, -unit_id - 1, ...)``). Replaces the
    # session-global ``oob_arena_layout.json`` under the pool path.
    # None when the unit has no OOB buffers.
    oob_layout: dict[int, tuple[int, int]] | None = None
    # ARENA_POOL_DESIGN Phase 4: per-unit ownership metadata.
    #
    # ``arena_host`` is the host that saved this unit's GPU slice (origin).
    # Parallel to the existing ``oob_host`` (line 83). Set once at save
    # time; never mutated post-save. Mutable "currently lives at" tracking
    # is in the Redis HASH ``looseleaf:session:{sid}:pool_owner`` overlay
    # (partition by region_id, lock-free). Manifest fields act as the
    # cold-cluster fallback when the overlay is missing / stale.
    arena_host: str | None = None
    # ``arena_slice_size`` / ``oob_slice_size`` record bytes returned by
    # ``pool_alloc_region`` (dlmalloc may round up). Used by cross-host
    # ``pool_pull_regions`` to allocate matching local slots and by future
    # BUFFER_POOL_DESIGN eviction analytics ("how many bytes does unit
    # U occupy?"). None under flag-off; non-zero exactly when the
    # corresponding layout field is non-empty.
    arena_slice_size: int | None = None
    oob_slice_size: int | None = None


@dataclass
class PersistenceManifest:
    """Session-level manifest for semantic-unit checkpoint metadata."""

    # --- Session-level metadata ---
    # Cross-unit, must survive across cells.
    #
    # key_to_sid: physical_key → SID.  Ensures same storage gets same SID
    # across kill/re-fork (fingerprint reuse).
    key_to_sid: dict[str, int] = field(default_factory=dict)
    #
    # sid_devices: SID → device tag ("cuda:0", "cpu", etc.).
    sid_devices: dict[int, str] = field(default_factory=dict)

    # --- Semantic Unit fields ---
    encoding_kind: Literal["semantic_unit"] = "semantic_unit"
    units: dict[int, SemanticUnitEntry] = field(default_factory=dict)
    root_to_unit: dict[str, int] = field(default_factory=dict)
    next_unit_id: int = 0

    # Names this session defined but could NOT persist: name → reason.
    # A name is in exactly one state — present (``root_to_unit`` has a live
    # uid) or absent (here) — never both, never neither after its defining
    # cell. Populated by ``save_semantic_units`` when a unit is unpicklable
    # (a process-bound object: subprocess, socket, lock, live handle) or
    # transitively references one. The record is durable (Redis/JSON) so a
    # *different* worker fetching the name gets a precise error at FETCH
    # ("`proc` was not persisted: cannot pickle …") instead of a bare
    # NameError two cells downstream. See docs/design/06 §5.
    absent: dict[str, str] = field(default_factory=dict)

    # Cross-unit identity table (docs/design/08 §3.1): xid → (owner_uid,
    # memo_idx, refcount). The memo index is the slot of the object in the
    # owner's CURRENT blob; the owner's save overwrites it (no history, no
    # translation chain). ``refcount`` counts units whose ``imports`` carry
    # ``ObjRef(xid)``; the row (and the worker-side anchor) is dropped at
    # zero. Written like ``absent``: ``next_xid`` unconditionally, ``xids``
    # when non-empty.
    xids: dict[int, tuple[int, int, int]] = field(default_factory=dict)
    next_xid: int = 0

    # Session-wide monotonic counter for OOB buffer indices. Each
    # PickleBuffer emitted during save gets a unique idx (not a per-save
    # queue position), so remote-host OOB cache keyed on buf_idx stays
    # unambiguous across multiple saves + migrations.
    next_oob_idx: int = 0

    # Monotonic save-generation counter (16·A1): each save runs as
    # generation ``save_seq + 1`` and writes it back on a successful
    # commit. Blob filenames / ray pin keys embed the generation.
    save_seq: int = 0

    # Transient (not serialized): sid → live UntypedStorage from restore.
    # Populated by restore_semantic_units, consumed by save for dirty tracking.
    live_storages: dict = field(default_factory=dict, repr=False)

    # --- Semantic Unit queries ---

    def unit_of(self, var_name: str) -> SemanticUnitEntry | None:
        """Look up the semantic unit entry for a variable, or None."""
        uid = self.root_to_unit.get(var_name)
        if uid is None:
            return None
        return self.units.get(uid)

    # --- Semantic Unit mutations ---

    def allocate_unit_id(self) -> int:
        """Return a fresh stable unit_id and increment the counter."""
        uid = self.next_unit_id
        self.next_unit_id += 1
        return uid

    def allocate_xid(self) -> int:
        """Return a fresh permanent cross-unit object id."""
        xid = self.next_xid
        self.next_xid += 1
        return xid

    def import_target(self, ref: ImportRef) -> int | None:
        """Unit an import edge points at: RootRef → its unit; ObjRef → the
        xid row's current owner (None if the row is gone/tombstoned)."""
        if isinstance(ref, RootRef):
            return ref.unit_id
        row = self.xids.get(ref.xid)
        return row[0] if row is not None else None

    def rows_owned_by(self, uid: int) -> list[tuple[int, int]]:
        """``[(xid, memo_idx)]`` for rows currently owned by ``uid``."""
        return [(xid, row[1]) for xid, row in self.xids.items() if row[0] == uid]

    def sid_owner_index(
        self, extra_units: dict[int, SemanticUnitEntry] | None = None
    ) -> dict[int, int]:
        """``sid → owning unit_id`` over every unit's ``owned_sids``
        (docs/design/08 §Wave-2). ``extra_units`` overlays this save's
        not-yet-upserted units so the owned/referenced split sees the
        same-save owners; on a conflict the extra (fresher) unit wins.
        """
        index: dict[int, int] = {}
        for uid, entry in self.units.items():
            if entry.owned_sids:
                for sid in entry.owned_sids:
                    index[sid] = uid
        if extra_units:
            for uid, entry in extra_units.items():
                if entry.owned_sids:
                    for sid in entry.owned_sids:
                        index[sid] = uid
        return index

    def upsert_unit(self, entry: SemanticUnitEntry) -> None:
        """Insert or replace a semantic unit.  Updates root_to_unit.

        A name that is now present cannot also be absent: a successful
        redefinition heals a previous not-persisted record.
        """
        self.units[entry.unit_id] = entry
        for name in entry.root_names:
            self.root_to_unit[name] = entry.unit_id
            self.absent.pop(name, None)

    def incoming_refs(
        self, extra_units: dict[int, SemanticUnitEntry] | None = None
    ) -> dict[int, int]:
        """``unit_id → number of incoming references`` (docs/design/08 §3.3,
        §Wave-3). An edge into unit U is any other unit's:

        * ``RootRef(U, ·)`` import,
        * ``ObjRef(xid)`` whose xid row is owned by U,
        * ``referenced_sids`` entry whose SID is owned by U.

        Self-edges are ignored (a unit referencing its own objects does not
        keep itself alive). ``extra_units`` overlays this save's units.
        """
        units: dict[int, SemanticUnitEntry] = dict(self.units)
        if extra_units:
            units.update(extra_units)
        sid_owner = self.sid_owner_index(extra_units)
        counts: dict[int, int] = {uid: 0 for uid in units}
        for uid, entry in units.items():
            targets: list[int] = []
            for imp in entry.imports:
                t = self.import_target(imp)
                if t is not None:
                    targets.append(t)
            for sid in (entry.referenced_sids or []):
                owner = sid_owner.get(sid)
                if owner is not None:
                    targets.append(owner)
            for t in targets:
                if t != uid and t in counts:
                    counts[t] += 1
        return counts

    def gc_units(
        self,
        protect: set[int] | None = None,
        extra_units: dict[int, SemanticUnitEntry] | None = None,
    ) -> list[SemanticUnitEntry]:
        """Drop, to a fixpoint, every unit that has **no root_names AND zero
        incoming references** (docs/design/08 §3.3). Dropping a unit removes
        its own outgoing edges, which can orphan more units — hence the
        loop. ``protect`` uids are never dropped (e.g. this save's fresh
        units). Returns the reaped entries (for byte release by the caller).

        Only the manifest's own ``units`` are mutated; ``extra_units`` is a
        read-only overlay so incoming-ref counting sees same-save units.
        """
        protect = protect or set()
        dead: list[SemanticUnitEntry] = []
        changed = True
        while changed:
            changed = False
            counts = self.incoming_refs(extra_units)
            for uid, entry in list(self.units.items()):
                if uid in protect:
                    continue
                if entry.root_names:
                    continue
                if counts.get(uid, 0) > 0:
                    continue
                del self.units[uid]
                dead.append(entry)
                changed = True
                # Release the dead unit's live storages so torch can free the
                # VRAM/host memory. Its owned SIDs have no live owner or
                # referrer left (a referrer would have kept it alive via
                # incoming_refs), so ``live_storages`` held the last strong
                # ref pinning them. referenced SIDs belong to other live
                # units and are deliberately left untouched.
                if self.live_storages:
                    for _sid in (entry.owned_sids or []):
                        self.live_storages.pop(_sid, None)
        return dead

    def detach_roots(self, names: set[str]) -> set[int]:
        """Remove **one name at a time** from its unit's ``root_names``
        (docs/design/08 §3.3). Fixes the alias-sibling bug: redefining one
        name of a multi-name unit must not evict its siblings. Returns the
        affected unit ids (callers usually follow with ``gc_units``)."""
        affected: set[int] = set()
        for name in names:
            uid = self.root_to_unit.pop(name, None)
            if uid is None:
                continue
            affected.add(uid)
            entry = self.units.get(uid)
            if entry is not None:
                try:
                    entry.root_names.remove(name)
                except ValueError:
                    pass
        return affected

    def remove_unit_roots(self, names: set[str]) -> list[SemanticUnitEntry]:
        """Detach ``names`` then GC any unit left with no name and no
        incoming reference. Returns the reaped entries."""
        self.detach_roots(names)
        return self.gc_units()

    # --- Persistence ---

    def save(self, path: str) -> None:
        """Save manifest to JSON file.

        Int keys are converted to str for JSON compatibility (same pattern
        as checkpoint.py:1600).
        """
        data: dict = {
            "key_to_sid": self.key_to_sid,
            "sid_devices": {str(k): v for k, v in self.sid_devices.items()},
            "encoding_kind": self.encoding_kind,
            # Session-scoped scalars — written unconditionally. If
            # nested under ``if self.units:`` they'd drop to 0 during
            # any empty-manifest snapshot (e.g. between root deletions
            # and the next save), breaking Fix 3's monotonic-idx
            # invariant for buf_idx reuse across snapshots.
            "next_oob_idx": self.next_oob_idx,
            "next_unit_id": self.next_unit_id,
            "next_xid": self.next_xid,
            "save_seq": self.save_seq,
        }
        if self.units:
            data["units"] = {
                str(uid): _unit_entry_to_dict(entry)
                for uid, entry in self.units.items()
            }
            data["root_to_unit"] = self.root_to_unit
        if self.absent:
            data["absent"] = self.absent
        if self.xids:
            data["xids"] = {str(x): list(row) for x, row in self.xids.items()}
        with open(path, "w") as f:
            json.dump(data, f, separators=(",", ":"))

    @classmethod
    def load(cls, path: str) -> PersistenceManifest:
        """Load manifest from JSON file."""
        with open(path) as f:
            data = json.load(f)

        sid_devices: dict[int, str] = {
            int(k): v for k, v in data.get("sid_devices", {}).items()
        }

        units: dict[int, SemanticUnitEntry] = {}
        for uid_str, uentry_dict in data.get("units", {}).items():
            uid = int(uid_str)
            units[uid] = _unit_entry_from_dict(uid, uentry_dict)

        return cls(
            key_to_sid=data.get("key_to_sid", {}),
            sid_devices=sid_devices,
            encoding_kind="semantic_unit",
            units=units,
            root_to_unit=data.get("root_to_unit", {}),
            next_unit_id=data.get("next_unit_id", 0),
            next_oob_idx=data.get("next_oob_idx", 0),
            save_seq=data.get("save_seq", 0),
            absent=data.get("absent", {}),
            xids={
                int(k): (int(v[0]), int(v[1]), int(v[2]))
                for k, v in data.get("xids", {}).items()
            },
            next_xid=data.get("next_xid", 0),
        )

    @classmethod
    def empty(cls) -> PersistenceManifest:
        """Return a fresh empty manifest."""
        return cls()

    # --- JSON serialization (for Redis) ---

    def to_json(self) -> str:
        """Serialize manifest to JSON string."""
        data: dict = {
            "key_to_sid": self.key_to_sid,
            "sid_devices": {str(k): v for k, v in self.sid_devices.items()},
            "encoding_kind": self.encoding_kind,
            # Always-persisted scalars — see comment in ``save()``.
            "next_oob_idx": self.next_oob_idx,
            "next_unit_id": self.next_unit_id,
            "next_xid": self.next_xid,
            "save_seq": self.save_seq,
        }
        if self.units:
            data["units"] = {
                str(uid): _unit_entry_to_dict(entry)
                for uid, entry in self.units.items()
            }
            data["root_to_unit"] = self.root_to_unit
        if self.absent:
            data["absent"] = self.absent
        if self.xids:
            data["xids"] = {str(x): list(row) for x, row in self.xids.items()}
        return json.dumps(data, separators=(",", ":"))

    @classmethod
    def from_json(cls, json_str: str) -> PersistenceManifest:
        """Deserialize manifest from JSON string."""
        data = json.loads(json_str)

        sid_devices: dict[int, str] = {
            int(k): v for k, v in data.get("sid_devices", {}).items()
        }

        units: dict[int, SemanticUnitEntry] = {}
        for uid_str, uentry_dict in data.get("units", {}).items():
            uid = int(uid_str)
            units[uid] = _unit_entry_from_dict(uid, uentry_dict)

        return cls(
            key_to_sid=data.get("key_to_sid", {}),
            sid_devices=sid_devices,
            encoding_kind="semantic_unit",
            units=units,
            root_to_unit=data.get("root_to_unit", {}),
            next_unit_id=data.get("next_unit_id", 0),
            next_oob_idx=data.get("next_oob_idx", 0),
            save_seq=data.get("save_seq", 0),
            absent=data.get("absent", {}),
            xids={
                int(k): (int(v[0]), int(v[1]), int(v[2]))
                for k, v in data.get("xids", {}).items()
            },
            next_xid=data.get("next_xid", 0),
        )

    def save_redis(self, redis_client: object, session_id: str) -> None:
        """Save manifest to Redis."""
        key = f"looseleaf:manifest:{session_id}"
        redis_client.set(key, self.to_json())  # type: ignore[union-attr]

    @classmethod
    def load_redis(cls, redis_client: object, session_id: str) -> PersistenceManifest | None:
        """Load manifest from Redis. Returns None if not found."""
        key = f"looseleaf:manifest:{session_id}"
        data = redis_client.get(key)  # type: ignore[union-attr]
        if data is None:
            return None
        if isinstance(data, bytes):
            data = data.decode("utf-8")
        return cls.from_json(data)

    @classmethod
    def delete_redis(cls, redis_client: object, session_id: str) -> None:
        """Delete a session's manifest from Redis. Idempotent. Used by
        the WS-close cleanup path so manifest doesn't leak as orphan
        ``looseleaf:manifest:{sid}`` keys (it has no TTL — every closed
        session would otherwise accumulate)."""
        key = f"looseleaf:manifest:{session_id}"
        try:
            redis_client.delete(key)  # type: ignore[union-attr]
        except Exception:
            pass

# ---------------------------------------------------------------------------
# SemanticUnitEntry serialization
# ---------------------------------------------------------------------------

def _unit_entry_to_dict(entry: SemanticUnitEntry) -> dict:
    """Serialize a SemanticUnitEntry to a JSON-compatible dict."""
    d: dict = {
        "root_names": entry.root_names,
        "backend": entry.backend,
    }
    if entry.owned_sids is not None:
        d["owned_sids"] = entry.owned_sids
    if entry.referenced_sids is not None:
        d["referenced_sids"] = entry.referenced_sids
    if entry.blob_ref is not None:
        d["blob_ref"] = entry.blob_ref
    if entry.gen:
        d["gen"] = entry.gen
    if entry.imports:
        d["imports"] = [ref.to_dict() for ref in entry.imports]
    if entry.oob_range is not None:
        d["oob_range"] = [entry.oob_range[0], entry.oob_range[1]]
    if entry.oob_host is not None:
        d["oob_host"] = entry.oob_host
    if entry.arena_layout:
        d["arena_layout"] = {
            str(k): [v[0], v[1]] for k, v in entry.arena_layout.items()
        }
    if entry.oob_layout:
        d["oob_layout"] = {
            str(k): [v[0], v[1]] for k, v in entry.oob_layout.items()
        }
    if entry.arena_host is not None:
        d["arena_host"] = entry.arena_host
    if entry.arena_slice_size is not None:
        d["arena_slice_size"] = entry.arena_slice_size
    if entry.oob_slice_size is not None:
        d["oob_slice_size"] = entry.oob_slice_size
    return d


def _unit_entry_from_dict(uid: int, d: dict) -> SemanticUnitEntry:
    """Deserialize a SemanticUnitEntry from a JSON dict."""
    imports: list[ImportRef] = []
    for ref_dict in d.get("imports", []):
        imports.append(_import_ref_from_dict(ref_dict))
    _raw_oob = d.get("oob_range")
    oob_range = (
        (int(_raw_oob[0]), int(_raw_oob[1])) if _raw_oob else None
    )
    raw_al = d.get("arena_layout")
    arena_layout: dict[int, tuple[int, int]] | None = (
        {int(k): (int(v[0]), int(v[1])) for k, v in raw_al.items()}
        if raw_al else None
    )
    raw_ol = d.get("oob_layout")
    oob_layout: dict[int, tuple[int, int]] | None = (
        {int(k): (int(v[0]), int(v[1])) for k, v in raw_ol.items()}
        if raw_ol
        else None
    )
    return SemanticUnitEntry(
        unit_id=uid,
        root_names=d["root_names"],
        backend=d["backend"],
        owned_sids=d.get("owned_sids"),
        referenced_sids=d.get("referenced_sids"),
        blob_ref=d.get("blob_ref"),
        gen=int(d.get("gen", 0)),
        imports=imports,
        oob_range=oob_range,
        oob_host=d.get("oob_host"),
        arena_layout=arena_layout,
        oob_layout=oob_layout,
        arena_host=d.get("arena_host"),
        arena_slice_size=d.get("arena_slice_size"),
        oob_slice_size=d.get("oob_slice_size"),
    )
