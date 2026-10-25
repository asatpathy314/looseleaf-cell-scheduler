# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""Cross-unit identity through xid rows + anchored memo segments
(docs/design/08 §3). Behavioural tests over the real save → restore path
with an in-memory object store; a "worker" is a (registry, globals) pair.
"""
from __future__ import annotations

import gc
import tempfile
import weakref

import pytest

from looseleaf_backend.checkpoint import restore_semantic_units
from looseleaf_backend.manifest import ObjRef, PersistenceManifest
from looseleaf_backend.segments import SegmentRegistry
from looseleaf_backend.unit_graph import save_semantic_units


class InMemoryObjectStore:
    def __init__(self) -> None:
        self._store: dict[str, bytes] = {}
        self._pins: dict[str, str] = {}   # pin_key -> blob_ref
        self._n = 0

    def put(self, blob: bytes, pin_keys=None) -> str:
        key = f"blob_{self._n}"
        self._n += 1
        self._store[key] = blob
        for pk in (pin_keys or []):
            self._pins[pk] = key
        return key

    def get(self, blob_ref: str, pin_key=None) -> bytes:
        return self._store[blob_ref]

    def unpin(self, pin_key: str) -> None:
        ref = self._pins.pop(pin_key, None)
        if ref is not None:
            self._store.pop(ref, None)


class Holder:
    def __init__(self, inner):
        self.inner = inner


class Consumer:
    def __init__(self, ref):
        self.ref = ref


class Flaky:
    """Picklable until ``ok`` is cleared."""

    def __init__(self):
        self.ok = True

    def __reduce__(self):
        if not self.ok:
            raise TypeError("flaky object refused to pickle")
        return (Flaky, ())


def _save(manifest, registry, store, globals_dict, defs, refs=()):
    result = save_semantic_units(
        globals_dict=globals_dict, defs=list(defs), refs=list(refs),
        manifest=manifest, shm_dir=tempfile.mkdtemp(prefix="xid_"),
        object_store=store, registry=registry,
    )
    assert result is not None
    return result


def _restore_elsewhere(manifest, store, names):
    """Fresh worker: manifest through JSON, empty registry."""
    m = PersistenceManifest.from_json(manifest.to_json())
    reg = SegmentRegistry()
    r = restore_semantic_units(
        m, min_vars=set(names), gpu_device="cpu", shm_dir="",
        object_store=store, registry=reg,
    )
    return r, m, reg


def _objrefs(entry):
    return [r for r in entry.imports if isinstance(r, ObjRef)]


class TestThreeGenerationChain:
    def test_consumer_survives_owner_repickles_without_restore(self) -> None:
        """Audit S0 #1/#2: create → share → re-pickle the owner twice on the
        SAME worker (no restore in between) → restore the consumer on a
        fresh worker. Under memo-index addressing this returned the wrong
        object; under xid the row follows the owner's generations."""
        m = PersistenceManifest.empty()
        reg = SegmentRegistry()
        store = InMemoryObjectStore()
        holder = Holder({"k": 1})
        g = {"u": holder}
        _save(m, reg, store, g, defs=["u"])

        g["v"] = Consumer(holder.inner)
        _save(m, reg, store, g, defs=["v"], refs=["u"])
        v_entry = m.unit_of("v")
        refs = _objrefs(v_entry)
        assert len(refs) == 1
        xid = refs[0].xid
        u_uid = m.root_to_unit["u"]
        owner, idx1, rc = m.xids[xid]
        assert owner == u_uid and rc == 1

        # Generation 2: mutate + reshuffle the owner's structure so the
        # shared dict lands at a different memo index.
        inner = holder.inner
        del holder.inner
        holder.pre = list(range(20))
        holder.inner = inner
        inner["k"] = 2
        _save(m, reg, store, g, defs=[], refs=["u"])
        owner2, idx2, rc2 = m.xids[xid]
        assert (owner2, rc2) == (u_uid, 1)
        assert idx2 != idx1          # slot rewritten, consumer blob untouched

        # Generation 3.
        holder.pre.append(99)
        _save(m, reg, store, g, defs=[], refs=["u"])
        assert m.xids[xid][0] == u_uid

        r, _, _ = _restore_elsewhere(m, store, {"v"})
        rv = r.globals_dict["v"]
        ru = r.globals_dict["u"]           # pulled in through the xid edge
        assert rv.ref is ru.inner
        assert rv.ref == {"k": 2}

    def test_shared_object_identity_across_consumers(self) -> None:
        m = PersistenceManifest.empty()
        reg = SegmentRegistry()
        store = InMemoryObjectStore()
        holder = Holder([1, 2, 3])
        g = {"u": holder}
        _save(m, reg, store, g, defs=["u"])
        g["v"] = Consumer(holder.inner)
        g["w"] = Consumer(holder.inner)
        _save(m, reg, store, g, defs=["v", "w"], refs=["u"])
        xv = _objrefs(m.unit_of("v"))[0].xid
        xw = _objrefs(m.unit_of("w"))[0].xid
        assert xv == xw                      # one object, one xid
        assert m.xids[xv][2] == 2            # two referrers
        r, _, _ = _restore_elsewhere(m, store, {"v", "w"})
        assert r.globals_dict["v"].ref is r.globals_dict["w"].ref
        assert r.globals_dict["v"].ref is r.globals_dict["u"].inner


class TestSiblingsAndCycles:
    def test_sibling_repickle_stays_a_dag(self) -> None:
        # Two refs-only units sharing an object, both re-pickled every
        # save: the pending-exclusion order must never create A↔B.
        m = PersistenceManifest.empty()
        reg = SegmentRegistry()
        store = InMemoryObjectStore()
        shared = {"x": 1}
        g = {"a": Holder(shared), "b": Holder(shared)}
        _save(m, reg, store, g, defs=["a", "b"])
        for _ in range(3):
            shared["x"] += 1
            _save(m, reg, store, g, defs=[], refs=["a", "b"])   # no cycle raised
        r, _, _ = _restore_elsewhere(m, store, {"a", "b"})
        assert r.globals_dict["a"].inner is r.globals_dict["b"].inner
        assert r.globals_dict["a"].inner == {"x": 4}


class TestLifecycle:
    def test_consumer_redefinition_drops_row_and_anchor(self) -> None:
        m = PersistenceManifest.empty()
        reg = SegmentRegistry()
        store = InMemoryObjectStore()
        holder = Holder({"k": 1})
        g = {"u": holder}
        _save(m, reg, store, g, defs=["u"])
        g["v"] = Consumer(holder.inner)
        _save(m, reg, store, g, defs=["v"], refs=["u"])
        xid = _objrefs(m.unit_of("v"))[0].xid
        assert reg.anchored("", xid) is holder.inner
        g["v"] = 5                                     # redefinition
        _save(m, reg, store, g, defs=["v"])
        assert xid not in m.xids
        assert reg.anchored("", xid) is None

    def test_segment_replacement_frees_dropped_transient(self) -> None:
        class Foo:
            pass

        m = PersistenceManifest.empty()
        reg = SegmentRegistry()
        store = InMemoryObjectStore()
        holder = Holder({"k": 1})
        holder.t = Foo()
        ref = weakref.ref(holder.t)
        g = {"u": holder}
        _save(m, reg, store, g, defs=["u"])
        holder.t = None
        gc.collect()
        assert ref() is not None        # anchored by U's segment
        _save(m, reg, store, g, defs=[], refs=["u"])
        gc.collect()
        assert ref() is None            # died with the replaced segment


class TestEscrow:
    """08 §3.6 row 3: the owner rebinds the shared interior object; the
    consumer keeps the OLD object (Python semantics)."""

    def _share(self):
        m = PersistenceManifest.empty()
        reg = SegmentRegistry()
        store = InMemoryObjectStore()
        holder = Holder({"k": 1})
        g = {"u": holder}
        _save(m, reg, store, g, defs=["u"])
        g["v"] = Consumer(holder.inner)
        _save(m, reg, store, g, defs=["v"], refs=["u"])
        xid = _objrefs(m.unit_of("v"))[0].xid
        return m, reg, store, g, holder, xid

    def test_departed_object_is_escrowed_then_gc_when_unreferenced(self) -> None:
        m, reg, store, g, holder, xid = self._share()
        u_uid = m.root_to_unit["u"]
        old_inner = holder.inner
        holder.inner = {"new": 2}                      # rebind: old dict only in v
        res = _save(m, reg, store, g, defs=[], refs=["u"])
        assert res.xid_stats["escrowed"] == 1 and res.xid_stats["tombstoned"] == 0
        euid, _idx, rc = m.xids[xid]
        assert euid != u_uid and rc == 1
        assert m.units[euid].root_names == []          # rootless unit
        assert reg.anchored("", xid) is old_inner

        # Fresh worker: v restores to the OLD dict through the escrow unit;
        # u is not in the closure (no RootRef edge), nor is the escrow key.
        r, rm, rreg = _restore_elsewhere(m, store, {"v"})
        assert r.globals_dict["v"].ref == {"k": 1}
        assert "u" not in r.globals_dict and "#escrow" not in r.globals_dict
        assert rreg.anchored("", xid) is r.globals_dict["v"].ref

        # Wave-3 self-heal: re-saving v (which holds the escrowed object)
        # re-pickles v in the closure; v excludes the escrow's segment and
        # INLINES the object, taking ownership. The xid row + escrow unit are
        # then GC'd (nobody references them). v still restores to the value.
        res_h = _save(rm, rreg, store, r.globals_dict, defs=[], refs=["v"])
        assert _objrefs(rm.unit_of("v")) == []
        assert xid not in rm.xids and euid not in rm.units
        assert res_h.xid_stats["gc_units"] >= 1
        r2, _, _ = _restore_elsewhere(rm, store, {"v"})
        assert r2.globals_dict["v"].ref == {"k": 1}

    def test_escrow_pickle_failure_tombstones_and_names_xid(self) -> None:
        m = PersistenceManifest.empty()
        reg = SegmentRegistry()
        store = InMemoryObjectStore()
        holder = Holder(Flaky())
        g = {"u": holder}
        _save(m, reg, store, g, defs=["u"])
        g["v"] = Consumer(holder.inner)
        _save(m, reg, store, g, defs=["v"], refs=["u"])
        xid = _objrefs(m.unit_of("v"))[0].xid

        old = holder.inner
        old.ok = False
        holder.inner = None
        res = _save(m, reg, store, g, defs=[], refs=["u"])
        assert res.xid_stats["tombstoned"] == 1 and res.xid_stats["escrowed"] == 0
        assert xid not in m.xids
        with pytest.raises(Exception, match=f"ObjRef\\({xid}\\)"):
            _restore_elsewhere(m, store, {"v"})

        # Self-heal: the consumer's next save inlines the object.
        old.ok = True
        _save(m, reg, store, g, defs=[], refs=["v"])
        assert _objrefs(m.unit_of("v")) == []
        r, _, _ = _restore_elsewhere(m, store, {"v"})
        assert isinstance(r.globals_dict["v"].ref, Flaky)

    def test_escrow_contagion_from_not_persisted_unit(self) -> None:
        # 06 §5: the departing object references a root whose unit could
        # not be persisted this save → the escrow must not be stored.
        m, reg, store, g, holder, xid = self._share()
        p = Flaky()
        p.ok = False
        holder.inner["p"] = p
        g["p"] = p
        holder.inner = {"new": 1}
        res = _save(m, reg, store, g, defs=["p"], refs=["u"])
        assert "p" in m.absent
        assert res.xid_stats["tombstoned"] == 1 and res.xid_stats["escrowed"] == 0
        assert xid not in m.xids

    def test_ownership_migrates_with_dump_order(self) -> None:
        # Siblings both re-pickled: whichever is dumped first inlines the
        # shared object and the row follows it; consumers unaffected.
        m = PersistenceManifest.empty()
        reg = SegmentRegistry()
        store = InMemoryObjectStore()
        shared = {"x": 1}
        g = {"a": Holder(shared), "b": Holder(shared)}
        _save(m, reg, store, g, defs=["a", "b"])
        a_uid, b_uid = m.root_to_unit["a"], m.root_to_unit["b"]
        xid = _objrefs(m.unit_of("b"))[0].xid
        assert m.xids[xid][0] == a_uid
        res = _save(m, reg, store, g, defs=[], refs=["b", "a"])
        assert m.xids[xid][0] == b_uid
        assert res.xid_stats["claimed"] == 1
        assert _objrefs(m.unit_of("a")) == [ObjRef(xid)]
        assert _objrefs(m.unit_of("b")) == []
        r, _, _ = _restore_elsewhere(m, store, {"a", "b"})
        assert r.globals_dict["a"].inner is r.globals_dict["b"].inner


class TestSegmentCap:
    def test_eviction_degrades_to_copies_without_breaking_restore(self) -> None:
        """08 §3.8: the segment cap is a resource cap. Evicted interiors
        stop being discoverable (later consumers inline copies); existing
        rows and blobs keep working."""
        m = PersistenceManifest.empty()
        reg = SegmentRegistry(cap_entries=1)
        store = InMemoryObjectStore()
        holder = Holder({"k": 1})
        g = {"u": holder}
        _save(m, reg, store, g, defs=["u"])
        g["v"] = Consumer(holder.inner)
        _save(m, reg, store, g, defs=["v"], refs=["u"])
        xid = _objrefs(m.unit_of("v"))[0].xid
        u_uid = m.root_to_unit["u"]

        # Two unrelated saves push u's and v's segments out.
        g["w1"] = [1, 2]
        _save(m, reg, store, g, defs=["w1"])
        assert reg.segment("", u_uid) is None
        g["w2"] = Consumer(holder.inner)
        res = _save(m, reg, store, g, defs=["w2"])
        w2_uid = m.root_to_unit["w2"]
        # u's interior was not discoverable → w2 serialised the object by
        # value; its fresh segment holds the live object, so the row is
        # re-claimed for w2 (§3.6 row 2) and v keeps resolving.
        assert _objrefs(m.unit_of("w2")) == []
        assert res.xid_stats["claimed"] == 1
        assert m.xids[xid][0] == w2_uid

        r, _, _ = _restore_elsewhere(m, store, {"v", "w2"})
        assert r.globals_dict["v"].ref is r.globals_dict["w2"].ref
        assert "u" not in r.globals_dict                # no edge to u any more
        # The accepted degradation: u's blob carries its own copy.
        r2, _, _ = _restore_elsewhere(m, store, {"u", "v"})
        assert r2.globals_dict["u"].inner == r2.globals_dict["v"].ref
        assert r2.globals_dict["u"].inner is not r2.globals_dict["v"].ref


class TestFuA:
    """docs/design/08 §Wave-3 Part A: a shared object mutated through an
    alias, in a cell that does NOT reference the owner, still persists —
    the owner is pulled into the re-pickle closure over the ObjRef edge."""

    def test_mutate_shared_through_alias_persists(self) -> None:
        m = PersistenceManifest.empty()
        reg = SegmentRegistry()
        store = InMemoryObjectStore()
        u = Holder({"k": 1})
        g = {"u": u}
        _save(m, reg, store, g, defs=["u"])
        g["v"] = Consumer(u.inner)           # v.ref IS u.inner (shared dict)
        _save(m, reg, store, g, defs=["v"], refs=["u"])
        assert _objrefs(m.unit_of("v"))       # v references u's interior by xid

        # Mutate the shared dict THROUGH v, in a cell that refs only v.
        u.inner["k"] = 99
        _save(m, reg, store, g, defs=[], refs=["v"])   # u NOT in refs

        # Fresh worker: restoring u must see the mutation (its owner was
        # re-pickled because v's ObjRef edge pulled it into the closure).
        r, _, _ = _restore_elsewhere(m, store, {"u"})
        assert r.globals_dict["u"].inner["k"] == 99

        # And restoring v sees it too (same object).
        r2, _, _ = _restore_elsewhere(m, store, {"v"})
        assert r2.globals_dict["v"].ref["k"] == 99

    def test_two_hop_mutation_persists(self) -> None:
        # d.w owned by d; c.ref = d.w; b.ref = c  → mutate through b two hops.
        m = PersistenceManifest.empty()
        reg = SegmentRegistry()
        store = InMemoryObjectStore()
        d = Holder({"deep": 1})
        _save(m, reg, store, {"d": d}, defs=["d"])
        c = Consumer(d.inner)                       # c.ref = d.inner
        g = {"d": d, "c": c}
        _save(m, reg, store, g, defs=["c"], refs=["d"])
        b = Consumer(c)                             # b.ref = c
        g["b"] = b
        _save(m, reg, store, g, defs=["b"], refs=["c"])
        # mutate d.inner through b.ref.ref, cell refs only b
        b.ref.ref["deep"] = 42
        _save(m, reg, store, g, defs=[], refs=["b"])
        r, _, _ = _restore_elsewhere(m, store, {"d"})
        assert r.globals_dict["d"].inner["deep"] == 42


class TestGenerationalBlobs:
    """16·A1: a dump never overwrites the previous blob generation in
    place, so contagion-revert restores REAL old bytes, and the previous
    generation is released only via ``release_stale_blobs`` (after the
    manifest is durably persisted)."""

    def test_reverted_ref_restores_previous_bytes(self) -> None:
        m = PersistenceManifest.empty()
        reg = SegmentRegistry()
        store = InMemoryObjectStore()
        u = Holder({"v": 1})
        g = {"u": u}
        _save(m, reg, store, g, defs=["u"])
        uid = m.root_to_unit["u"]
        assert m.save_seq == 1 and m.units[uid].gen == 1
        blob_ref_g1 = m.units[uid].blob_ref

        # Mutate u AND make its re-pickle reference a new def that
        # cannot be saved (a generator is a process-bound root): u's
        # fresh blob emits RootRef(bad) -> contagion reverts u.
        u.inner["v"] = 2
        bad = (x for x in [1])
        u.friend = bad
        g["bad"] = bad
        r2 = _save(m, reg, store, g, defs=["bad"], refs=["u"])

        assert "u" in r2.not_persisted and "bad" in r2.not_persisted
        assert m.units[uid].gen == 1                 # reverted to gen 1
        assert m.units[uid].blob_ref == blob_ref_g1
        assert r2.stale_blobs == []                  # nothing to clean

        # The money assertion: a fresh worker restoring "u" gets the
        # PRE-mutation value — the old bytes were never overwritten.
        # (Before 16·A1 the g1 path had been clobbered by the discarded
        # new generation at dump time.)
        del u.friend                                  # local object only
        r, _, _ = _restore_elsewhere(m, store, ["u"])
        assert r.globals_dict["u"].inner == {"v": 1}

    def test_stale_generation_released_only_on_request(self) -> None:
        from looseleaf_backend.unit_graph import release_stale_blobs

        m = PersistenceManifest.empty()
        reg = SegmentRegistry()
        store = InMemoryObjectStore()
        u = Holder({"v": 1})
        g = {"u": u}
        _save(m, reg, store, g, defs=["u"])
        uid = m.root_to_unit["u"]
        g1_pin = f":su:unit:{uid}:g1"
        assert g1_pin in store._pins

        u.inner["v"] = 2
        r2 = _save(m, reg, store, g, defs=[], refs=["u"])
        assert m.save_seq == 2 and m.units[uid].gen == 2
        # Old generation still pinned until the caller (worker) persists
        # the manifest and calls release_stale_blobs.
        assert g1_pin in store._pins
        assert r2.stale_blobs and r2.stale_blobs[0][3] == 1

        release_stale_blobs(r2, object_store=store, session_key="")
        assert g1_pin not in store._pins
        assert f":su:unit:{uid}:g2" in store._pins

        # And the current generation still restores fine elsewhere.
        r, _, _ = _restore_elsewhere(m, store, ["u"])
        assert r.globals_dict["u"].inner == {"v": 2}

    def test_checkpoint_backend_old_file_survives_until_release(self) -> None:
        torch = pytest.importorskip("torch")
        import os as _os
        from looseleaf_backend.unit_graph import release_stale_blobs

        m = PersistenceManifest.empty()
        reg = SegmentRegistry()
        store = InMemoryObjectStore()
        shm_dir = tempfile.mkdtemp(prefix="xid_gen_")
        u = Holder(torch.ones(4))         # SID -> checkpoint backend
        g = {"u": u}
        r1 = save_semantic_units(
            globals_dict=g, defs=["u"], refs=[], manifest=m,
            shm_dir=shm_dir, object_store=store, registry=reg,
        )
        uid = m.root_to_unit["u"]
        f_g1 = m.units[uid].blob_ref
        assert f_g1.endswith(f"unit_{uid}.g1.pkl") and _os.path.exists(f_g1)

        u.inner.add_(1)
        r2 = save_semantic_units(
            globals_dict=g, defs=[], refs=["u"], manifest=m,
            shm_dir=shm_dir, object_store=store, registry=reg,
        )
        f_g2 = m.units[uid].blob_ref
        assert f_g2.endswith(f"unit_{uid}.g2.pkl")
        assert _os.path.exists(f_g1) and _os.path.exists(f_g2)  # both live

        release_stale_blobs(r2, object_store=store, session_key="")
        assert not _os.path.exists(f_g1)
        assert _os.path.exists(f_g2)
