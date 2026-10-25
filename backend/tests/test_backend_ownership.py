"""Backend = ownership of pool bytes (docs/design/06 §3.2).

A unit is ``checkpoint`` iff *it* externalized bytes into the host pool —
torch storages (SIDs) or PEP-574 OOB buffers; a self-contained blob is
``ray``. Referencing a pool-backed unit does not flip the referrer. The
refs-only re-pickle path follows the same rule and re-pickles every
refs-only unit without SIDs (OOB-only units included), storing under
the unit's *current* backend.

Also pins the Stage A2 contract that ``_store_blob`` is synchronous and
has exactly two homes (session-dir file / object_store.put).
"""
from __future__ import annotations

import inspect
import os
import tempfile

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

from looseleaf_backend.manifest import PersistenceManifest, RootRef
from looseleaf_backend.unit_graph import (
    _store_blob,
    save_semantic_units,
    unit_backend,
)


class RecordingObjectStore:
    def __init__(self) -> None:
        self.puts: list[tuple[bytes, list[str] | None]] = []
        self._store: dict[str, bytes] = {}

    def put(self, blob: bytes, pin_keys=None) -> str:
        key = f"blob_{len(self.puts)}"
        self.puts.append((blob, pin_keys))
        self._store[key] = blob
        return key

    def get(self, blob_ref: str, pin_key=None) -> bytes:
        return self._store[blob_ref]


def _save(manifest, shm_dir, store, *, globals_dict, defs, refs=(), **kw):
    return save_semantic_units(
        globals_dict=globals_dict,
        defs=list(defs),
        refs=list(refs),
        manifest=manifest,
        shm_dir=shm_dir,
        object_store=store,
        session_key="sess",
        **kw,
    )


def _unit(manifest, name):
    return manifest.units[manifest.root_to_unit[name]]


class TestBackendCriterion:
    def test_oob_only_unit_is_checkpoint_and_lives_in_session_dir(self) -> None:
        manifest = PersistenceManifest.empty()
        shm_dir = tempfile.mkdtemp(prefix="ownership_")
        store = RecordingObjectStore()
        arr = np.arange(1024, dtype=np.float32)
        _save(manifest, shm_dir, store, globals_dict={"arr": arr}, defs=["arr"])
        u = _unit(manifest, "arr")
        assert u.oob_range is not None and u.oob_range[1] > u.oob_range[0]
        assert u.owned_sids is None
        assert u.backend == "checkpoint"
        # skeleton next to the pool regions, not in Ray
        assert u.blob_ref == os.path.join(shm_dir, f"unit_{u.unit_id}.g{u.gen}.pkl")
        assert u.gen == 1
        assert os.path.exists(u.blob_ref)
        assert store.puts == []

    def test_self_contained_unit_is_ray(self) -> None:
        manifest = PersistenceManifest.empty()
        shm_dir = tempfile.mkdtemp(prefix="ownership_")
        store = RecordingObjectStore()
        _save(manifest, shm_dir, store,
              globals_dict={"config": {"lr": 0.1, "name": "x"}}, defs=["config"])
        u = _unit(manifest, "config")
        assert u.backend == "ray"
        assert u.oob_range is None and u.owned_sids is None
        assert len(store.puts) == 1
        blob, pin_keys = store.puts[0]
        assert pin_keys == [f"sess:su:unit:{u.unit_id}:g{u.gen}"]
        assert u.blob_ref == "blob_0"

    def test_torch_storage_unit_is_checkpoint(self) -> None:
        manifest = PersistenceManifest.empty()
        shm_dir = tempfile.mkdtemp(prefix="ownership_")
        store = RecordingObjectStore()
        w = torch.nn.Linear(4, 2)
        _save(manifest, shm_dir, store, globals_dict={"w": w}, defs=["w"])
        u = _unit(manifest, "w")
        assert u.backend == "checkpoint"
        assert u.owned_sids  # CPU tensors get SIDs too (checkpoint.py:325)

    def test_referencing_a_pool_unit_does_not_flip_the_referrer(self) -> None:
        """``trainer`` → ``model``: RootRef placeholder, no descent into the
        storages; trainer stays ray, model is checkpoint."""
        manifest = PersistenceManifest.empty()
        shm_dir = tempfile.mkdtemp(prefix="ownership_")
        store = RecordingObjectStore()
        model = torch.nn.Linear(4, 2)

        class Trainer:
            def __init__(self, m):
                self.model = m
                self.steps = 0

        trainer = Trainer(model)
        _save(manifest, shm_dir, store,
              globals_dict={"model": model, "trainer": trainer},
              defs=["model", "trainer"])
        m, t = _unit(manifest, "model"), _unit(manifest, "trainer")
        assert m.backend == "checkpoint"
        assert t.backend == "ray"
        assert any(isinstance(r, RootRef) and r.unit_id == m.unit_id for r in t.imports)
        # only the trainer skeleton went to the object store
        assert len(store.puts) == 1

    def test_unit_backend_helper_is_the_single_rule(self) -> None:
        class P:  # minimal pickler stand-in
            def __init__(self, sids, oob):
                self._encountered_sids = sids
                self._oob = oob

            def get_oob_range(self):
                return self._oob

        assert unit_backend(P(set(), None)) == "ray"
        assert unit_backend(P({3}, None)) == "checkpoint"
        assert unit_backend(P(set(), (0, 2))) == "checkpoint"
        assert unit_backend(P({3}, (0, 2))) == "checkpoint"


class TestRefsOnlyRepickle:
    def test_oob_only_ref_is_repickled_in_place_and_stays_checkpoint(self) -> None:
        """A refs-only unit without SIDs has no storage-level dirty tracking,
        so it is re-pickled on every save (in-place mutation is invisible).
        With the ownership rule it must still be re-pickled — it is
        checkpoint-backend now — and stay in the session dir."""
        manifest = PersistenceManifest.empty()
        shm_dir = tempfile.mkdtemp(prefix="ownership_")
        store = RecordingObjectStore()
        arr = np.zeros(256, dtype=np.float32)
        _save(manifest, shm_dir, store, globals_dict={"arr": arr}, defs=["arr"])
        u = _unit(manifest, "arr")
        # Sentinel: if the re-pickle path is skipped, this stays.
        with open(u.blob_ref, "wb") as f:
            f.write(b"STALE")

        arr[:] = 7.0  # in-place mutation, no rebind
        _save(manifest, shm_dir, store, globals_dict={"arr": arr},
              defs=[], refs=["arr"])
        u2 = _unit(manifest, "arr")
        assert u2.unit_id == u.unit_id            # same unit, re-pickled
        assert u2.backend == "checkpoint"
        assert u2.blob_ref == u.blob_ref
        assert u2.oob_range is not None
        assert store.puts == []                   # never went near Ray
        assert open(u2.blob_ref, "rb").read() != b"STALE"   # skeleton rewritten

    def test_ray_ref_that_gains_oob_moves_to_checkpoint(self) -> None:
        manifest = PersistenceManifest.empty()
        shm_dir = tempfile.mkdtemp(prefix="ownership_")
        store = RecordingObjectStore()
        holder: dict = {"n": 1}
        _save(manifest, shm_dir, store, globals_dict={"holder": holder}, defs=["holder"])
        u = _unit(manifest, "holder")
        assert u.backend == "ray" and len(store.puts) == 1

        holder["data"] = np.ones(128, dtype=np.float32)   # in-place: now owns OOB bytes
        _save(manifest, shm_dir, store, globals_dict={"holder": holder},
              defs=[], refs=["holder"])
        u2 = _unit(manifest, "holder")
        assert u2.unit_id == u.unit_id
        assert u2.backend == "checkpoint"
        assert u2.oob_range is not None
        assert u2.blob_ref == os.path.join(shm_dir, f"unit_{u.unit_id}.g{u2.gen}.pkl")
        assert u2.gen == 2   # re-pickle ran as the next generation
        assert os.path.exists(u2.blob_ref)
        assert len(store.puts) == 1               # no second ray put

    def test_ray_ref_without_oob_is_repickled_to_ray(self) -> None:
        manifest = PersistenceManifest.empty()
        shm_dir = tempfile.mkdtemp(prefix="ownership_")
        store = RecordingObjectStore()
        holder: dict = {"n": 1}
        _save(manifest, shm_dir, store, globals_dict={"holder": holder}, defs=["holder"])
        holder["n"] = 2
        _save(manifest, shm_dir, store, globals_dict={"holder": holder},
              defs=[], refs=["holder"])
        u = _unit(manifest, "holder")
        assert u.backend == "ray"
        assert len(store.puts) == 2               # re-pickled → second put
        assert store.puts[1][1] == [f"sess:su:unit:{u.unit_id}:g2"]


class TestStoreBlobContract:
    def test_two_homes_and_no_async_knob(self) -> None:
        sig = inspect.signature(_store_blob)
        assert "commit_client" not in sig.parameters
        shm_dir = tempfile.mkdtemp(prefix="ownership_")
        store = RecordingObjectStore()
        ref = _store_blob(7, b"abc", "checkpoint", shm_dir, store, "sess", [], 3)
        assert ref == os.path.join(shm_dir, "unit_7.g3.pkl") and open(ref, "rb").read() == b"abc"
        assert store.puts == []
        ref = _store_blob(8, b"xyz", "ray", shm_dir, store, "sess", [], 3)
        assert ref == "blob_0" and store.puts == [(b"xyz", ["sess:su:unit:8:g3"])]

    def test_save_semantic_units_has_no_commit_client(self) -> None:
        assert "commit_client" not in inspect.signature(save_semantic_units).parameters
