# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
from __future__ import annotations

from pathlib import Path

import pytest

fakeredis = pytest.importorskip("fakeredis")

from looseleaf_backend.checkpoint import restore_semantic_units
from looseleaf_backend.manifest import PersistenceManifest, RootRef
from looseleaf_backend.unit_graph import save_semantic_units


class InMemoryTestObjectStore:
    """In-memory object store for deterministic cross-worker tests."""

    def __init__(self) -> None:
        self._store: dict[str, bytes] = {}
        self._counter = 0

    def put(self, blob: bytes, pin_keys=None) -> str:
        key = f"test_blob_{self._counter}"
        self._counter += 1
        self._store[key] = blob
        return key

    def get(self, blob_ref: str, pin_key=None) -> bytes:
        return self._store[blob_ref]


@pytest.fixture()
def redis_client():
    return fakeredis.FakeRedis()


@pytest.fixture()
def object_store() -> InMemoryTestObjectStore:
    return InMemoryTestObjectStore()


def _save_units(
    manifest: PersistenceManifest,
    *,
    globals_dict: dict[str, object],
    defs: list[str],
    refs: list[str],
    shm_dir: str,
    object_store: InMemoryTestObjectStore,
) -> None:
    result = save_semantic_units(
        globals_dict=globals_dict,
        defs=defs,
        refs=refs,
        manifest=manifest,
        shm_dir=shm_dir,
        object_store=object_store,
    )
    assert result is not None
    for entry in result.saved_units.values():
        manifest.upsert_unit(entry)


def test_gpu_worker_save_cpu_worker_restore(
    redis_client,
    object_store: InMemoryTestObjectStore,
    tmp_path: Path,
) -> None:
    config = {"lr": 0.01, "epochs": 10}
    tokenizer = {"vocab": list(range(100)), "name": "test-tok"}

    manifest = PersistenceManifest.empty()
    _save_units(
        manifest,
        globals_dict={"config": config, "tokenizer": tokenizer},
        defs=["config", "tokenizer"],
        refs=[],
        shm_dir=str(tmp_path / "worker_a"),
        object_store=object_store,
    )
    manifest.save_redis(redis_client, "test_session")

    restored_manifest = PersistenceManifest.load_redis(redis_client, "test_session")
    assert restored_manifest is not None
    assert restored_manifest.encoding_kind == "semantic_unit"

    restored = restore_semantic_units(
        restored_manifest,
        min_vars={"config"},
        shm_dir="",
        object_store=object_store,
    )
    assert restored.globals_dict["config"] == config
    assert "tokenizer" not in restored.globals_dict


def test_cross_worker_identity_via_root_ref(
    redis_client,
    object_store: InMemoryTestObjectStore,
    tmp_path: Path,
) -> None:
    data = {"values": [1, 2, 3]}

    class Trainer:
        def __init__(self, data_obj: dict[str, list[int]]) -> None:
            self.data = data_obj
            self.steps = 0

    trainer = Trainer(data)
    manifest = PersistenceManifest.empty()
    shm_dir = str(tmp_path / "worker_a")

    _save_units(
        manifest,
        globals_dict={"data": data},
        defs=["data"],
        refs=[],
        shm_dir=shm_dir,
        object_store=object_store,
    )
    _save_units(
        manifest,
        globals_dict={"data": data, "trainer": trainer},
        defs=["trainer"],
        refs=["data"],
        shm_dir=shm_dir,
        object_store=object_store,
    )
    manifest.save_redis(redis_client, "test_session")

    restored_manifest = PersistenceManifest.load_redis(redis_client, "test_session")
    assert restored_manifest is not None
    restored = restore_semantic_units(
        restored_manifest,
        min_vars={"trainer", "data"},
        shm_dir="",
        object_store=object_store,
    )
    assert restored.globals_dict["trainer"].data is restored.globals_dict["data"]


def test_cpu_worker_save_cpu_worker_restore(
    redis_client,
    object_store: InMemoryTestObjectStore,
    tmp_path: Path,
) -> None:
    config = {"lr": 0.01}
    dataset = {"samples": list(range(50))}

    manifest = PersistenceManifest.empty()
    _save_units(
        manifest,
        globals_dict={"config": config, "dataset": dataset},
        defs=["config", "dataset"],
        refs=[],
        shm_dir=str(tmp_path / "cpu_worker"),
        object_store=object_store,
    )
    manifest.save_redis(redis_client, "cpu_session")

    restored_manifest = PersistenceManifest.load_redis(redis_client, "cpu_session")
    assert restored_manifest is not None
    restored = restore_semantic_units(
        restored_manifest,
        min_vars={"config", "dataset"},
        shm_dir="",
        object_store=object_store,
    )
    assert restored.globals_dict["config"] == config
    assert restored.globals_dict["dataset"] == dataset


def test_cpu_worker_cross_cell_root_ref(
    redis_client,
    object_store: InMemoryTestObjectStore,
    tmp_path: Path,
) -> None:
    tokenizer = {"vocab": ["a", "b", "c"]}

    class Dataset:
        def __init__(self, tokenizer_obj: dict[str, list[str]]) -> None:
            self.tokenizer = tokenizer_obj
            self.data = [1, 2, 3]

    train_ds = Dataset(tokenizer)
    manifest = PersistenceManifest.empty()
    shm_dir = str(tmp_path / "cpu_cross_cell")

    _save_units(
        manifest,
        globals_dict={"tokenizer": tokenizer},
        defs=["tokenizer"],
        refs=[],
        shm_dir=shm_dir,
        object_store=object_store,
    )
    _save_units(
        manifest,
        globals_dict={"tokenizer": tokenizer, "train_ds": train_ds},
        defs=["train_ds"],
        refs=["tokenizer"],
        shm_dir=shm_dir,
        object_store=object_store,
    )

    train_ds_uid = manifest.root_to_unit.get("train_ds")
    assert train_ds_uid is not None
    train_ds_entry = manifest.units[train_ds_uid]
    root_refs = [ref for ref in train_ds_entry.imports if isinstance(ref, RootRef)]
    assert root_refs

    manifest.save_redis(redis_client, "cpu_cross_cell")
    restored_manifest = PersistenceManifest.load_redis(redis_client, "cpu_cross_cell")
    assert restored_manifest is not None
    restored = restore_semantic_units(
        restored_manifest,
        min_vars={"train_ds"},
        shm_dir="",
        object_store=object_store,
    )
    assert "tokenizer" in restored.globals_dict
    assert "train_ds" in restored.globals_dict
    assert (
        restored.globals_dict["train_ds"].tokenizer
        is restored.globals_dict["tokenizer"]
    )


def test_manifest_not_found(redis_client) -> None:
    assert PersistenceManifest.load_redis(redis_client, "nonexistent") is None


def test_selective_restore_skips_unrequested(
    redis_client,
    object_store: InMemoryTestObjectStore,
    tmp_path: Path,
) -> None:
    manifest = PersistenceManifest.empty()
    vars_data = {"a": [1], "b": [2], "c": [3]}

    _save_units(
        manifest,
        globals_dict=vars_data,
        defs=list(vars_data.keys()),
        refs=[],
        shm_dir=str(tmp_path / "selective"),
        object_store=object_store,
    )
    manifest.save_redis(redis_client, "selective")

    restored_manifest = PersistenceManifest.load_redis(redis_client, "selective")
    assert restored_manifest is not None
    restored = restore_semantic_units(
        restored_manifest,
        min_vars={"a", "c"},
        shm_dir="",
        object_store=object_store,
    )
    assert "a" in restored.globals_dict
    assert "c" in restored.globals_dict
    assert "b" not in restored.globals_dict
    assert restored.units_skipped == 1
