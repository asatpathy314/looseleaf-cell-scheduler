# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""Tests for MemoryMappedTable → OOB arena round-trip.

MemoryMappedTable's ``__getstate__`` normally returns ``{path, replays}`` and
keeps bytes on disk.  In serverless that path is worker-ephemeral, so
``UnitPickler.reducer_override`` force-materializes it through
``pa.Table.__reduce_ex__(5)`` → PickleBuffer → OOB arena.  On restore the
object comes back as an ``InMemoryTable`` backed by the arena mmap.

These tests build a real MemoryMappedTable (via ``Dataset.save_to_disk``
+ ``Dataset.load_from_disk``) so they exercise the actual HF code path,
not a mock.
"""
from __future__ import annotations

import ctypes
import io
import mmap
import os
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pa = pytest.importorskip("pyarrow")
pytest.importorskip("torch")
datasets = pytest.importorskip("datasets")

from datasets import Dataset  # noqa: E402
from datasets.table import (  # noqa: E402
    InMemoryTable,
    MemoryMappedTable,
)

from looseleaf_backend.arena_pool import ArenaPoolAllocator  # noqa: E402
from looseleaf_backend.checkpoint import (  # noqa: E402
    CheckpointUnpickler,
    SharedPicklerState,
    VariableStore,
    attach_pool_for_worker,
    flush_external_arenas_pool,
)
from looseleaf_backend.manifest import (  # noqa: E402
    PersistenceManifest,
    SemanticUnitEntry,
)
from looseleaf_backend.unit_pickler import pickle_semantic_unit  # noqa: E402

_POOL_SIZE = 32 * (1 << 20)  # 32 MiB — the 1000-row dataset is small


class _LocalActor:
    """Minimal ArenaOwnerActor stand-in — direct allocator methods."""

    def __init__(self, alloc: ArenaPoolAllocator) -> None:
        self._alloc = alloc

    def pool_regions_for_session(self, sid: str):
        return {
            rid: (s.offset, s.size)
            for rid, s in self._alloc.regions_for_session(sid).items()
        }

    def pool_alloc_region(self, sid: str, region_id: int, nbytes: int):
        s = self._alloc.alloc_region(sid, region_id, nbytes)
        return (s.offset, s.size)

    def pool_free_region(self, sid: str, region_id: int) -> None:
        self._alloc.free_region(sid, region_id)


@pytest.fixture()
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A VariableStore attached to a fresh host pool + a local actor. OOB is
    CPU bytes (memcpy, no pin/CUDA), so no prefault is needed."""
    monkeypatch.setenv(
        "LOOSELEAF_CHECKPOINT_ARENA_DIR", str(tmp_path / "arena"),
    )
    store = VariableStore(str(tmp_path / "base"))
    pool_path = tmp_path / "pool.bin"
    fd = os.open(str(pool_path), os.O_CREAT | os.O_RDWR, 0o600)
    os.ftruncate(fd, _POOL_SIZE)
    os.close(fd)
    assert attach_pool_for_worker(
        store, pool_path=str(pool_path), pool_size=_POOL_SIZE
    )
    fd2 = os.open(str(pool_path), os.O_RDWR)
    mm = mmap.mmap(
        fd2, _POOL_SIZE, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE,
    )
    addr = ctypes.addressof(ctypes.c_ubyte.from_buffer(mm))
    actor = _LocalActor(ArenaPoolAllocator(addr, _POOL_SIZE))
    yield store, actor
    try:
        mm.close()
    except BufferError:
        pass
    os.close(fd2)


@pytest.fixture()
def mmap_dataset(tmp_path: Path) -> Dataset:
    """Create a real MemoryMappedTable-backed Dataset on disk."""
    ds_dir = tmp_path / "hf_ds"
    Dataset.from_dict(
        {"x": list(range(1000)), "y": ["item_" + str(i) for i in range(1000)]}
    ).save_to_disk(str(ds_dir))
    ds = Dataset.load_from_disk(str(ds_dir))
    # Sanity: HF indeed handed us a MemoryMappedTable.
    assert isinstance(ds._data, MemoryMappedTable), (
        f"expected MemoryMappedTable, got {type(ds._data).__name__}"
    )
    return ds


class TestMemoryMappedTable:
    def test_reducer_override_force_materializes(
        self,
        env,
        mmap_dataset: Dataset,
    ) -> None:
        """Without reducer_override HF would pickle {path, replays} and
        buffer_callback would see nothing (OOB empty).  Our override forces
        the pa.Table through → PickleBuffers captured."""
        store, _actor = env
        session_id = "mmt_capture"
        shm = store.shm_dir(session_id)
        shared = SharedPicklerState(prev_key_to_sid={})

        blob, pickler = pickle_semantic_unit(
            {"ds": mmap_dataset}, shm, shared_state=shared,
        )

        # Blob carries metadata only (schema, replay list, Dataset wrapper),
        # not the 1000 rows of data.
        assert len(blob) < 8 * 1024
        # PickleBuffers from the underlying pa.Table's columns.
        assert len(shared.deferred_oob) > 0
        assert pickler.get_oob_range() is not None

    def test_round_trip_becomes_inmem(
        self,
        env,
        mmap_dataset: Dataset,
    ) -> None:
        """Round-trip the Dataset: MMT on save → InMemoryTable on restore.
        Data bytes preserved, HF Dataset API works unchanged. Exercised on the
        production host-pool OOB path (flush_external_arenas_pool)."""
        store, actor = env
        session_id = "mmt_round_trip"
        shm = store.shm_dir(session_id)
        shared = SharedPicklerState(prev_key_to_sid={})

        blob, pickler = pickle_semantic_unit(
            {"ds": mmap_dataset}, shm, shared_state=shared,
        )
        rng = pickler.get_oob_range()
        assert rng is not None

        uid = 0
        entry = SemanticUnitEntry(
            unit_id=uid, root_names=["ds"], backend="checkpoint", oob_range=rng,
        )
        manifest = PersistenceManifest.empty()
        manifest.upsert_unit(entry)
        flush_external_arenas_pool(
            session_id, store, shared, {uid: entry}, manifest,
            actor, host_id="local",
        )

        # OOB bytes now live in the unit's pool slice (region -uid-1).
        oob_off, _ = actor.pool_regions_for_session(session_id)[-uid - 1]
        s, e = rng
        pool_mv = memoryview(store._pool_mm)
        try:
            bufs = []
            for buf_idx in range(s, e):
                o, n = entry.oob_layout[buf_idx]
                bufs.append(pool_mv[oob_off + o:oob_off + o + n])
            up = CheckpointUnpickler(
                io.BytesIO(blob), {}, shm, "cpu", oob_buffers=bufs,
            )
            restored = up.load()
            restored_ds: Dataset = restored["ds"]

            # Class was promoted MMT → InMemoryTable (user-invisible).
            assert isinstance(restored_ds._data, InMemoryTable), (
                f"expected InMemoryTable, got {type(restored_ds._data).__name__}"
            )
            # Data preserved.
            assert restored_ds.num_rows == mmap_dataset.num_rows
            assert restored_ds.column_names == mmap_dataset.column_names
            assert restored_ds.to_pandas().equals(mmap_dataset.to_pandas())
        finally:
            restored = None
            restored_ds = None
            bufs = None
            up = None
            pool_mv = None
            import gc
            gc.collect()
