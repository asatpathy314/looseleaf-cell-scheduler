# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""Unit tests for the OOB (PEP 574) arena path.

Covers the four building blocks introduced for the unified
buffer_callback + oob_arena pipeline:

- ``UnitPickler`` buffer_callback capture (numpy + pyarrow)
- per-unit ``get_oob_range()`` slicing a shared queue
- ``VariableStore.oob_arena_write`` + layout round-trip
- zero-copy restore via ``pickle.Unpickler(buffers=...)`` against mmap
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
pytest.importorskip("torch")  # checkpoint.py imports torch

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

_POOL_SIZE = 32 * (1 << 20)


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


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #


@pytest.fixture()
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> VariableStore:
    monkeypatch.setenv(
        "LOOSELEAF_CHECKPOINT_ARENA_DIR", str(tmp_path / "arena"),
    )
    return VariableStore(str(tmp_path / "base"))


@pytest.fixture()
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """VariableStore attached to a fresh host pool + a local actor, for the
    OOB pool round-trip. OOB is CPU bytes (memcpy), so no prefault needed."""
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
def session_id() -> str:
    return "sess_oob_test"


# --------------------------------------------------------------------------- #
# Capture semantics
# --------------------------------------------------------------------------- #


class TestBufferCallbackCapture:
    def test_captures_pyarrow_table(self, store: VariableStore, session_id: str) -> None:
        shm = store.shm_dir(session_id)
        shared = SharedPicklerState(prev_key_to_sid={})
        t = pa.table(
            {"a": np.arange(250_000, dtype=np.int64),
             "b": np.arange(250_000, dtype=np.float64)},
        )
        blob, pickler = pickle_semantic_unit(
            {"tbl": t}, shm, shared_state=shared,
        )
        # Inband blob is just metadata + OOB placeholders.
        assert len(blob) < 4 * 1024, f"blob unexpectedly large: {len(blob)}"
        # Two columns, each a single pa.Buffer (no nulls, no offsets).
        assert len(shared.deferred_oob) == 2
        # Per-unit range covers both buffers.
        assert pickler.get_oob_range() == (0, 2)

    def test_captures_numpy_via_pep574(
        self, store: VariableStore, session_id: str,
    ) -> None:
        """numpy should no longer be intercepted in persistent_id — it flows
        through __reduce_ex__(5) → PickleBuffer → buffer_callback → OOB."""
        shm = store.shm_dir(session_id)
        shared = SharedPicklerState(prev_key_to_sid={})
        arr = np.arange(100_000, dtype=np.int64)  # 800 KB

        blob, pickler = pickle_semantic_unit(
            {"arr": arr}, shm, shared_state=shared,
        )
        assert len(blob) < 4 * 1024, (
            "numpy data should not be inlined in the blob"
        )
        assert len(shared.deferred_oob) == 1

    def test_no_arena_inlines_buffers(
        self, store: VariableStore,
    ) -> None:
        """shm_dir="" signals ray/CPU path without a local arena; the
        callback returns True so buffers are inlined back into the blob
        (ray.put(blob) stays self-contained)."""
        shared = SharedPicklerState(prev_key_to_sid={})
        arr = np.arange(100_000, dtype=np.int64)

        blob, pickler = pickle_semantic_unit(
            {"arr": arr}, "", shared_state=shared,
        )
        # Blob should contain the full data.
        assert len(blob) > 700_000
        assert len(shared.deferred_oob) == 0
        assert pickler.get_oob_range() is None


# --------------------------------------------------------------------------- #
# Per-unit range
# --------------------------------------------------------------------------- #


class TestPerUnitRange:
    def test_two_units_share_state_disjoint_ranges(
        self, store: VariableStore, session_id: str,
    ) -> None:
        """Two units picking the same SharedPicklerState should each claim
        a disjoint half-open range into the shared OOB queue."""
        shm = store.shm_dir(session_id)
        shared = SharedPicklerState(prev_key_to_sid={})

        a = np.arange(50_000, dtype=np.int64)
        _, p1 = pickle_semantic_unit({"a": a}, shm, shared_state=shared)
        r1 = p1.get_oob_range()
        assert r1 == (0, 1)

        b = pa.table({"x": np.arange(50_000, dtype=np.int64)})
        _, p2 = pickle_semantic_unit({"b": b}, shm, shared_state=shared)
        r2 = p2.get_oob_range()
        assert r2 == (1, 2)

        # Shared queue has both contributions in save order.
        assert len(shared.deferred_oob) == 2


class TestOobArenaRestore:
    def test_zero_copy_restore_of_pa_table(
        self, env, session_id: str,
    ) -> None:
        """Full save → pool OOB flush → memoryview → loads(buffers=) round-trip.

        Verifies (on the production host-pool OOB path):
        - restored pa.Table equals the original
        - restored buffer addresses point *into* the unit's pool OOB slice
          (i.e. zero-copy, not a heap copy)
        """
        store, actor = env
        shm = store.shm_dir(session_id)
        shared = SharedPicklerState(prev_key_to_sid={})
        t_orig = pa.table(
            {"a": np.arange(20_000, dtype=np.int64),
             "b": np.arange(20_000, dtype=np.float64)},
        )
        blob, pickler = pickle_semantic_unit(
            {"tbl": t_orig}, shm, shared_state=shared,
        )
        rng = pickler.get_oob_range()
        assert rng is not None

        uid = 0
        entry = SemanticUnitEntry(
            unit_id=uid, root_names=["tbl"], backend="checkpoint", oob_range=rng,
        )
        manifest = PersistenceManifest.empty()
        manifest.upsert_unit(entry)
        flush_external_arenas_pool(
            session_id, store, shared, {uid: entry}, manifest,
            actor, host_id="local",
        )

        oob_off, oob_sz = actor.pool_regions_for_session(session_id)[-uid - 1]
        start, end = rng
        pool_mv = memoryview(store._pool_mm)
        try:
            buffers = []
            for buf_idx in range(start, end):
                o, n = entry.oob_layout[buf_idx]
                buffers.append(pool_mv[oob_off + o:oob_off + o + n])

            up = CheckpointUnpickler(
                io.BytesIO(blob), {}, shm, "cpu",
                oob_buffers=buffers,
            )
            restored = up.load()
            t_rest = restored["tbl"]
            assert t_orig.equals(t_rest)

            # All column buffers should address into the unit's pool OOB slice.
            slice_base = store._pool_addr + oob_off
            slice_end = slice_base + oob_sz
            for col in t_rest.columns:
                for chunk in col.chunks:
                    for buf in chunk.buffers():
                        if buf is None:
                            continue
                        assert slice_base <= buf.address < slice_end, (
                            "restored buffer is not inside the pool OOB slice "
                            f"(addr={buf.address:x}, slice={slice_base:x}..{slice_end:x})"
                        )
        finally:
            # Release all references before closing mmap (BufferError otherwise).
            restored = None
            t_rest = None
            buffers = None
            up = None
            pool_mv = None
            import gc
            gc.collect()


class TestMonotonicBufIdxAcrossSaves:
    """Fix 3: buf_idx must be session-globally unique, not per-save-queue
    position. Without monotonic idx, a remote host's tracker cached
    ``{sid, buf_idx} → local_offset`` could serve stale bytes after the
    writer does a second save that reuses the same buf_idx for different
    data.
    """

    def test_second_save_uses_disjoint_idxs(
        self, store: VariableStore, session_id: str,
    ) -> None:
        shm = store.shm_dir(session_id)
        # Simulate hydration from a manifest that already recorded some idxs.
        shared_a = SharedPicklerState(prev_key_to_sid={}, next_oob_idx=0)
        _, p_a = pickle_semantic_unit(
            {"arr": np.arange(1_000, dtype=np.int64)},
            shm, shared_state=shared_a,
        )
        rng_a = p_a.get_oob_range()
        assert rng_a == (0, 1)

        # Second save hydrates from manifest.next_oob_idx (= shared_a.next_oob_idx).
        shared_b = SharedPicklerState(
            prev_key_to_sid={}, next_oob_idx=shared_a.next_oob_idx,
        )
        _, p_b = pickle_semantic_unit(
            {"arr2": np.arange(2_000, dtype=np.int64)},
            shm, shared_state=shared_b,
        )
        rng_b = p_b.get_oob_range()
        # Second save's buf_idxs must not overlap first save's range.
        assert rng_b[0] >= rng_a[1], (
            f"idx collision: save A emitted {rng_a}, save B emitted {rng_b}"
        )

class TestOobHostInManifest:
    """Fix 2: ``SemanticUnitEntry.oob_host`` records the host that wrote
    each unit's OOB so the dispatcher can dispatch pulls to the right
    writer (supports CPU worker writing OOB + GPU worker reading).
    """

    def test_save_sets_oob_host_from_kwarg(self, env, monkeypatch) -> None:
        """The pool OOB flush records host_id into each saved unit's oob_host
        field when the unit emitted any OOB buffers (drives the dispatcher's
        cross-host pull to the writing host)."""
        from looseleaf_backend.unit_graph import save_semantic_units
        store, actor = env
        # Ensure the kwarg wins over env. monkeypatch (not a raw
        # os.environ write): a leaked empty HOST_ID now hard-fails every
        # later save in the session (silent fallbacks deleted, 0.5).
        monkeypatch.setenv("LOOSELEAF_HOST_ID", "env-should-lose")
        sid = "sess-oobhost"
        shm = store.shm_dir(sid)
        manifest = PersistenceManifest.empty()
        _arr = np.arange(1_000, dtype=np.int64)
        result = save_semantic_units(
            globals_dict={"arr": _arr},
            defs=["arr"], refs=[],
            manifest=manifest,
            shm_dir=shm,
            host_id="cpu-c",
        )
        assert result is not None
        flush_external_arenas_pool(
            sid, store, result.shared_state, result.saved_units, manifest,
            actor, host_id="cpu-c",
        )
        for uid, entry in result.saved_units.items():
            if entry.oob_range is not None:
                assert entry.oob_host == "cpu-c"

    def test_manifest_roundtrips_oob_host(self) -> None:
        """JSON round-trip preserves oob_host."""
        from looseleaf_backend.manifest import (
            PersistenceManifest, SemanticUnitEntry,
        )
        m = PersistenceManifest.empty()
        m.units[42] = SemanticUnitEntry(
            unit_id=42, root_names=["x"], backend="checkpoint",
            oob_range=(0, 3), oob_host="gpu-a",
        )
        blob = m.to_json()
        m2 = PersistenceManifest.from_json(blob)
        assert m2.units[42].oob_host == "gpu-a"
        assert m2.units[42].oob_range == (0, 3)

    def test_session_dir_env_aligns_store_and_actor(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Fix Issue 3: VariableStore and ArenaOwnerActor must resolve
        the same session_base path when operator sets
        LOOSELEAF_CHECKPOINT_SESSION_DIR. Before Fix Issue 3, CPU worker
        honored a separate LOOSELEAF_CPU_CHECKPOINT_DIR env while the
        actor hardcoded /dev/shm/looseleaf_ckpt, creating a silent
        path-mismatch and failed pulls."""
        from looseleaf_backend.checkpoint import VariableStore
        from looseleaf_backend.arena_actor import (
            _default_session_base,
        )
        custom = str(tmp_path / "custom_sess")
        monkeypatch.setenv("LOOSELEAF_CHECKPOINT_SESSION_DIR", custom)
        # Default-constructed store picks up the env.
        store = VariableStore()
        assert store._base == custom
        # The actor's _default_session_base helper also honors it.
        assert _default_session_base() == custom

    def test_next_oob_idx_survives_empty_units_roundtrip(self) -> None:
        """Regression: next_oob_idx must round-trip even when the
        manifest has no units. Otherwise a snapshot taken between root
        deletions and the next save resets the counter to 0, causing
        buf_idx collisions with remote tracker caches (Fix 3 invariant).
        """
        from looseleaf_backend.manifest import PersistenceManifest
        m = PersistenceManifest.empty()
        m.next_oob_idx = 7
        m2 = PersistenceManifest.from_json(m.to_json())
        assert m2.next_oob_idx == 7
        # Same guarantee via save/load path.
        import tempfile, os
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False,
        ) as f:
            path = f.name
        try:
            m.save(path)
            m3 = PersistenceManifest.load(path)
            assert m3.next_oob_idx == 7
        finally:
            os.unlink(path)

