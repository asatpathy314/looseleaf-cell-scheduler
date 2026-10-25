"""Integration tests for ``_ArenaOwnerActor``'s pool_* RPCs (per-region).

Exercises the unwrapped ``_ArenaOwnerActor`` class directly (plain
Python, no Ray runtime) — same pattern as
``tests/_server/serverless/test_arena_actor.py``. The Ray decorator
only adds RPC marshaling; method bodies are what we cover here.

Pool is backed by a regular file under ``tmp_path`` so the test runs
anywhere. Hugetlbfs-only behaviors are covered separately by spike
scripts under ``scripts/serverless/spike/arena_pool/``.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterator

import pytest

from looseleaf_backend.arena_actor import (
    DEFAULT_POOL_SIZE_GIB,
    ENV_POOL_PATH,
    ENV_POOL_SIZE_GIB,
    OutOfPool,
    _ArenaOwnerActor,
)


MiB = 1 << 20
GiB = 1 << 30


# --- fixtures -----------------------------------------------------------


@pytest.fixture
def small_pool_path(tmp_path: Path) -> Path:
    return tmp_path / "pool.bin"


@pytest.fixture
def actor_with_pool(small_pool_path: Path) -> Iterator[_ArenaOwnerActor]:
    """Actor with a 64 MiB pool — fits a handful of test sessions."""
    a = _ArenaOwnerActor(
        host_id="test-host",
        fqdn="localhost",
        arena_base_dir=str(small_pool_path.parent / "arena_base"),
        session_base_dir=str(small_pool_path.parent / "sess_base"),
        pool_path=str(small_pool_path),
        pool_size_bytes=64 * MiB,
    )
    yield a
    try:
        if a._pool_mm is not None:
            a._pool_mm.close()
        if a._pool_fd != -1:
            os.close(a._pool_fd)
    except Exception:
        pass


# --- pool disabled (legacy path) ----------------------------------------


@pytest.fixture
def _force_no_pool_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Point LOOSELEAF_ARENA_POOL_PATH at a non-existent dir so the
    actor's init guard skips pool boot. Used by the "no pool" tests
    that must observe ``pool=None`` state regardless of whether the
    host machine has /mnt/hugepages mounted."""
    missing = tmp_path / "definitely-not-here" / "pool.bin"
    monkeypatch.setenv("LOOSELEAF_ARENA_POOL_PATH", str(missing))


def test_actor_with_no_pool_args_has_pool_disabled(
    tmp_path: Path, _force_no_pool_env: None,
):
    a = _ArenaOwnerActor(
        host_id="h1", fqdn="localhost",
        arena_base_dir=str(tmp_path / "arena"),
        session_base_dir=str(tmp_path / "sess"),
    )
    assert a.pool_info() == {"enabled": False}


def test_pool_alloc_region_raises_when_disabled(
    tmp_path: Path, _force_no_pool_env: None,
):
    a = _ArenaOwnerActor(
        host_id="h1", fqdn="localhost",
        arena_base_dir=str(tmp_path / "arena"),
        session_base_dir=str(tmp_path / "sess"),
    )
    with pytest.raises(RuntimeError, match="not initialized"):
        a.pool_alloc_region("s1", 1, 1 * MiB)


def test_pool_free_when_disabled_is_noop(
    tmp_path: Path, _force_no_pool_env: None,
):
    a = _ArenaOwnerActor(
        host_id="h1", fqdn="localhost",
        arena_base_dir=str(tmp_path / "arena"),
        session_base_dir=str(tmp_path / "sess"),
    )
    a.pool_free_region("s1", 1)         # must not raise
    a.pool_free_session("s1")           # must not raise


def test_pool_regions_when_disabled_is_empty(
    tmp_path: Path, _force_no_pool_env: None,
):
    a = _ArenaOwnerActor(
        host_id="h1", fqdn="localhost",
        arena_base_dir=str(tmp_path / "arena"),
        session_base_dir=str(tmp_path / "sess"),
    )
    assert a.pool_regions_for_session("never") == {}


# --- pool init via constructor ------------------------------------------


def test_actor_pool_init_from_constructor(actor_with_pool: _ArenaOwnerActor):
    info = actor_with_pool.pool_info()
    assert info["enabled"] is True
    assert info["pool_size"] == 64 * MiB
    assert info["in_use_bytes"] == 0
    assert info["n_sessions"] == 0
    assert info["n_regions"] == 0
    assert info["host_id"] == "test-host"


def test_pool_file_actually_created(
    actor_with_pool: _ArenaOwnerActor, small_pool_path: Path,
):
    assert small_pool_path.exists()
    assert small_pool_path.stat().st_size == 64 * MiB


# --- pool init from env -------------------------------------------------


def test_pool_init_from_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pool = tmp_path / "envpool.bin"
    monkeypatch.setenv(ENV_POOL_PATH, str(pool))
    monkeypatch.setenv(ENV_POOL_SIZE_GIB, "1")
    a = _ArenaOwnerActor(
        host_id="env-host", fqdn="localhost",
        arena_base_dir=str(tmp_path / "arena"),
        session_base_dir=str(tmp_path / "sess"),
    )
    try:
        info = a.pool_info()
        assert info["enabled"] is True
        assert info["pool_size"] == 1 * GiB
        assert info["pool_path"] == str(pool)
    finally:
        if a._pool_mm is not None:
            a._pool_mm.close()
        if a._pool_fd != -1:
            os.close(a._pool_fd)


def test_default_path_missing_means_no_pool(
    tmp_path: Path, _force_no_pool_env: None,
):
    """When the resolved pool path's parent dir doesn't exist (typical
    CI env without /mnt/hugepages), init is skipped silently so the
    actor remains usable for tests that don't touch pool RPCs."""
    a = _ArenaOwnerActor(
        host_id="h1", fqdn="localhost",
        arena_base_dir=str(tmp_path / "arena"),
        session_base_dir=str(tmp_path / "sess"),
    )
    assert a.pool_info() == {"enabled": False}


def test_env_invalid_size_raises(tmp_path: Path,
                                  monkeypatch: pytest.MonkeyPatch):
    # Use a tmp_path-rooted file so the parent-dir-exists check fires
    # and init is actually attempted; the bad size is what should raise.
    monkeypatch.setenv(ENV_POOL_PATH, str(tmp_path / "x.bin"))
    monkeypatch.setenv(ENV_POOL_SIZE_GIB, "not-a-number")
    with pytest.raises(ValueError, match="must be an integer"):
        _ArenaOwnerActor(
            host_id="h1", fqdn="localhost",
            arena_base_dir=str(tmp_path / "arena"),
            session_base_dir=str(tmp_path / "sess"),
        )


# --- alloc_region / free_region RPCs -------------------------------------


def test_pool_alloc_region_returns_tuple(actor_with_pool: _ArenaOwnerActor):
    res = actor_with_pool.pool_alloc_region("sess1", 100, 1 * MiB)
    assert isinstance(res, tuple)
    off, size = res
    assert isinstance(off, int)
    assert size == 1 * MiB
    assert off >= 0


def test_pool_alloc_region_offsets_inside_pool(
    actor_with_pool: _ArenaOwnerActor,
):
    pool_size = actor_with_pool.pool_info()["pool_size"]
    off, size = actor_with_pool.pool_alloc_region("sess1", 1, 4 * MiB)
    assert 0 <= off
    assert off + size <= pool_size


def test_pool_double_alloc_same_region_raises(
    actor_with_pool: _ArenaOwnerActor,
):
    actor_with_pool.pool_alloc_region("sess1", 100, 1 * MiB)
    with pytest.raises(ValueError, match="already allocated"):
        actor_with_pool.pool_alloc_region("sess1", 100, 1 * MiB)


def test_pool_free_region_releases_one(actor_with_pool: _ArenaOwnerActor):
    actor_with_pool.pool_alloc_region("sess1", 1, 4 * MiB)
    actor_with_pool.pool_alloc_region("sess1", 2, 4 * MiB)
    assert actor_with_pool.pool_info()["in_use_bytes"] == 8 * MiB

    actor_with_pool.pool_free_region("sess1", 1)
    info = actor_with_pool.pool_info()
    assert info["in_use_bytes"] == 4 * MiB
    assert info["n_regions"] == 1
    assert 2 in actor_with_pool.pool_regions_for_session("sess1")
    assert 1 not in actor_with_pool.pool_regions_for_session("sess1")


def test_pool_free_region_unknown_is_noop(actor_with_pool: _ArenaOwnerActor):
    actor_with_pool.pool_free_region("never", 1)        # session unknown
    actor_with_pool.pool_alloc_region("sess1", 1, 1 * MiB)
    actor_with_pool.pool_free_region("sess1", 999)       # region unknown


def test_pool_regions_for_session(actor_with_pool: _ArenaOwnerActor):
    actor_with_pool.pool_alloc_region("sess1", 100, 2 * MiB)
    actor_with_pool.pool_alloc_region("sess1", 200, 1 * MiB)
    regs = actor_with_pool.pool_regions_for_session("sess1")
    assert set(regs.keys()) == {100, 200}
    assert regs[100][1] == 2 * MiB
    assert regs[200][1] == 1 * MiB

    assert actor_with_pool.pool_regions_for_session("nope") == {}


def test_pool_alloc_after_free_works(actor_with_pool: _ArenaOwnerActor):
    actor_with_pool.pool_alloc_region("sess1", 1, 4 * MiB)
    actor_with_pool.pool_free_region("sess1", 1)
    res = actor_with_pool.pool_alloc_region("sess1", 1, 4 * MiB)
    assert res[1] == 4 * MiB


# --- free_session bulk --------------------------------------------------


def test_pool_free_session_bulk(actor_with_pool: _ArenaOwnerActor):
    for rid in range(8):
        actor_with_pool.pool_alloc_region("sess1", rid, 1 * MiB)
    info = actor_with_pool.pool_info()
    assert info["in_use_bytes"] == 8 * MiB
    assert info["n_regions"] == 8

    actor_with_pool.pool_free_session("sess1")
    info = actor_with_pool.pool_info()
    assert info["in_use_bytes"] == 0
    assert info["n_sessions"] == 0
    assert info["n_regions"] == 0


# --- session-end release wires through to pool ---------------------------


def test_release_frees_pool_session(actor_with_pool: _ArenaOwnerActor):
    """ARENA_POOL_DESIGN Phase 3 — session-end ``release(sid)`` must
    drop the session's dlmalloc regions, not just unlink files.

    Otherwise pool slices leak across sessions until OutOfPool. This
    test witnesses the bug-fix where Phase 3 initially shipped without
    wiring ``pool_free_session`` into ``release``.
    """
    # Mimic a real session's footprint: a GPU unit slice (positive
    # region_id) + an OOB slice (negative region_id) + a small
    # secondary unit.
    actor_with_pool.pool_alloc_region("sess1", 7, 4 * MiB)        # unit_id=7 GPU
    actor_with_pool.pool_alloc_region("sess1", -8, 2 * MiB)       # unit_id=7 OOB
    actor_with_pool.pool_alloc_region("sess1", 9, 1 * MiB)        # unit_id=9 GPU
    info = actor_with_pool.pool_info()
    assert info["in_use_bytes"] == 7 * MiB
    assert info["n_sessions"] == 1
    assert info["n_regions"] == 3

    # Trigger the session-end release (same RPC the fan-out
    # ``release_all_oob_hosts`` calls per host).
    result = actor_with_pool.release("sess1")
    assert result["ok"] is True

    # Pool should be fully drained.
    info = actor_with_pool.pool_info()
    assert info["in_use_bytes"] == 0, (
        f"pool leaked after release: in_use_bytes={info['in_use_bytes']}"
    )
    assert info["n_sessions"] == 0
    assert info["n_regions"] == 0


def test_release_unknown_session_is_noop(actor_with_pool: _ArenaOwnerActor):
    """``release(sid)`` for a session the pool never saw must not raise."""
    result = actor_with_pool.release("never-existed")
    assert result["ok"] is True
    info = actor_with_pool.pool_info()
    assert info["in_use_bytes"] == 0


def test_release_isolated_from_other_sessions(
    actor_with_pool: _ArenaOwnerActor,
):
    """Releasing one session must not touch another's pool regions."""
    actor_with_pool.pool_alloc_region("sess_a", 1, 4 * MiB)
    actor_with_pool.pool_alloc_region("sess_b", 1, 8 * MiB)
    assert actor_with_pool.pool_info()["in_use_bytes"] == 12 * MiB

    actor_with_pool.release("sess_a")
    info = actor_with_pool.pool_info()
    assert info["in_use_bytes"] == 8 * MiB
    assert info["n_sessions"] == 1
    # sess_b's region survives.
    assert 1 in actor_with_pool.pool_regions_for_session("sess_b")
    assert actor_with_pool.pool_regions_for_session("sess_a") == {}


def test_release_on_pool_disabled_actor_is_noop(
    tmp_path: Path, _force_no_pool_env: None,
):
    """When the actor was constructed without a pool (e.g. test mode):
    release should still unlink files and not crash on the pool branch."""
    a = _ArenaOwnerActor(
        host_id="h1", fqdn="localhost",
        arena_base_dir=str(tmp_path / "arena"),
        session_base_dir=str(tmp_path / "sess"),
    )
    assert a._pool is None     # pool disabled
    result = a.release("some-sid")
    assert result["ok"] is True   # no exception, ok flag set


def test_pool_free_session_unknown_is_noop(actor_with_pool: _ArenaOwnerActor):
    actor_with_pool.pool_free_session("never")  # must not raise


def test_pool_free_session_only_targets_one(actor_with_pool: _ArenaOwnerActor):
    for rid in range(3):
        actor_with_pool.pool_alloc_region("a", rid, 1 * MiB)
        actor_with_pool.pool_alloc_region("b", rid, 1 * MiB)
    info = actor_with_pool.pool_info()
    assert info["n_sessions"] == 2
    assert info["n_regions"] == 6

    actor_with_pool.pool_free_session("a")
    info = actor_with_pool.pool_info()
    assert info["n_sessions"] == 1
    assert info["n_regions"] == 3
    assert actor_with_pool.pool_regions_for_session("a") == {}
    assert len(actor_with_pool.pool_regions_for_session("b")) == 3


# --- multi-session ------------------------------------------------------


def test_pool_multi_session_accounting(actor_with_pool: _ArenaOwnerActor):
    actor_with_pool.pool_alloc_region("a", 1, 4 * MiB)
    actor_with_pool.pool_alloc_region("b", 1, 4 * MiB)
    actor_with_pool.pool_alloc_region("c", 1, 4 * MiB)
    info = actor_with_pool.pool_info()
    assert info["n_sessions"] == 3
    assert info["in_use_bytes"] == 12 * MiB

    actor_with_pool.pool_free_session("b")
    info = actor_with_pool.pool_info()
    assert info["n_sessions"] == 2
    assert info["in_use_bytes"] == 8 * MiB
    assert actor_with_pool.pool_regions_for_session("a") != {}
    assert actor_with_pool.pool_regions_for_session("c") != {}
    assert actor_with_pool.pool_regions_for_session("b") == {}


def test_pool_session_offsets_distinct(actor_with_pool: _ArenaOwnerActor):
    a = actor_with_pool.pool_alloc_region("a", 1, 1 * MiB)
    b = actor_with_pool.pool_alloc_region("b", 1, 1 * MiB)   # same rid
    assert a[0] != b[0]


def test_pool_negative_region_id_for_oob(actor_with_pool: _ArenaOwnerActor):
    """OOB buffers may use negative region_id to namespace away from SIDs."""
    sid_off, _ = actor_with_pool.pool_alloc_region("sess1", 42, 1 * MiB)
    oob_off, _ = actor_with_pool.pool_alloc_region("sess1", -1, 1 * MiB)
    assert sid_off != oob_off
    regs = actor_with_pool.pool_regions_for_session("sess1")
    assert set(regs.keys()) == {42, -1}


# --- OutOfPool ----------------------------------------------------------


def test_pool_alloc_raises_out_of_pool(actor_with_pool: _ArenaOwnerActor):
    actor_with_pool.pool_alloc_region("sess1", 1, 60 * MiB)
    with pytest.raises(OutOfPool):
        actor_with_pool.pool_alloc_region("sess2", 1, 60 * MiB)


def test_pool_state_unchanged_after_oom(actor_with_pool: _ArenaOwnerActor):
    actor_with_pool.pool_alloc_region("sess1", 1, 60 * MiB)
    before = actor_with_pool.pool_info()
    with pytest.raises(OutOfPool):
        actor_with_pool.pool_alloc_region("sess2", 1, 60 * MiB)
    after = actor_with_pool.pool_info()
    assert after["in_use_bytes"] == before["in_use_bytes"]
    assert after["n_sessions"] == before["n_sessions"]
    actor_with_pool.pool_free_session("sess1")
    actor_with_pool.pool_alloc_region("sess2", 1, 60 * MiB)


# Phase 5 dropped the legacy ``info(sid)`` RPC (reported per-file
# sizes for the deleted ``arena.bin`` / OOB / layout JSON files);
# ``pool_info()`` above is the Phase 5 replacement covering host-pool
# state.
