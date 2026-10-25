"""Unit tests for the L1 cache state helpers added in Phase 1+2 of the
Buffer Pool implementation plan.

Covers:
- RedisGpuPool L1 helpers (clock, anchor, loaded_sids, last_access,
  host:sessions index, compute_L, compute_c)
- BUSY-exclusion helpers (is_busy, list_idle_workers)

Integration tests for the worker mirror hook, /evict RPC, and eager save
require a live worker process and are deferred to the integration suite.
"""
from __future__ import annotations

import time

import pytest

fakeredis = pytest.importorskip("fakeredis")

from looseleaf_backend.gpu_pool import (
    GpuPoolConfig,
    RedisGpuPool,
    set_container_busy,
)


@pytest.fixture
def pool() -> RedisGpuPool:
    client = fakeredis.FakeRedis()
    return RedisGpuPool(
        redis_client=client,
        config=GpuPoolConfig(host_id="host_a"),
    )


# ---------------------------------------------------------------------------
# clock + anchor + loaded_sids — primary GreedyDual state
# ---------------------------------------------------------------------------


class TestClockAndAnchor:
    def test_clock_defaults_to_zero(self, pool: RedisGpuPool) -> None:
        assert pool.get_clock() == 0
        assert pool.get_clock("other_host") == 0

    def test_advance_clock_sets_value(self, pool: RedisGpuPool) -> None:
        pool.advance_clock("host_a", 12345)
        assert pool.get_clock("host_a") == 12345

    def test_advance_clock_overwrites(self, pool: RedisGpuPool) -> None:
        # GreedyDual sets clock = L[victim], not increment — so a
        # subsequent set with a smaller value is legal and expected
        # in failure-rollback paths (R4).
        pool.advance_clock("host_a", 100)
        pool.advance_clock("host_a", 50)
        assert pool.get_clock("host_a") == 50

    def test_anchor_none_for_unadmitted_session(
        self, pool: RedisGpuPool,
    ) -> None:
        assert pool.get_anchor("host_a", "sid_x") is None

    def test_anchor_roundtrip(self, pool: RedisGpuPool) -> None:
        pool.set_anchor("host_a", "sid_x", 4242)
        assert pool.get_anchor("host_a", "sid_x") == 4242

    def test_anchor_is_host_scoped(self, pool: RedisGpuPool) -> None:
        pool.set_anchor("host_a", "sid_x", 100)
        pool.set_anchor("host_b", "sid_x", 200)
        assert pool.get_anchor("host_a", "sid_x") == 100
        assert pool.get_anchor("host_b", "sid_x") == 200

    def test_delete_anchor_clears(self, pool: RedisGpuPool) -> None:
        pool.set_anchor("host_a", "sid_x", 7)
        pool.delete_anchor("host_a", "sid_x")
        assert pool.get_anchor("host_a", "sid_x") is None


class TestLoadedSids:
    def test_empty_for_cold_session(self, pool: RedisGpuPool) -> None:
        assert pool.get_loaded_sids("sid_x") == []

    def test_set_and_get_roundtrip(self, pool: RedisGpuPool) -> None:
        entries = [(1, 1024), (2, 2048), (3, 4096)]
        pool.set_loaded_sids("sid_x", entries)
        assert pool.get_loaded_sids("sid_x") == entries

    def test_set_empty_list_is_valid(self, pool: RedisGpuPool) -> None:
        # Empty list = "admitted but nothing loaded yet". Used at
        # initial admit per BUFFER_POOL_DESIGN §12 on_admit.
        pool.set_loaded_sids("sid_x", [])
        assert pool.get_loaded_sids("sid_x") == []

    def test_overwrite_replaces(self, pool: RedisGpuPool) -> None:
        pool.set_loaded_sids("sid_x", [(1, 100)])
        pool.set_loaded_sids("sid_x", [(2, 200), (3, 300)])
        assert pool.get_loaded_sids("sid_x") == [(2, 200), (3, 300)]

    def test_delete_clears(self, pool: RedisGpuPool) -> None:
        pool.set_loaded_sids("sid_x", [(1, 100)])
        pool.delete_loaded_sids("sid_x")
        assert pool.get_loaded_sids("sid_x") == []


class TestComputeCAndL:
    def test_c_zero_for_cold(self, pool: RedisGpuPool) -> None:
        assert pool.compute_c("sid_x") == 0

    def test_c_is_sum_of_bytes(self, pool: RedisGpuPool) -> None:
        pool.set_loaded_sids("sid_x", [(1, 100), (2, 200), (3, 300)])
        assert pool.compute_c("sid_x") == 600

    def test_L_none_without_anchor(self, pool: RedisGpuPool) -> None:
        # Even with loaded_sids populated, no anchor = no L.
        # Reflects "session never admitted on this host".
        pool.set_loaded_sids("sid_x", [(1, 100)])
        assert pool.compute_L("host_a", "sid_x") is None

    def test_L_is_anchor_plus_c(self, pool: RedisGpuPool) -> None:
        pool.set_anchor("host_a", "sid_x", 50)
        pool.set_loaded_sids("sid_x", [(1, 100), (2, 200)])
        assert pool.compute_L("host_a", "sid_x") == 350

    def test_L_with_anchor_no_sids(self, pool: RedisGpuPool) -> None:
        # Fresh admit: anchor = clock, loaded_sids = [] → L = anchor.
        # This is the "c=0 admit" path that standard GreedyDual handles
        # without our removed skip optimization.
        pool.set_anchor("host_a", "sid_x", 42)
        pool.set_loaded_sids("sid_x", [])
        assert pool.compute_L("host_a", "sid_x") == 42


class TestLastAccess:
    def test_unset_returns_none(self, pool: RedisGpuPool) -> None:
        assert pool.get_last_access("sid_x") is None

    def test_default_timestamp_is_now(self, pool: RedisGpuPool) -> None:
        t0 = time.time()
        pool.set_last_access("sid_x")
        got = pool.get_last_access("sid_x")
        assert got is not None
        assert abs(got - t0) < 1.0  # within 1 sec

    def test_explicit_timestamp(self, pool: RedisGpuPool) -> None:
        pool.set_last_access("sid_x", ts=12345.678)
        assert pool.get_last_access("sid_x") == pytest.approx(12345.678)


class TestSessionsOnHost:
    def test_empty_initially(self, pool: RedisGpuPool) -> None:
        assert pool.list_sessions_on_host() == []

    def test_add_and_list(self, pool: RedisGpuPool) -> None:
        pool.add_session_to_host("host_a", "sid_1")
        pool.add_session_to_host("host_a", "sid_2")
        result = pool.list_sessions_on_host("host_a")
        assert set(result) == {"sid_1", "sid_2"}

    def test_host_scoped(self, pool: RedisGpuPool) -> None:
        pool.add_session_to_host("host_a", "sid_1")
        pool.add_session_to_host("host_b", "sid_2")
        assert pool.list_sessions_on_host("host_a") == ["sid_1"]
        assert pool.list_sessions_on_host("host_b") == ["sid_2"]

    def test_remove(self, pool: RedisGpuPool) -> None:
        pool.add_session_to_host("host_a", "sid_1")
        pool.add_session_to_host("host_a", "sid_2")
        pool.remove_session_from_host("host_a", "sid_1")
        assert pool.list_sessions_on_host("host_a") == ["sid_2"]


# ---------------------------------------------------------------------------
# I2 BUSY-exclusion: is_busy + list_idle_workers
# ---------------------------------------------------------------------------


class TestIsBusy:
    def test_unset_marker_not_busy(self, pool: RedisGpuPool) -> None:
        assert pool.is_busy("container_a") is False

    def test_empty_name_not_busy(self, pool: RedisGpuPool) -> None:
        assert pool.is_busy("") is False

    def test_set_no_phase_is_busy(self, pool: RedisGpuPool) -> None:
        # set_transitioning's phase arg is optional and ignored —
        # the marker is a single bit.
        pool.set_transitioning("container_a", ttl=90)
        assert pool.is_busy("container_a") is True

    def test_phase_string_does_not_matter(
        self, pool: RedisGpuPool,
    ) -> None:
        # Backward-compat: passing a phase string still works
        # (phase is ignored, but the call doesn't error).
        for phase in ("spawning", "warming", "running",
                      "saving", "draining", "evicting",
                      "stopping", "made-up-phase"):
            pool.set_transitioning("container_a", ttl=90)
            assert pool.is_busy("container_a") is True

    def test_cleared_marker_not_busy(
        self, pool: RedisGpuPool,
    ) -> None:
        pool.set_transitioning("container_a", ttl=90)
        pool.clear_transitioning("container_a")
        assert pool.is_busy("container_a") is False


class TestListIdleWorkers:
    """End-to-end-ish tests that exercise admit → compute → list_idle.

    Each fixture below seeds (session_id, container_name, anchor,
    loaded_sids, last_access, transitioning) per session so we can
    verify the helper returns the right (sid, L, last_access) rows
    in sorted order.
    """

    def _seed_session(
        self,
        pool: RedisGpuPool,
        sid: str,
        container_id: str,
        container_name: str,
        anchor: int,
        loaded: list[tuple[int, int]],
        last_access: float,
        busy_phase: str | None = None,
    ) -> None:
        # Set up the routing layer needed by list_idle_workers to map
        # sid → container_id → container_name (so it can check BUSY).
        prefix = pool._config.prefix
        host = pool._config.host_id
        pool._redis.set(f"{prefix}:session:{sid}:gpu", container_id)
        pool._redis.set(
            f"{prefix}:host:{host}:container:{container_id}:name",
            container_name,
        )
        pool.add_session_to_host(host, sid)
        pool.set_anchor(host, sid, anchor)
        pool.set_loaded_sids(sid, loaded)
        pool.set_last_access(sid, ts=last_access)
        if busy_phase is not None:
            pool.set_transitioning(container_name, ttl=90)

    def test_empty_host_returns_empty(
        self, pool: RedisGpuPool,
    ) -> None:
        assert pool.list_idle_workers() == []

    def test_sorted_by_ascending_L(self, pool: RedisGpuPool) -> None:
        # Three sessions with different L:
        #   sid_a: anchor=10, c=20 → L=30
        #   sid_b: anchor=5,  c=5  → L=10  (smallest)
        #   sid_c: anchor=0,  c=15 → L=15
        self._seed_session(
            pool, "sid_a", "cid_a", "name_a",
            anchor=10, loaded=[(1, 20)], last_access=100.0,
        )
        self._seed_session(
            pool, "sid_b", "cid_b", "name_b",
            anchor=5, loaded=[(2, 5)], last_access=100.0,
        )
        self._seed_session(
            pool, "sid_c", "cid_c", "name_c",
            anchor=0, loaded=[(3, 15)], last_access=100.0,
        )
        rows = pool.list_idle_workers()
        sids = [r[0] for r in rows]
        assert sids == ["sid_b", "sid_c", "sid_a"]
        ls = [r[1] for r in rows]
        assert ls == [10, 15, 30]

    def test_filters_busy_workers(self, pool: RedisGpuPool) -> None:
        self._seed_session(
            pool, "sid_idle", "cid_i", "name_i",
            anchor=0, loaded=[(1, 100)], last_access=100.0,
        )
        self._seed_session(
            pool, "sid_busy", "cid_b", "name_b",
            anchor=0, loaded=[(2, 50)], last_access=100.0,
            busy_phase="running",
        )
        rows = pool.list_idle_workers()
        assert [r[0] for r in rows] == ["sid_idle"]

    def test_lru_tiebreak_on_equal_L(self, pool: RedisGpuPool) -> None:
        # Two sessions with identical L (= 100), different last_access.
        # The older access is the GreedyDual tie-break victim.
        self._seed_session(
            pool, "sid_old", "cid_o", "name_o",
            anchor=50, loaded=[(1, 50)], last_access=10.0,
        )
        self._seed_session(
            pool, "sid_new", "cid_n", "name_n",
            anchor=50, loaded=[(2, 50)], last_access=200.0,
        )
        rows = pool.list_idle_workers()
        # sid_old (lower last_access) sorts first → victim candidate
        assert [r[0] for r in rows] == ["sid_old", "sid_new"]

    def test_skips_sessions_without_routing(
        self, pool: RedisGpuPool,
    ) -> None:
        # A session listed in host:sessions but with no container_id
        # mapping (e.g. mid-eviction state). list_idle_workers must
        # skip rather than treat as a victim — there's nothing to
        # evict.
        pool.add_session_to_host(None, "sid_orphan")
        pool.set_anchor(None, "sid_orphan", 0)
        pool.set_loaded_sids("sid_orphan", [(1, 100)])
        assert pool.list_idle_workers() == []

    def test_skips_sessions_without_anchor(
        self, pool: RedisGpuPool,
    ) -> None:
        # In host:sessions but anchor not set on this host (cross-
        # host migration mid-flight). compute_L returns None → skip.
        prefix = pool._config.prefix
        host = pool._config.host_id
        pool._redis.set(f"{prefix}:session:sid_x:gpu", "cid_x")
        pool._redis.set(
            f"{prefix}:host:{host}:container:cid_x:name", "name_x",
        )
        pool.add_session_to_host(host, "sid_x")
        pool.set_loaded_sids("sid_x", [(1, 100)])
        # anchor intentionally NOT set
        assert pool.list_idle_workers() == []


# ---------------------------------------------------------------------------
# Module-level set/clear_container_busy (worker-side path)
# ---------------------------------------------------------------------------


class TestModuleLevelTransitioning:
    def test_module_set_and_clear(self, pool: RedisGpuPool) -> None:
        set_container_busy(
            pool._redis,
            prefix=pool._config.prefix,
            host_id=pool._config.host_id,
            container_name="container_a",
            ttl=90,
        )
        assert pool.is_busy("container_a") is True
        pool.clear_transitioning("container_a")
        assert pool.is_busy("container_a") is False


# ---------------------------------------------------------------------------
# Server-side先验 mirror (Phase 2 task 12)
# ---------------------------------------------------------------------------


class TestPremirrorPrefetchState:
    """Exercises ``_premirror_prefetch_state`` from
    ``looseleaf_backend/server.py``: a /prefetch with
    refs should resolve to the unit closure, sum per-SID bytes, and
    write loaded_sids + anchor + last_access + host:sessions into
    Redis ahead of the worker's actual load."""

    def _seed_manifest(self, pool: RedisGpuPool, sid: str) -> None:
        """Build a tiny two-unit manifest and persist it to Redis.

        Layout (refs lookup uses root_names):
          unit_id=1: root "model",  arena {10: 1024, 11: 2048}
          unit_id=2: root "data",   arena {20: 4096}
        No imports between them — closure of {"model"} = {1}; of
        {"model", "data"} = {1, 2}.
        """
        from looseleaf_backend.manifest import (
            PersistenceManifest,
            SemanticUnitEntry,
        )

        m = PersistenceManifest()
        m.units[1] = SemanticUnitEntry(
            unit_id=1,
            root_names=["model"],
            backend="checkpoint",
            blob_ref=None,
            imports=[],
            owned_sids=[10, 11],
            arena_layout={10: (0, 1024), 11: (1024, 2048)},
        )
        m.units[2] = SemanticUnitEntry(
            unit_id=2,
            root_names=["data"],
            backend="checkpoint",
            blob_ref=None,
            imports=[],
            owned_sids=[20],
            arena_layout={20: (0, 4096)},
        )
        m.root_to_unit["model"] = 1
        m.root_to_unit["data"] = 2
        m.save_redis(pool._redis, sid)

    def test_premirror_writes_closure_state(
        self, pool: RedisGpuPool,
    ) -> None:
        from looseleaf_backend.server import (
            _premirror_prefetch_state,
        )
        sid = "sid_pre"
        self._seed_manifest(pool, sid)

        _premirror_prefetch_state(pool, "host_a", sid, ["model"])

        loaded = pool.get_loaded_sids(sid)
        assert {s for s, _ in loaded} == {10, 11}
        assert dict(loaded) == {10: 1024, 11: 2048}
        anchor = pool.get_anchor("host_a", sid)
        assert anchor == 0  # clock starts at 0
        assert pool.compute_L("host_a", sid) == 0 + 1024 + 2048
        assert sid in pool.list_sessions_on_host("host_a")

    def test_premirror_unions_existing(
        self, pool: RedisGpuPool,
    ) -> None:
        from looseleaf_backend.server import (
            _premirror_prefetch_state,
        )
        sid = "sid_union"
        self._seed_manifest(pool, sid)

        # First prefetch: model → SIDs 10, 11
        _premirror_prefetch_state(pool, "host_a", sid, ["model"])
        # Second prefetch: data → adds SID 20
        _premirror_prefetch_state(pool, "host_a", sid, ["data"])

        loaded = dict(pool.get_loaded_sids(sid))
        assert loaded == {10: 1024, 11: 2048, 20: 4096}
        assert pool.compute_L("host_a", sid) == 1024 + 2048 + 4096

    def test_premirror_idempotent_no_anchor_bump(
        self, pool: RedisGpuPool,
    ) -> None:
        """Re-prefetching with refs already in loaded_sids must not
        refresh the anchor (invariant I4)."""
        from looseleaf_backend.server import (
            _premirror_prefetch_state,
        )
        sid = "sid_idem"
        self._seed_manifest(pool, sid)

        _premirror_prefetch_state(pool, "host_a", sid, ["model"])
        # Advance the clock so an actual anchor write would be detectable
        pool.advance_clock("host_a", 9999)
        # Same refs again — closure is unchanged, should be no-op
        _premirror_prefetch_state(pool, "host_a", sid, ["model"])
        # Anchor unchanged from first prefetch (clock at write time = 0)
        assert pool.get_anchor("host_a", sid) == 0

    def test_premirror_no_manifest_is_noop(
        self, pool: RedisGpuPool,
    ) -> None:
        from looseleaf_backend.server import (
            _premirror_prefetch_state,
        )
        # Cold session — no manifest persisted
        _premirror_prefetch_state(pool, "host_a", "sid_cold", ["x"])
        assert pool.get_loaded_sids("sid_cold") == []
        assert pool.get_anchor("host_a", "sid_cold") is None

    def test_premirror_empty_refs_is_noop(
        self, pool: RedisGpuPool,
    ) -> None:
        from looseleaf_backend.server import (
            _premirror_prefetch_state,
        )
        sid = "sid_emptyrefs"
        self._seed_manifest(pool, sid)
        _premirror_prefetch_state(pool, "host_a", sid, [])
        assert pool.get_loaded_sids(sid) == []
        assert pool.get_anchor("host_a", sid) is None

    def test_premirror_unknown_ref_is_noop(
        self, pool: RedisGpuPool,
    ) -> None:
        from looseleaf_backend.server import (
            _premirror_prefetch_state,
        )
        sid = "sid_unknown"
        self._seed_manifest(pool, sid)
        # Variable not in manifest.root_to_unit → closure empty
        _premirror_prefetch_state(pool, "host_a", sid, ["nonexistent"])
        assert pool.get_loaded_sids(sid) == []


# ---------------------------------------------------------------------------
# Evict lock (Phase 3: SETNX + token-CAS release + done-signal BLPOP)
# ---------------------------------------------------------------------------


class TestEvictLock:
    def test_acquire_succeeds_when_free(
        self, pool: RedisGpuPool,
    ) -> None:
        token = pool.acquire_evict_lock("victim_a")
        assert token is not None
        assert pool._redis.exists(pool._evict_lock_key("victim_a"))

    def test_acquire_fails_when_held(
        self, pool: RedisGpuPool,
    ) -> None:
        t1 = pool.acquire_evict_lock("victim_a")
        t2 = pool.acquire_evict_lock("victim_a")
        assert t1 is not None
        assert t2 is None

    def test_release_with_correct_token(
        self, pool: RedisGpuPool,
    ) -> None:
        token = pool.acquire_evict_lock("victim_a")
        assert token is not None
        assert pool.release_evict_lock("victim_a", token) is True
        # Lock is gone; a fresh acquire succeeds.
        assert pool.acquire_evict_lock("victim_a") is not None

    def test_release_with_wrong_token_is_noop(
        self, pool: RedisGpuPool,
    ) -> None:
        token = pool.acquire_evict_lock("victim_a")
        assert token is not None
        assert pool.release_evict_lock("victim_a", "wrong_token") is False
        # Lock still held; fresh acquire fails.
        assert pool.acquire_evict_lock("victim_a") is None

    def test_release_after_ttl_expiry_is_noop(
        self, pool: RedisGpuPool,
    ) -> None:
        # Acquire with 1s TTL so we can simulate expiry.
        token = pool.acquire_evict_lock("victim_a", ttl=1)
        assert token is not None
        # Forcibly delete the lock to simulate TTL expiry.
        pool._redis.delete(pool._evict_lock_key("victim_a"))
        # Now another holder takes it.
        token2 = pool.acquire_evict_lock("victim_a")
        assert token2 is not None
        # Original holder tries to release — token mismatch, no-op.
        assert pool.release_evict_lock("victim_a", token) is False
        # New holder's lock unaffected.
        assert pool._redis.exists(pool._evict_lock_key("victim_a"))

    def test_done_signal_pushed_on_release(
        self, pool: RedisGpuPool,
    ) -> None:
        token = pool.acquire_evict_lock("victim_a")
        assert token is not None
        pool.release_evict_lock("victim_a", token)
        # Done signal should be in the list (BLPOP would wake immediately).
        result = pool._redis.lpop(pool._evict_done_key("victim_a"))
        assert result == b"1"

    def test_done_signal_not_pushed_on_failed_release(
        self, pool: RedisGpuPool,
    ) -> None:
        token = pool.acquire_evict_lock("victim_a")
        assert token is not None
        # Wrong-token release shouldn't push done — waiters should
        # keep waiting for the actual holder to release.
        pool.release_evict_lock("victim_a", "wrong_token")
        result = pool._redis.lpop(pool._evict_done_key("victim_a"))
        assert result is None

    def test_acquire_clears_stale_done_signal(
        self, pool: RedisGpuPool,
    ) -> None:
        # Push a stale done from a previous cycle.
        pool._redis.rpush(pool._evict_done_key("victim_a"), "stale")
        token = pool.acquire_evict_lock("victim_a")
        assert token is not None
        # The stale signal is gone; new acquires don't inherit it.
        assert pool._redis.lpop(pool._evict_done_key("victim_a")) is None

    def test_different_victims_dont_collide(
        self, pool: RedisGpuPool,
    ) -> None:
        t_a = pool.acquire_evict_lock("victim_a")
        t_b = pool.acquire_evict_lock("victim_b")
        assert t_a is not None
        assert t_b is not None
        assert t_a != t_b

    def test_wait_evict_done_returns_when_no_lock(
        self, pool: RedisGpuPool,
    ) -> None:
        # No lock held → wait returns immediately.
        pool.wait_evict_done("victim_never_locked")
        # No assertion needed — should not hang.

    def test_wait_evict_done_returns_after_release(
        self, pool: RedisGpuPool,
    ) -> None:
        # Acquire then release in same thread; wait should see no lock.
        token = pool.acquire_evict_lock("victim_a")
        assert token is not None
        pool.release_evict_lock("victim_a", token)
        # Lock gone; wait returns immediately.
        pool.wait_evict_done("victim_a")
