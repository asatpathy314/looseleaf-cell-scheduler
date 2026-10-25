# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""Tests for placement.py (Phase 1 stub)."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterator

import pytest

fakeredis = pytest.importorskip("fakeredis")

from looseleaf_backend.cluster_config import ClusterConfig
from looseleaf_backend.placement import (
    HEARTBEAT_KEY_FMT,
    SESSION_CPU_HOME_KEY_FMT,
    SESSION_GPU_HOME_KEY_FMT,
    PlacementRequest,
    PlacementService,
)


@pytest.fixture()
def clean_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for key in list(os.environ):
        if key.startswith("LOOSELEAF_"):
            monkeypatch.delenv(key, raising=False)
    yield


@pytest.fixture()
def cluster(
    clean_env: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> ClusterConfig:
    p = tmp_path / "cluster.json"
    p.write_text(json.dumps({
        "hosts": [
            {
                "host_id": "gpu-a",
                "fqdn": "10.0.0.1",
                "zygote_url": "http://10.0.0.1:8999",
                "gpu": {"worker_ports": [9000]},
            },
            {
                "host_id": "gpu-b",
                "fqdn": "10.0.0.2",
                "zygote_url": "http://10.0.0.2:8999",
                "gpu": {"worker_ports": [9000]},
            },
            {
                "host_id": "cpu-a",
                "fqdn": "10.0.0.3",
                "host_agent_url": "http://10.0.0.3:8097",
                "cpu": {"worker_ports": [9100]},
            },
        ],
    }))
    monkeypatch.setenv("LOOSELEAF_CLUSTER_CONFIG", str(p))
    return ClusterConfig.load()


@pytest.fixture()
def redis_client() -> object:
    return fakeredis.FakeRedis()


class _StubPlacementService(PlacementService):
    """Test-only subclass that lets us inject capacity + zygote scores
    without standing up a Redis GPU pool or a real zygote HTTP server.
    """
    def __init__(
        self,
        cluster: ClusterConfig,
        redis_client: object,
        free_gpu: dict[str, int] | None = None,
        zygote_scores: dict[str, tuple[int, int]] | None = None,
        free_pool_bytes: dict[str, int] | None = None,
        session_footprint: dict[str, int] | None = None,
        idle_victims: dict[
            str, list[tuple[str, int, float | None]]
        ] | None = None,
    ) -> None:
        # Pin "affinity": the behavioral tests below were written under
        # the pre-hitfirst default and exercise affinity semantics
        # explicitly. Default-resolution (env -> hitfirst) is covered by
        # test_env_default_and_validation; hitfirst behavior by
        # TestHitfirstPolicy (each sets _policy itself).
        super().__init__(cluster, redis_client, policy="affinity")
        self._free_gpu = free_gpu or {}
        self._zygote_scores_map = zygote_scores or {}
        # Per-host pool free byte budget — what the production
        # ArenaOwnerActor publishes to Redis on each pool mutation.
        # Hosts not in the dict return None ("no actor signal yet"),
        # which ``_pool_has_capacity`` treats as unbounded (pass-
        # through), matching the bring-up window before the actor
        # settles + single-host harnesses that don't run the actor.
        self._free_pool_bytes = free_pool_bytes or {}
        # Per-session manifest footprint override (bytes). Default 0
        # = cold session, no manifest. Tests exercising the
        # restore-onto-saturated-host path pass an explicit footprint
        # so they don't need to seed a fake manifest into Redis.
        self._session_footprint = session_footprint or {}
        # Phase 3: per-host IDLE victim lists. Each entry is
        # (sid, L, last_access_at). Pre-sorted by ascending L
        # the way ``list_idle_workers`` would return.
        self._idle_victims = idle_victims or {}

    def _free_gpu_count(self, host_id: str) -> int:
        return int(self._free_gpu.get(host_id, 0))

    def _pool_free_bytes(self, host_id: str):
        # None when not specified, matching the production behavior
        # of "no Redis key yet → no capacity signal, pass through".
        if host_id not in self._free_pool_bytes:
            return None
        return int(self._free_pool_bytes[host_id])

    def _session_pool_footprint_bytes(self, session_id: str) -> int:
        return int(self._session_footprint.get(session_id, 0))

    def _zygote_score(
        self, host_id: str, required_packages: tuple[str, ...],
    ) -> tuple[int, int]:
        return self._zygote_scores_map.get(host_id, (0, 0))

    def _idle_victims_on(
        self, host_id: str,
    ) -> list[tuple[str, int, float | None]]:
        return list(self._idle_victims.get(host_id, []))


def _mark_alive(redis_client: object, host_ids: list[str]) -> None:
    for h in host_ids:
        redis_client.set(
            HEARTBEAT_KEY_FMT.format(host_id=h), "1", ex=30,
        )


class TestPlaceGpu:
    """Phase 4 four-step decision tree:
    affinity → capacity filter → score → tiebreak."""

    def test_returns_none_when_no_gpu_hosts(
        self,
        clean_env: None,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        p = tmp_path / "cluster.json"
        p.write_text(json.dumps({
            "hosts": [
                {"host_id": "cpu-only", "fqdn": "1.2.3.4",
                 "host_agent_url": "http://1.2.3.4:8097",
                 "cpu": {"worker_ports": [9100]}},
            ],
        }))
        monkeypatch.setenv("LOOSELEAF_CLUSTER_CONFIG", str(p))
        cluster = ClusterConfig.load()
        client = fakeredis.FakeRedis()
        svc = _StubPlacementService(cluster, client, free_gpu={})
        assert svc.place_gpu(PlacementRequest(session_id="s1")) is None

    def test_affinity_hits_last_home_with_capacity(
        self, cluster: ClusterConfig, redis_client,
    ) -> None:
        _mark_alive(redis_client, ["gpu-a", "gpu-b"])
        redis_client.set(
            SESSION_GPU_HOME_KEY_FMT.format(sid="sticky"), "gpu-b",
        )
        svc = _StubPlacementService(
            cluster, redis_client,
            free_gpu={"gpu-a": 2, "gpu-b": 1},
        )
        res = svc.place_gpu(PlacementRequest(session_id="sticky"))
        assert res is not None
        assert res.host_id == "gpu-b"
        assert res.reason == "affinity_free"

    def test_affinity_falls_through_when_last_home_full(
        self, cluster: ClusterConfig, redis_client,
    ) -> None:
        """last_home alive but 0 free GPU → drop affinity, re-place."""
        _mark_alive(redis_client, ["gpu-a", "gpu-b"])
        redis_client.set(
            SESSION_GPU_HOME_KEY_FMT.format(sid="sticky"), "gpu-b",
        )
        svc = _StubPlacementService(
            cluster, redis_client,
            free_gpu={"gpu-a": 3, "gpu-b": 0},
            zygote_scores={"gpu-a": (2, 3), "gpu-b": (0, 0)},
        )
        res = svc.place_gpu(PlacementRequest(session_id="sticky"))
        assert res is not None
        assert res.host_id == "gpu-a"
        assert "spread_free" in res.reason

    def test_affinity_ignored_when_last_home_dead(
        self, cluster: ClusterConfig, redis_client,
    ) -> None:
        _mark_alive(redis_client, ["gpu-a"])   # gpu-b dead
        redis_client.set(
            SESSION_GPU_HOME_KEY_FMT.format(sid="sticky"), "gpu-b",
        )
        svc = _StubPlacementService(
            cluster, redis_client,
            free_gpu={"gpu-a": 1},
        )
        res = svc.place_gpu(PlacementRequest(session_id="sticky"))
        assert res is not None
        assert res.host_id == "gpu-a"

    def test_capacity_filter_excludes_full_hosts(
        self, cluster: ClusterConfig, redis_client,
    ) -> None:
        _mark_alive(redis_client, ["gpu-a", "gpu-b"])
        svc = _StubPlacementService(
            cluster, redis_client,
            free_gpu={"gpu-a": 0, "gpu-b": 1},   # gpu-a full
            zygote_scores={"gpu-a": (10, 10), "gpu-b": (0, 0)},
        )
        res = svc.place_gpu(PlacementRequest(session_id="fresh"))
        assert res is not None
        # gpu-a wins on score but fails capacity → gpu-b regardless.
        assert res.host_id == "gpu-b"

    def test_returns_none_when_all_saturated(
        self, cluster: ClusterConfig, redis_client,
    ) -> None:
        _mark_alive(redis_client, ["gpu-a", "gpu-b"])
        svc = _StubPlacementService(
            cluster, redis_client,
            free_gpu={"gpu-a": 0, "gpu-b": 0},
        )
        assert svc.place_gpu(PlacementRequest(session_id="s")) is None

    def test_pool_byte_filter_excludes_saturated_hosts(
        self, cluster: ClusterConfig, redis_client,
    ) -> None:
        """Restore onto a saturated host is rejected even when its GPU
        + zygote score win. The session's manifest footprint (sum of
        arena_slice_size + oob_slice_size across units) is larger
        than the candidate host's pool free_bytes → filter rejects.
        """
        _mark_alive(redis_client, ["gpu-a", "gpu-b"])
        # 2 GiB footprint vs 1 GiB free on gpu-a, 50 GiB free on gpu-b
        svc = _StubPlacementService(
            cluster, redis_client,
            free_gpu={"gpu-a": 2, "gpu-b": 1},
            free_pool_bytes={
                "gpu-a": 1 << 30,        # 1 GiB free — too small
                "gpu-b": 50 << 30,       # 50 GiB free — fits
            },
            session_footprint={"resume": 2 << 30},   # 2 GiB needed
            zygote_scores={"gpu-a": (10, 10), "gpu-b": (0, 0)},
        )
        res = svc.place_gpu(PlacementRequest(session_id="resume"))
        assert res is not None
        # gpu-a wins GPU count + score but its pool is too small →
        # capacity filter rejects it; gpu-b takes the placement.
        assert res.host_id == "gpu-b"

    def test_cold_session_passes_filter_on_any_host(
        self, cluster: ClusterConfig, redis_client,
    ) -> None:
        """Cold sessions have no manifest → required_bytes = 0 →
        capacity filter is a no-op for the byte dimension. Streaming
        /prefetch can't predict future cell allocations; placement
        defers the saturate question to runtime kickoff failures."""
        _mark_alive(redis_client, ["gpu-a", "gpu-b"])
        svc = _StubPlacementService(
            cluster, redis_client,
            free_gpu={"gpu-a": 2, "gpu-b": 2},
            # gpu-a almost-full (16 MB free), but cold session footprint
            # is 0 so it still passes — runtime save will fail if cell
            # alloc exceeds, and the user retries onto gpu-b.
            free_pool_bytes={"gpu-a": 16 << 20, "gpu-b": 64 << 30},
            session_footprint={},
            zygote_scores={"gpu-a": (10, 10), "gpu-b": (0, 0)},
        )
        res = svc.place_gpu(PlacementRequest(session_id="brand_new"))
        assert res is not None
        # gpu-a still wins on zygote score — capacity filter doesn't
        # exclude it for cold sessions.
        assert res.host_id == "gpu-a"

    def test_affinity_hits_regardless_of_pool_free_bytes(
        self, cluster: ClusterConfig, redis_client,
    ) -> None:
        """``last_home`` already holds this session's pool regions —
        re-spawning the worker reuses the existing regions, no new
        pool budget is consumed. So affinity should NOT be gated by
        ``pool_free_bytes`` (the same physical bytes are still
        allocated there). Otherwise a /prefetch-die-/run cycle on the
        same session would force a needless cross-host migration just
        because OTHER sessions filled ``last_home``'s remaining pool
        in the meantime — discarding the local data to pay MSG_ZEROCOPY
        transfer.
        """
        from looseleaf_backend.placement import (
            SESSION_GPU_HOME_KEY_FMT,
        )
        _mark_alive(redis_client, ["gpu-a", "gpu-b"])
        redis_client.set(
            SESSION_GPU_HOME_KEY_FMT.format(sid="resume"), "gpu-a",
        )
        svc = _StubPlacementService(
            cluster, redis_client,
            free_gpu={"gpu-a": 2, "gpu-b": 2},
            free_pool_bytes={
                "gpu-a": 0,           # would normally reject — full
                "gpu-b": 50 << 30,
            },
            session_footprint={"resume": 4 << 30},
        )
        res = svc.place_gpu(PlacementRequest(session_id="resume"))
        assert res is not None
        # Even with pool=0, affinity wins because the session's regions
        # are already physically there (not consuming new budget).
        assert res.host_id == "gpu-a"
        assert res.reason == "affinity_free"

    def test_affinity_falls_through_when_last_home_has_no_free_gpu(
        self, cluster: ClusterConfig, redis_client,
    ) -> None:
        """GPU device count is the only hard gate on affinity. If
        ``last_home`` has 0 free GPU, there's literally no device to
        give the worker and we have to re-place to a different host
        (paying migration). The pool capacity / own-lease state on
        ``last_home`` cannot rescue this: a CUDA worker without a
        device assignment can't run.
        """
        from looseleaf_backend.placement import (
            SESSION_GPU_HOME_KEY_FMT,
        )
        _mark_alive(redis_client, ["gpu-a", "gpu-b"])
        redis_client.set(
            SESSION_GPU_HOME_KEY_FMT.format(sid="resume"), "gpu-a",
        )
        svc = _StubPlacementService(
            cluster, redis_client,
            free_gpu={"gpu-a": 0, "gpu-b": 2},
            free_pool_bytes={
                "gpu-a": 50 << 30,    # pool ample
                "gpu-b": 50 << 30,
            },
            zygote_scores={"gpu-a": (0, 0), "gpu-b": (0, 0)},
        )
        res = svc.place_gpu(PlacementRequest(session_id="resume"))
        assert res is not None
        assert res.host_id == "gpu-b"

    def test_highest_overlap_wins(
        self, cluster: ClusterConfig, redis_client,
    ) -> None:
        _mark_alive(redis_client, ["gpu-a", "gpu-b"])
        svc = _StubPlacementService(
            cluster, redis_client,
            free_gpu={"gpu-a": 1, "gpu-b": 1},
            zygote_scores={"gpu-a": (1, 1), "gpu-b": (3, 4)},
        )
        res = svc.place_gpu(PlacementRequest(
            session_id="s",
            required_packages=("torch", "transformers"),
        ))
        assert res is not None
        assert res.host_id == "gpu-b"
        assert "overlap=3" in res.reason

    def test_tiebreak_by_free_gpu_when_scores_tied(
        self, cluster: ClusterConfig, redis_client,
    ) -> None:
        """Same (overlap, total) → more free GPUs wins."""
        _mark_alive(redis_client, ["gpu-a", "gpu-b"])
        svc = _StubPlacementService(
            cluster, redis_client,
            free_gpu={"gpu-a": 1, "gpu-b": 5},
            zygote_scores={"gpu-a": (2, 3), "gpu-b": (2, 3)},
        )
        res = svc.place_gpu(PlacementRequest(session_id="s"))
        assert res is not None
        assert res.host_id == "gpu-b"

    def test_tier_beats_load_balancing(
        self, cluster: ClusterConfig, redis_client,
    ) -> None:
        """Cold-import cost >> queue wait: higher tier wins even with
        less capacity. Verifies tier takes precedence over load."""
        _mark_alive(redis_client, ["gpu-a", "gpu-b"])
        svc = _StubPlacementService(
            cluster, redis_client,
            free_gpu={"gpu-a": 1, "gpu-b": 7},   # gpu-b much freer
            zygote_scores={"gpu-a": (5, 5), "gpu-b": (1, 1)},
        )
        res = svc.place_gpu(PlacementRequest(session_id="s"))
        assert res is not None
        assert res.host_id == "gpu-a"  # higher overlap wins

    def test_base_tier_when_all_score_zero(
        self, cluster: ClusterConfig, redis_client,
    ) -> None:
        """Cold cluster (no pre-warmed packages) → tiebreak by load."""
        _mark_alive(redis_client, ["gpu-a", "gpu-b"])
        svc = _StubPlacementService(
            cluster, redis_client,
            free_gpu={"gpu-a": 1, "gpu-b": 3},
            zygote_scores={"gpu-a": (0, 0), "gpu-b": (0, 0)},
        )
        res = svc.place_gpu(PlacementRequest(session_id="s"))
        assert res is not None
        assert res.host_id == "gpu-b"  # more free
        assert res.reason == "spread_free"

    def test_num_gpus_multi_gpu_request(
        self, cluster: ClusterConfig, redis_client,
    ) -> None:
        """num_gpus=2 filters out hosts with only 1 free GPU."""
        _mark_alive(redis_client, ["gpu-a", "gpu-b"])
        svc = _StubPlacementService(
            cluster, redis_client,
            free_gpu={"gpu-a": 1, "gpu-b": 4},
            zygote_scores={"gpu-a": (5, 5), "gpu-b": (0, 0)},
        )
        res = svc.place_gpu(PlacementRequest(
            session_id="multigpu", num_gpus=2,
        ))
        assert res is not None
        assert res.host_id == "gpu-b"  # only host with >= 2 free


class TestExactTieHashSpread:
    """Regression: when ``(overlap, total, free_gpu)`` all tie, the
    winner must be deterministic per session_id but SPREAD across
    hosts for different session_ids. Otherwise a cold symmetric
    cluster piles every fresh session on the first-configured host."""

    def _three_gpu_cluster(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> ClusterConfig:
        p = tmp_path / "cluster.json"
        p.write_text(json.dumps({
            "hosts": [
                {"host_id": h, "fqdn": f"10.0.0.{i}",
                 "zygote_url": f"http://10.0.0.{i}:8999",
                 "gpu": {"worker_ports": [9000]}}
                for i, h in enumerate(["gpu-a", "gpu-b", "gpu-c"], start=1)
            ],
        }))
        monkeypatch.setenv("LOOSELEAF_CLUSTER_CONFIG", str(p))
        return ClusterConfig.load()

    def _svc_all_tied(
        self, cluster: ClusterConfig, redis_client,
    ) -> _StubPlacementService:
        _mark_alive(redis_client, ["gpu-a", "gpu-b", "gpu-c"])
        return _StubPlacementService(
            cluster, redis_client,
            # Fully symmetric: same free gpu, same zygote score.
            free_gpu={"gpu-a": 2, "gpu-b": 2, "gpu-c": 2},
            zygote_scores={
                "gpu-a": (0, 0), "gpu-b": (0, 0), "gpu-c": (0, 0),
            },
        )

    def test_same_session_always_same_host(
        self,
        clean_env: None,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        redis_client,
    ) -> None:
        cluster = self._three_gpu_cluster(tmp_path, monkeypatch)
        svc = self._svc_all_tied(cluster, redis_client)
        req = PlacementRequest(session_id="sess-123")
        # Same session, 10 placements → same winner each time.
        winners = {svc.place_gpu(req).host_id for _ in range(10)}
        assert len(winners) == 1

    def test_different_sessions_spread_across_hosts(
        self,
        clean_env: None,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        redis_client,
    ) -> None:
        cluster = self._three_gpu_cluster(tmp_path, monkeypatch)
        svc = self._svc_all_tied(cluster, redis_client)
        # 60 distinct sessions over 3 hosts on an all-tied cluster:
        # distribution should cover all 3 (uniformly in expectation).
        winners = [
            svc.place_gpu(PlacementRequest(session_id=f"s-{i}")).host_id
            for i in range(60)
        ]
        unique = set(winners)
        assert unique == {"gpu-a", "gpu-b", "gpu-c"}, (
            f"expected spread across 3 hosts, got {unique}"
        )
        # No host should monopolize — each should see at least ~10.
        for h in ("gpu-a", "gpu-b", "gpu-c"):
            count = winners.count(h)
            assert count >= 10, (
                f"host {h} got only {count}/60 with uniform hash"
            )

    def test_hash_stable_across_processes(self) -> None:
        """The hash must be reproducible across processes (sha256,
        not built-in ``hash()``)."""
        from looseleaf_backend.placement import _hash_tiebreak
        a = _hash_tiebreak("sess-42", "gpu-b")
        b = _hash_tiebreak("sess-42", "gpu-b")
        assert a == b
        # Different hosts for same session → different hashes.
        assert _hash_tiebreak("sess-42", "gpu-a") != _hash_tiebreak(
            "sess-42", "gpu-b",
        )
        # Different sessions for same host → different hashes.
        assert _hash_tiebreak("sess-1", "gpu-a") != _hash_tiebreak(
            "sess-2", "gpu-a",
        )


class TestParallelProbeWallTime:
    """Regression: dead/slow hosts must not serialize their timeouts.
    With N candidates each taking S seconds to probe, total wall time
    should stay ~S (concurrent), not N*S (serial)."""

    def test_slow_hosts_bounded_by_deadline_not_sum(
        self, cluster: ClusterConfig, redis_client,
    ) -> None:
        import time
        _mark_alive(redis_client, ["gpu-a", "gpu-b"])

        # Each "zygote score" call sleeps 0.4s to simulate a slow
        # /zygote_score endpoint. Serial would be 0.8s+; parallel
        # should stay ~0.5s (max of the two, plus overhead).
        class _SlowSvc(_StubPlacementService):
            def _zygote_score(
                self, host_id: str, required_packages: tuple[str, ...],
            ) -> tuple[int, int]:
                time.sleep(0.4)
                return (0, 0)

        svc = _SlowSvc(
            cluster, redis_client,
            free_gpu={"gpu-a": 2, "gpu-b": 2},
        )
        t0 = time.perf_counter()
        res = svc.place_gpu(PlacementRequest(session_id="s"))
        elapsed = time.perf_counter() - t0
        assert res is not None
        # Serial would be ~0.8s; parallel ~0.4s. Allow slack for
        # thread startup + GIL contention but rule out serialization.
        assert elapsed < 0.7, (
            f"probes appear serialized: {elapsed:.3f}s > 0.7s budget"
        )

    def test_probe_deadline_bounds_total_wait(
        self, cluster: ClusterConfig, redis_client,
    ) -> None:
        """If every candidate hangs, total wait is deadline_s, not
        N * probe_timeout. Verifies the global join deadline."""
        import time
        _mark_alive(redis_client, ["gpu-a", "gpu-b"])

        class _StuckSvc(_StubPlacementService):
            def _zygote_score(
                self, host_id: str, required_packages: tuple[str, ...],
            ) -> tuple[int, int]:
                time.sleep(10.0)   # would blow any realistic deadline
                return (5, 5)

        svc = _StuckSvc(
            cluster, redis_client,
            free_gpu={"gpu-a": 1, "gpu-b": 1},
        )
        t0 = time.perf_counter()
        # Call _score_candidates_parallel directly with a tight deadline.
        results = svc._score_candidates_parallel(
            ["gpu-a", "gpu-b"], (), deadline_s=0.3,
        )
        elapsed = time.perf_counter() - t0
        assert elapsed < 0.6, (
            f"deadline_s=0.3 should cap wait, got {elapsed:.3f}s"
        )
        # Both hosts timed out → default (0, 0).
        assert results == {"gpu-a": (0, 0), "gpu-b": (0, 0)}

    def test_probe_exception_leaves_zero_default(
        self, cluster: ClusterConfig, redis_client,
    ) -> None:
        """An exception inside _zygote_score (not just a timeout)
        must not crash the fan-out or leave the key missing."""
        _mark_alive(redis_client, ["gpu-a", "gpu-b"])

        class _BoomSvc(_StubPlacementService):
            def _zygote_score(
                self, host_id: str, required_packages: tuple[str, ...],
            ) -> tuple[int, int]:
                if host_id == "gpu-a":
                    raise RuntimeError("boom")
                return (3, 3)

        svc = _BoomSvc(
            cluster, redis_client,
            free_gpu={"gpu-a": 1, "gpu-b": 1},
        )
        results = svc._score_candidates_parallel(
            ["gpu-a", "gpu-b"], (),
        )
        assert results["gpu-a"] == (0, 0)   # exception → default
        assert results["gpu-b"] == (3, 3)


class TestPlaceCpu:
    def test_returns_none_when_no_cpu_hosts(
        self,
        clean_env: None,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        p = tmp_path / "cluster.json"
        p.write_text(json.dumps({
            "hosts": [
                {"host_id": "gpu-only", "fqdn": "1.2.3.4",
                 "zygote_url": "http://1.2.3.4:8999",
                 "gpu": {"worker_ports": [9000]}},
            ],
        }))
        monkeypatch.setenv("LOOSELEAF_CLUSTER_CONFIG", str(p))
        cluster = ClusterConfig.load()
        svc = PlacementService(cluster, fakeredis.FakeRedis())
        assert svc.place_cpu(PlacementRequest(session_id="s1")) is None

    def test_honors_existing_binding(
        self,
        cluster: ClusterConfig,
        redis_client,
    ) -> None:
        redis_client.set(
            HEARTBEAT_KEY_FMT.format(host_id="cpu-a"), "1", ex=30
        )
        redis_client.set(
            SESSION_CPU_HOME_KEY_FMT.format(sid="sess-1"), "cpu-a"
        )
        svc = PlacementService(cluster, redis_client)
        res = svc.place_cpu(PlacementRequest(session_id="sess-1"))
        assert res is not None
        assert res.host_id == "cpu-a"
        # place_cpu still uses the legacy "affinity" reason; only
        # place_gpu was reshuffled into "affinity_free" / "..._evict".
        assert res.reason == "affinity"


class TestMultiHostIntegration:
    """Phase 4 end-to-end sanity: 3 GPU hosts with distinct zygote tree
    profiles and load. Submit sessions with varied required_packages,
    verify sensible placement + affinity on resubmit."""

    @pytest.fixture()
    def three_gpu_cluster(
        self,
        clean_env: None,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> ClusterConfig:
        p = tmp_path / "cluster.json"
        p.write_text(json.dumps({
            "hosts": [
                {"host_id": "gpu-a", "fqdn": "10.0.0.1",
                 "zygote_url": "http://10.0.0.1:8999",
                 "gpu": {"worker_ports": [9000, 9001]}},
                {"host_id": "gpu-b", "fqdn": "10.0.0.2",
                 "zygote_url": "http://10.0.0.2:8999",
                 "gpu": {"worker_ports": [9000, 9001]}},
                {"host_id": "gpu-c", "fqdn": "10.0.0.3",
                 "zygote_url": "http://10.0.0.3:8999",
                 "gpu": {"worker_ports": [9000, 9001]}},
            ],
        }))
        monkeypatch.setenv("LOOSELEAF_CLUSTER_CONFIG", str(p))
        return ClusterConfig.load()

    def test_ml_workload_prefers_pre_warmed_host(
        self, three_gpu_cluster: ClusterConfig, redis_client,
    ) -> None:
        """Tier beats load: a session requesting packages already
        imported on one host goes there even if another host is
        emptier."""
        _mark_alive(redis_client, ["gpu-a", "gpu-b", "gpu-c"])
        #   gpu-a: only base (cold), 4 GPUs free
        #   gpu-b: partial match (torch, numpy), 2 GPUs free
        #   gpu-c: perfect match (torch+numpy+transformers+pandas), 1 GPU free
        svc = _StubPlacementService(
            three_gpu_cluster, redis_client,
            free_gpu={"gpu-a": 4, "gpu-b": 2, "gpu-c": 1},
            zygote_scores={
                "gpu-a": (0, 0),
                "gpu-b": (2, 2),
                "gpu-c": (4, 4),
            },
        )
        res = svc.place_gpu(PlacementRequest(
            session_id="ml-1",
            required_packages=(
                "torch", "numpy", "transformers", "pandas",
            ),
        ))
        # gpu-c wins despite nearly full — hot zygote beats idle GPU.
        assert res is not None
        assert res.host_id == "gpu-c"

    def test_cold_workload_uses_load_balancing(
        self, three_gpu_cluster: ClusterConfig, redis_client,
    ) -> None:
        """No required_packages → all hosts score (0, 0) since
        non-base nodes fail the subset filter. Tiebreak by free GPU."""
        _mark_alive(redis_client, ["gpu-a", "gpu-b", "gpu-c"])
        # All hosts return (0, 0) for an empty required_packages.
        svc = _StubPlacementService(
            three_gpu_cluster, redis_client,
            free_gpu={"gpu-a": 4, "gpu-b": 2, "gpu-c": 1},
            zygote_scores={
                "gpu-a": (0, 0),
                "gpu-b": (0, 0),
                "gpu-c": (0, 0),
            },
        )
        res = svc.place_gpu(PlacementRequest(session_id="cold-1"))
        assert res is not None
        assert res.host_id == "gpu-a"  # emptiest
        assert res.reason == "spread_free"

    def test_affinity_sticks_on_resubmit(
        self, three_gpu_cluster: ClusterConfig, redis_client,
    ) -> None:
        """Session's next cell hits the same host as long as it has
        capacity — no unnecessary migration."""
        _mark_alive(redis_client, ["gpu-a", "gpu-b", "gpu-c"])
        svc = _StubPlacementService(
            three_gpu_cluster, redis_client,
            free_gpu={"gpu-a": 2, "gpu-b": 2, "gpu-c": 2},
            zygote_scores={
                "gpu-a": (0, 0),
                "gpu-b": (0, 0),
                "gpu-c": (3, 3),   # only gpu-c has matching pre-warm
            },
        )

        # First placement lands on gpu-c by tier.
        req = PlacementRequest(
            session_id="sess",
            required_packages=("torch", "numpy"),
        )
        first = svc.place_gpu(req)
        assert first is not None and first.host_id == "gpu-c"

        # Simulate session binding: dispatcher persists last_home.
        redis_client.set(
            SESSION_GPU_HOME_KEY_FMT.format(sid="sess"), "gpu-c",
        )

        # Another cell in the same session — affinity kicks in.
        second = svc.place_gpu(req)
        assert second is not None
        assert second.host_id == "gpu-c"
        assert second.reason == "affinity_free"

    def test_affinity_yields_when_last_home_saturates(
        self, three_gpu_cluster: ClusterConfig, redis_client,
    ) -> None:
        """Once last_home runs out of GPUs, re-place elsewhere.
        Migration is the price paid for throughput."""
        _mark_alive(redis_client, ["gpu-a", "gpu-b", "gpu-c"])
        redis_client.set(
            SESSION_GPU_HOME_KEY_FMT.format(sid="migrant"), "gpu-c",
        )
        svc = _StubPlacementService(
            three_gpu_cluster, redis_client,
            free_gpu={"gpu-a": 1, "gpu-b": 3, "gpu-c": 0},   # c full
            zygote_scores={
                "gpu-a": (1, 1),
                "gpu-b": (2, 2),
                "gpu-c": (5, 5),
            },
        )
        res = svc.place_gpu(PlacementRequest(
            session_id="migrant",
            required_packages=("torch", "numpy"),
        ))
        assert res is not None
        assert res.host_id == "gpu-b"   # highest score among candidates
        # Cross-host: NOT affinity_* anymore
        assert not res.reason.startswith("affinity")


class TestPlaceGpuEviction:
    """Phase 3: Stage 1b (affinity local evict) + Stage 3b (cross-host
    evict). Verifies place_gpu produces the right PlacementResult with
    ``evict_target`` set when no free GPU is available but an IDLE
    worker can be reclaimed."""

    def test_stage_1b_affinity_local_evict(
        self, cluster: ClusterConfig, redis_client,
    ) -> None:
        """last_home alive but 0 free GPU + has IDLE worker → return
        last_home with evict_target set to the min-L IDLE victim."""
        _mark_alive(redis_client, ["gpu-a", "gpu-b"])
        redis_client.set(
            SESSION_GPU_HOME_KEY_FMT.format(sid="sticky"), "gpu-b",
        )
        svc = _StubPlacementService(
            cluster, redis_client,
            free_gpu={"gpu-a": 1, "gpu-b": 0},
            idle_victims={
                "gpu-b": [
                    ("victim_a", 5_000_000_000, 100.0),
                    ("victim_b", 8_000_000_000, 200.0),
                ],
            },
        )
        res = svc.place_gpu(PlacementRequest(session_id="sticky"))
        assert res is not None
        assert res.host_id == "gpu-b"
        assert res.reason == "affinity_local_evict"
        # First entry of idle_victims is the smallest L (5GB).
        assert res.evict_target == "victim_a"

    def test_stage_1b_no_idle_falls_through_to_cross_host(
        self, cluster: ClusterConfig, redis_client,
    ) -> None:
        """last_home full + all BUSY (no IDLE victims) → fall through
        to cross-host evict on another host."""
        _mark_alive(redis_client, ["gpu-a", "gpu-b"])
        redis_client.set(
            SESSION_GPU_HOME_KEY_FMT.format(sid="sticky"), "gpu-b",
        )
        svc = _StubPlacementService(
            cluster, redis_client,
            free_gpu={"gpu-a": 0, "gpu-b": 0},
            idle_victims={
                # gpu-b has no IDLE workers; gpu-a has one.
                "gpu-a": [("a_victim", 3_000_000_000, 50.0)],
            },
        )
        res = svc.place_gpu(PlacementRequest(session_id="sticky"))
        assert res is not None
        assert res.host_id == "gpu-a"
        assert res.reason == "evict_cross_host"
        assert res.evict_target == "a_victim"

    def test_stage_3a_free_gpu_preferred_over_evict(
        self, cluster: ClusterConfig, redis_client,
    ) -> None:
        """When some host has free GPU AND others have IDLE workers,
        free-GPU host wins (no evict cost)."""
        _mark_alive(redis_client, ["gpu-a", "gpu-b"])
        # No affinity → cross-host path
        svc = _StubPlacementService(
            cluster, redis_client,
            free_gpu={"gpu-a": 1, "gpu-b": 0},
            idle_victims={
                "gpu-b": [("v", 1_000_000_000, 100.0)],
            },
        )
        res = svc.place_gpu(PlacementRequest(session_id="fresh"))
        assert res is not None
        assert res.host_id == "gpu-a"
        assert res.evict_target is None
        assert res.reason.startswith("spread_free")

    def test_stage_3b_picks_min_L_globally(
        self, cluster: ClusterConfig, redis_client,
    ) -> None:
        """No free GPU anywhere. Pick the host whose min-L IDLE
        worker has the globally smallest L."""
        _mark_alive(redis_client, ["gpu-a", "gpu-b"])
        svc = _StubPlacementService(
            cluster, redis_client,
            free_gpu={"gpu-a": 0, "gpu-b": 0},
            idle_victims={
                "gpu-a": [("a_v", 10_000_000_000, 100.0)],
                "gpu-b": [("b_v", 3_000_000_000, 100.0)],  # smaller L
            },
        )
        res = svc.place_gpu(PlacementRequest(session_id="fresh"))
        assert res is not None
        assert res.host_id == "gpu-b"
        assert res.reason == "evict_cross_host"
        assert res.evict_target == "b_v"

    def test_stage_3b_lru_tiebreak_on_equal_L(
        self, cluster: ClusterConfig, redis_client,
    ) -> None:
        """Two hosts have IDLE workers with same L → tie-break by
        older last_access_at (LRU)."""
        _mark_alive(redis_client, ["gpu-a", "gpu-b"])
        svc = _StubPlacementService(
            cluster, redis_client,
            free_gpu={"gpu-a": 0, "gpu-b": 0},
            idle_victims={
                "gpu-a": [("a_v", 5_000_000_000, 200.0)],  # newer
                "gpu-b": [("b_v", 5_000_000_000, 50.0)],   # older
            },
        )
        res = svc.place_gpu(PlacementRequest(session_id="fresh"))
        assert res is not None
        # Older last_access wins as victim.
        assert res.host_id == "gpu-b"
        assert res.evict_target == "b_v"

    def test_stage_3b_returns_none_when_all_busy_and_no_free(
        self, cluster: ClusterConfig, redis_client,
    ) -> None:
        """No free GPU, no IDLE workers → return None (truly saturated)."""
        _mark_alive(redis_client, ["gpu-a", "gpu-b"])
        svc = _StubPlacementService(
            cluster, redis_client,
            free_gpu={"gpu-a": 0, "gpu-b": 0},
            idle_victims={},  # nobody IDLE
        )
        res = svc.place_gpu(PlacementRequest(session_id="fresh"))
        assert res is None

    def test_capacity_filter_excludes_hosts_lacking_pool_bytes(
        self, cluster: ClusterConfig, redis_client,
    ) -> None:
        """A host with IDLE worker but insufficient pool bytes is
        not an evict candidate."""
        _mark_alive(redis_client, ["gpu-a", "gpu-b"])
        svc = _StubPlacementService(
            cluster, redis_client,
            free_gpu={"gpu-a": 0, "gpu-b": 0},
            free_pool_bytes={
                "gpu-a": 1 << 20,    # 1 MiB — way too small
                "gpu-b": 50 << 30,   # 50 GiB
            },
            session_footprint={"fresh": 4 << 30},  # 4 GiB needed
            idle_victims={
                "gpu-a": [("a_v", 1_000_000_000, 100.0)],
                "gpu-b": [("b_v", 5_000_000_000, 100.0)],
            },
        )
        res = svc.place_gpu(PlacementRequest(session_id="fresh"))
        assert res is not None
        # gpu-a fails pool capacity (1 MiB < 4 GiB) so only gpu-b is eligible.
        assert res.host_id == "gpu-b"
        assert res.evict_target == "b_v"

    def test_c_zero_victim_evicted_first(
        self, cluster: ClusterConfig, redis_client,
    ) -> None:
        """A c=0 worker (L=anchor+0) is the cheapest victim — picked
        first when present among multiple IDLE candidates."""
        _mark_alive(redis_client, ["gpu-a"])
        svc = _StubPlacementService(
            cluster, redis_client,
            free_gpu={"gpu-a": 0},
            idle_victims={
                "gpu-a": [
                    # list_idle_workers returns ascending L; c=0
                    # worker would be first.
                    ("cold", 0, 100.0),
                    ("warm", 5_000_000_000, 100.0),
                ],
            },
        )
        res = svc.place_gpu(PlacementRequest(session_id="new"))
        assert res is not None
        assert res.host_id == "gpu-a"
        assert res.evict_target == "cold"


class TestAliveHosts:
    def test_bootstrap_fallback_when_no_heartbeats(
        self,
        cluster: ClusterConfig,
        redis_client: object,
    ) -> None:
        # No heartbeats written → fallback to all cluster-config hosts.
        svc = PlacementService(cluster, redis_client)
        assert set(svc.alive_gpu_hosts()) == {"gpu-a", "gpu-b"}
        assert set(svc.alive_cpu_hosts()) == {"cpu-a"}

    def test_alive_filter_when_partial_heartbeats(
        self,
        cluster: ClusterConfig,
        redis_client,
    ) -> None:
        redis_client.set(
            HEARTBEAT_KEY_FMT.format(host_id="gpu-a"), "1", ex=30
        )
        svc = PlacementService(cluster, redis_client)
        assert svc.alive_gpu_hosts() == ["gpu-a"]


class TestPlacementPolicy:
    """affinity vs consolidate: the miss-path policy switch (B1)."""

    def test_consolidate_fill_first_vs_affinity_spread(
        self, cluster: ClusterConfig, redis_client,
    ) -> None:
        _mark_alive(redis_client, ["gpu-a", "gpu-b"])
        # gpu-b is the more loaded host (fewer free GPUs).
        svc = _StubPlacementService(
            cluster, redis_client, free_gpu={"gpu-a": 6, "gpu-b": 2},
        )
        svc._policy = "affinity"
        res = svc.place_gpu(PlacementRequest(session_id="fresh"))
        assert res is not None and res.host_id == "gpu-a"
        assert res.reason.startswith("spread_free")

        svc._policy = "consolidate"
        res = svc.place_gpu(PlacementRequest(session_id="fresh"))
        assert res is not None and res.host_id == "gpu-b"
        assert res.reason.startswith("fill_first")

    def test_consolidate_free_slot_beats_home_evict(
        self, cluster: ClusterConfig, redis_client,
    ) -> None:
        _mark_alive(redis_client, ["gpu-a", "gpu-b"])
        redis_client.set(
            SESSION_GPU_HOME_KEY_FMT.format(sid="sticky"), "gpu-b",
        )
        kwargs = dict(
            free_gpu={"gpu-a": 4, "gpu-b": 0},
            idle_victims={"gpu-b": [("victim", 1, None)]},
        )
        svc = _StubPlacementService(cluster, redis_client, **kwargs)
        svc._policy = "affinity"
        res = svc.place_gpu(PlacementRequest(session_id="sticky"))
        assert res is not None and res.host_id == "gpu-b"
        assert res.reason == "affinity_local_evict"
        assert res.evict_target == "victim"

        svc = _StubPlacementService(cluster, redis_client, **kwargs)
        svc._policy = "consolidate"
        res = svc.place_gpu(PlacementRequest(session_id="sticky"))
        assert res is not None and res.host_id == "gpu-a"
        assert res.evict_target is None

    def test_both_policies_keep_affinity_free(
        self, cluster: ClusterConfig, redis_client,
    ) -> None:
        _mark_alive(redis_client, ["gpu-a", "gpu-b"])
        redis_client.set(
            SESSION_GPU_HOME_KEY_FMT.format(sid="sticky"), "gpu-a",
        )
        for policy in ("affinity", "consolidate"):
            svc = _StubPlacementService(
                cluster, redis_client,
                free_gpu={"gpu-a": 1, "gpu-b": 8},
            )
            svc._policy = policy
            res = svc.place_gpu(PlacementRequest(session_id="sticky"))
            assert res is not None and res.host_id == "gpu-a"
            assert res.reason == "affinity_free"

    def test_env_default_and_validation(
        self, cluster: ClusterConfig, redis_client, monkeypatch,
    ) -> None:
        monkeypatch.delenv("LOOSELEAF_PLACEMENT_POLICY", raising=False)
        assert PlacementService(cluster, redis_client)._policy == "hitfirst"
        monkeypatch.setenv("LOOSELEAF_PLACEMENT_POLICY", "consolidate")
        assert (
            PlacementService(cluster, redis_client)._policy == "consolidate"
        )
        monkeypatch.setenv("LOOSELEAF_PLACEMENT_POLICY", "affinity")
        assert PlacementService(cluster, redis_client)._policy == "affinity"
        monkeypatch.setenv("LOOSELEAF_PLACEMENT_POLICY", "bogus")
        assert PlacementService(cluster, redis_client)._policy == "hitfirst"


class TestHitfirstPolicy:
    """The paper's ADOPTED Alg. 1: no home preference on a miss —
    fill-first over free-slot hosts, a free slot anywhere beats
    evicting, else cluster-wide min-L evict."""

    def test_no_home_bias_fill_first(
        self, cluster: ClusterConfig, redis_client,
    ) -> None:
        # Home gpu-a has a free slot, but gpu-b is fuller (1 free vs
        # a's 3): hitfirst packs gpu-b; affinity would go home.
        _mark_alive(redis_client, ["gpu-a", "gpu-b"])
        redis_client.set(
            SESSION_GPU_HOME_KEY_FMT.format(sid="s1"), "gpu-a",
        )
        svc = _StubPlacementService(
            cluster, redis_client, free_gpu={"gpu-a": 3, "gpu-b": 1},
        )
        svc._policy = "hitfirst"
        res = svc.place_gpu(PlacementRequest(session_id="s1"))
        assert res is not None and res.host_id == "gpu-b"
        assert res.reason.startswith("hitfirst_fill")
        assert res.evict_target is None

    def test_free_slot_anywhere_beats_evicting_home(
        self, cluster: ClusterConfig, redis_client,
    ) -> None:
        # Home gpu-a is full with an idle victim; gpu-b has a free
        # slot. affinity evicts on home; hitfirst must take the free
        # slot instead ("a free slot anywhere beats evicting").
        _mark_alive(redis_client, ["gpu-a", "gpu-b"])
        redis_client.set(
            SESSION_GPU_HOME_KEY_FMT.format(sid="s1"), "gpu-a",
        )
        svc = _StubPlacementService(
            cluster, redis_client,
            free_gpu={"gpu-a": 0, "gpu-b": 1},
            idle_victims={"gpu-a": [("victim", 5, 1.0)]},
        )
        svc._policy = "hitfirst"
        res = svc.place_gpu(PlacementRequest(session_id="s1"))
        assert res is not None and res.host_id == "gpu-b"
        assert res.evict_target is None

    def test_no_free_slots_evicts_min_L_cluster_wide(
        self, cluster: ClusterConfig, redis_client,
    ) -> None:
        _mark_alive(redis_client, ["gpu-a", "gpu-b"])
        svc = _StubPlacementService(
            cluster, redis_client,
            free_gpu={"gpu-a": 0, "gpu-b": 0},
            idle_victims={
                "gpu-a": [("expensive", 100, 1.0)],
                "gpu-b": [("cheap", 3, 1.0)],
            },
        )
        svc._policy = "hitfirst"
        res = svc.place_gpu(PlacementRequest(session_id="s1"))
        assert res is not None and res.host_id == "gpu-b"
        assert res.evict_target == "cheap"
