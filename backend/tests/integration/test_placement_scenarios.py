# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""Phase 4 placement-policy scenario tests against the live cluster.

Existing ``test_cluster_wiring.test_placement_picks_a_live_host`` only
proves placement returns *some* alive host. These tests exercise the
specific decision-tree branches:

- ``test_place_gpu_affinity_prefers_last_home``: with
  ``gpu_arena_last_home`` set, placement returns that host even when
  another GPU host has more free capacity.
- ``test_place_cpu_sticks_to_first_pick``: a session bound to one CPU
  host (cpu_worker_host key) is returned by every subsequent
  ``place_cpu`` call — never re-placed.
- ``test_place_gpu_skips_dead_host``: simulate a dead host (delete its
  heartbeat) and verify placement no longer returns it.

These tests do not actually spawn workers — they manipulate Redis
state directly and call ``PlacementService`` methods, which is the
right level for "does the policy make the right choice given a known
input state".
"""
from __future__ import annotations

import time
import uuid
from typing import Sequence

import pytest


# --------------------------------------------------------------------------- #
# Helpers / fixtures
# --------------------------------------------------------------------------- #


def _heartbeat_key(host_id: str) -> str:
    from looseleaf_backend.placement import HEARTBEAT_KEY_FMT
    return HEARTBEAT_KEY_FMT.format(host_id=host_id)


def _gpu_home_key(sid: str) -> str:
    from looseleaf_backend.placement import (
        SESSION_GPU_HOME_KEY_FMT,
    )
    return SESSION_GPU_HOME_KEY_FMT.format(sid=sid)


def _cpu_home_key(sid: str) -> str:
    from looseleaf_backend.placement import (
        SESSION_CPU_HOME_KEY_FMT,
    )
    return SESSION_CPU_HOME_KEY_FMT.format(sid=sid)


@pytest.fixture(scope="session")
def cluster_obj():
    from looseleaf_backend.cluster_config import ClusterConfig
    return ClusterConfig.load()


@pytest.fixture(scope="session")
def gpu_host_ids(cluster_obj) -> tuple[str, ...]:
    return tuple(h.host_id for h in cluster_obj.gpu_hosts())


@pytest.fixture(scope="session")
def cpu_host_ids(cluster_obj) -> tuple[str, ...]:
    return tuple(h.host_id for h in cluster_obj.cpu_hosts())


@pytest.fixture()
def placement_service(cluster_obj, redis_client):
    from looseleaf_backend.placement import PlacementService
    return PlacementService(cluster_obj, redis_client)


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #


class TestPlacementGpuAffinity:

    def test_affinity_prefers_last_home(
        self,
        placement_service,
        redis_client,
        gpu_host_ids: tuple[str, ...],
    ) -> None:
        """If ``gpu_arena_last_home`` is set to a host that's alive
        and has free capacity, place_gpu must return it regardless of
        zygote-tier scoring or load on other hosts. Catches Phase 4
        affinity-skip regressions."""
        from looseleaf_backend.placement import PlacementRequest

        if not gpu_host_ids:
            pytest.skip("no GPU hosts in cluster")
        # Pick the LAST one so it isn't accidentally selected by the
        # hash-tiebreak fallback for our session id.
        target = gpu_host_ids[-1]

        sid = f"plc-affinity-{uuid.uuid4().hex[:12]}"
        home_key = _gpu_home_key(sid)
        try:
            redis_client.set(home_key, target.encode())
            res = placement_service.place_gpu(
                PlacementRequest(session_id=sid),
            )
            assert res is not None, "placement returned None"
            assert res.host_id == target, (
                f"affinity ignored: got {res.host_id} reason={res.reason} "
                f"target={target}"
            )
            assert res.reason == "affinity", (
                f"reason should be 'affinity', got {res.reason!r}"
            )
        finally:
            redis_client.delete(home_key)

    def test_affinity_falls_through_when_last_home_dead(
        self,
        placement_service,
        redis_client,
        gpu_host_ids: tuple[str, ...],
    ) -> None:
        """If last_home is recorded but the host is dead (no heartbeat),
        placement must NOT return it — must re-rank live hosts."""
        from looseleaf_backend.placement import PlacementRequest

        if len(gpu_host_ids) < 1:
            pytest.skip("no GPU hosts")
        # Use a fake host_id that's not in the cluster — guaranteed
        # "dead" (no heartbeat ever published).
        ghost = f"ghost-{uuid.uuid4().hex[:8]}"
        sid = f"plc-deadaffinity-{uuid.uuid4().hex[:12]}"
        home_key = _gpu_home_key(sid)
        try:
            redis_client.set(home_key, ghost.encode())
            res = placement_service.place_gpu(
                PlacementRequest(session_id=sid),
            )
            assert res is not None, (
                "placement returned None on dead-affinity fallthrough"
            )
            assert res.host_id != ghost, (
                f"placement returned dead/non-existent host {ghost!r}"
            )
            assert res.host_id in gpu_host_ids, (
                f"placement returned non-cluster host {res.host_id!r}"
            )
            assert res.reason != "affinity", (
                f"reason should NOT be 'affinity' (last_home was dead), "
                f"got {res.reason!r}"
            )
        finally:
            redis_client.delete(home_key)


class TestPlacementCpuSticky:

    def test_cpu_binding_is_persistent(
        self,
        placement_service,
        redis_client,
        cpu_host_ids: tuple[str, ...],
    ) -> None:
        """CPU workers are per-session; once placement binds a session
        to a host, every subsequent place_cpu must return that same
        host (no re-hashing, no rebalancing)."""
        from looseleaf_backend.placement import PlacementRequest

        if not cpu_host_ids:
            pytest.skip("no CPU hosts")

        sid = f"plc-cpustick-{uuid.uuid4().hex[:12]}"
        cpu_key = _cpu_home_key(sid)
        try:
            # First call: no binding yet → hash pick.
            res1 = placement_service.place_cpu(
                PlacementRequest(session_id=sid),
            )
            assert res1 is not None
            first_pick = res1.host_id
            assert first_pick in cpu_host_ids

            # Persist the binding (in real flow, RedisCpuPool.acquire
            # writes this; we mimic that step).
            redis_client.set(cpu_key, first_pick.encode())

            # Subsequent calls with the same sid must return the same host.
            for _ in range(3):
                res = placement_service.place_cpu(
                    PlacementRequest(session_id=sid),
                )
                assert res is not None
                assert res.host_id == first_pick, (
                    f"CPU placement re-picked: first={first_pick} now="
                    f"{res.host_id} reason={res.reason}"
                )
                assert res.reason == "affinity", (
                    f"once bound, reason must be 'affinity', got "
                    f"{res.reason!r}"
                )
        finally:
            redis_client.delete(cpu_key)


class TestPlacementLivenessFilter:

    def test_unheartbeat_host_excluded(
        self,
        placement_service,
        redis_client,
        cluster_obj,
    ) -> None:
        """alive_filter must drop any cluster host whose heartbeat key
        is missing. Verifies the placement service relies on the
        liveness signal we built in Phase 1, not just the static
        cluster config.

        Multi-GPU lab: drops one heartbeat, asserts the survivor
        remains alive and the victim is gone.

        Single-GPU lab: dropping the only GPU's heartbeat would leave
        zero alive heartbeats and trigger the bootstrap fallback (which
        deliberately returns the full cluster list so a fresh deployment
        without HostAgents still works). In that case we assert via the
        CPU host instead — drop a CPU heartbeat and verify the alive
        CPU set excludes it (CPU side has 1 host so this needs the
        same workaround unless cluster has 2+ CPU hosts; if so, drop
        one CPU heartbeat instead).
        """
        gpu_hosts = list(cluster_obj.gpu_hosts())
        cpu_hosts = list(cluster_obj.cpu_hosts())
        candidates: list[tuple[str, str, callable]] = []
        # Prefer GPU candidates if we have >=2; otherwise CPU if >=2.
        if len(gpu_hosts) >= 2:
            candidates.append((
                "gpu", gpu_hosts[-1].host_id,
                placement_service.alive_gpu_hosts,
            ))
            survivor_id = gpu_hosts[0].host_id
        elif len(cpu_hosts) >= 2:
            candidates.append((
                "cpu", cpu_hosts[-1].host_id,
                placement_service.alive_cpu_hosts,
            ))
            survivor_id = cpu_hosts[0].host_id
        else:
            pytest.skip(
                "single-host-per-role cluster — dropping the only "
                "heartbeat triggers bootstrap fallback by design"
            )

        role, victim, alive_fn = candidates[0]
        hb_key = _heartbeat_key(victim)
        saved = redis_client.get(hb_key)
        try:
            redis_client.delete(hb_key)
            alive = alive_fn()
            assert victim not in alive, (
                f"{role} placement reported dead host {victim!r} as "
                f"alive: {alive}"
            )
            assert survivor_id in alive, (
                f"survivor {survivor_id!r} dropped from alive set: {alive}"
            )
        finally:
            # Restore heartbeat so subsequent tests + the next real
            # HostAgent tick aren't fighting a missing key.
            if saved is not None:
                redis_client.set(hb_key, saved, ex=30)
