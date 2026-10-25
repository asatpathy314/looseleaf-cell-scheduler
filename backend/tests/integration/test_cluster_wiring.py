# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""Batch 1 lab integration smoke: verify the cluster is wired up
correctly without actually running user cells.

These tests touch a live Redis + live Ray cluster + live zygote HTTP
server and assume the bringup scripts have already been run on every
host in ``LOOSELEAF_LAB_HOSTS``. Each test checks one load-bearing link
in the multi-host path so failures point at a specific broken piece
rather than "the cluster is broken somehow".

Expected failure signals (what each test catches):

- ``test_redis_has_heartbeat_for_every_host``
    HostAgent isn't running on a host, or its heartbeat key doesn't
    match the PlacementService key template.
- ``test_arena_actor_alive_on_every_host``
    Ray raylet on a host didn't advertise the ``host_<id>`` resource,
    or the actor crashed in ``__init__`` (bad hugetlbfs mount, import
    error, etc.).
- ``test_zygote_score_endpoint_answers_on_every_host``
    Zygote container isn't up or isn't routable.
- ``test_gpu_pool_device_list_populated``
    ``initialize_pool`` never ran on a host, or the Redis prefix env
    differs between hosts.
- ``test_placement_picks_a_live_host``
    One of the above is broken — placement still returns *something*
    but not necessarily a sensible pick.
"""
from __future__ import annotations

import time
from typing import Sequence

import httpx
import pytest


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _heartbeat_key(host_id: str) -> str:
    from looseleaf_backend.placement import HEARTBEAT_KEY_FMT
    return HEARTBEAT_KEY_FMT.format(host_id=host_id)


def _host_id_from_ip(redis_client, ip: str, lab_hosts: Sequence[str]) -> str:
    """Map an IP back to its host_id by scanning ClusterConfig or
    heartbeats. The integration suite's LOOSELEAF_LAB_HOSTS is a list of
    IPs, but all internal keys use host_id — we need the mapping."""
    # Strategy: read cluster config from Redis (HostAgent publishes it,
    # or the bringup scripts ensure it's there). Fall back to assuming
    # host_id == last IP octet for simple labs.
    import json
    raw = redis_client.get("looseleaf:cluster_config")
    if raw:
        cfg = json.loads(raw)
        for h in cfg.get("hosts", []):
            if h.get("fqdn") == ip:
                return h["host_id"]
    # Fallback: assume host_id derivable from position in the lab list.
    idx = lab_hosts.index(ip)
    return ["server", "gpu-a", "gpu-b", "gpu-c", "cpu-a", "cpu-b"][idx]


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #


class TestClusterWiring:
    """Each test pins one wiring invariant. A green run means the lab
    is ready for real E2E workload tests (Batch 2)."""

    def test_redis_has_heartbeat_for_every_host(
        self, redis_client, lab_hosts: Sequence[str],
    ) -> None:
        """HostAgent on every host should be writing a heartbeat key to
        Redis (TTL ~5s). Missing = that host's agent isn't running or
        can't reach Redis."""
        from looseleaf_backend.cluster_config import ClusterConfig
        cluster = ClusterConfig.load()
        host_ids = cluster.host_ids()
        missing = []
        for hid in host_ids:
            if not redis_client.exists(_heartbeat_key(hid)):
                missing.append(hid)
        assert not missing, (
            f"hosts missing heartbeat in Redis: {missing}. "
            f"Check HostAgent is running on each host."
        )

    def test_arena_actor_alive_on_every_host(
        self, ray_session, lab_hosts: Sequence[str],
    ) -> None:
        """Every host declared in the cluster config should have a
        running ArenaOwnerActor pinned to it. The bringup script's
        post-``ray start`` warmup creates it eagerly."""
        from looseleaf_backend.cluster_config import ClusterConfig
        from looseleaf_backend.arena_actor import get_arena_actor

        cluster = ClusterConfig.load()
        results: dict[str, object] = {}
        for host in cluster.hosts.values():
            hid = host.host_id
            try:
                actor = get_arena_actor(hid)
                returned_hid = ray_session.get(
                    actor.host_id.remote(), timeout=5,
                )
                results[hid] = returned_hid
            except Exception as exc:
                results[hid] = f"ERROR: {exc}"

        # Every host should respond with its own host_id.
        bad = {
            hid: got for hid, got in results.items()
            if got != hid
        }
        assert not bad, (
            f"arena actor check failed: {bad}. "
            f"Check ``ray list actors`` on each host for arena_owner_*."
        )

    def test_zygote_score_endpoint_answers_on_every_host(
        self, lab_hosts: Sequence[str], zygote_port: int,
    ) -> None:
        """Phase 4 placement probes ``/zygote_score`` on each candidate
        GPU host. Must return 200 even with empty required_packages
        (base-tier score ``(0, 0)``).

        Only GPU-role hosts run a zygote — CPU-only hosts have no
        zygote container, so probing them would fail with connection
        refused even on a healthy cluster.
        """
        from looseleaf_backend.cluster_config import ClusterConfig
        cluster = ClusterConfig.load()
        gpu_hosts = list(cluster.gpu_hosts())
        if not gpu_hosts:
            pytest.skip("cluster has no GPU host configured")
        failures = []
        with httpx.Client(timeout=2.0) as client:
            for host in gpu_hosts:
                ip = host.fqdn
                url = f"http://{ip}:{zygote_port}/zygote_score"
                try:
                    resp = client.post(
                        url, json={"required_packages": []},
                    )
                    if resp.status_code != 200:
                        failures.append(
                            f"{host.host_id}@{ip}: HTTP {resp.status_code}",
                        )
                        continue
                    body = resp.json()
                    if not body.get("ok"):
                        failures.append(
                            f"{host.host_id}@{ip}: ok=False body={body}"
                        )
                except Exception as exc:
                    failures.append(
                        f"{host.host_id}@{ip}: "
                        f"{type(exc).__name__}: {exc}"
                    )
        assert not failures, (
            f"zygote /zygote_score unreachable on: {failures}. "
            f"Check zygote container is running + port {zygote_port} is open."
        )

    def test_gpu_pool_device_list_populated(
        self, redis_client, lab_hosts: Sequence[str],
    ) -> None:
        """GPU hosts' pool:devices:available list must be non-empty —
        otherwise ``initialize_pool`` never ran, and placement's
        capacity filter will reject every GPU host."""
        from looseleaf_backend.cluster_config import ClusterConfig
        prefix = "looseleaf:gpu"  # code constant (09-config-contract 1.3)
        cluster = ClusterConfig.load()
        gpu_hosts = cluster.gpu_hosts()
        if not gpu_hosts:
            pytest.skip("cluster has no GPU hosts configured")
        failures = []
        for host in gpu_hosts:
            key = f"{prefix}:host:{host.host_id}:pool:devices:available"
            n = int(redis_client.llen(key) or 0)
            if n == 0:
                failures.append(f"{host.host_id}: 0 devices at {key}")
        assert not failures, (
            f"GPU device pools empty: {failures}. "
            f"Check start_host.sh ran initialize_pool() on each host "
            f"(it dispatches start_server_services.sh on the server and "
            f"start_raylet.sh + start_zygote.sh on worker hosts)."
        )

    def test_placement_picks_a_live_host(
        self, redis_client,
    ) -> None:
        """End-to-end placement sanity: fresh session, no affinity, no
        pre-warmed zygote → placement should still pick SOME alive
        GPU host. Proves the 4-step decision tree runs end-to-end
        against the live cluster."""
        from looseleaf_backend.cluster_config import ClusterConfig
        from looseleaf_backend.placement import (
            PlacementRequest, PlacementService,
        )
        cluster = ClusterConfig.load()
        gpu_hosts = {h.host_id for h in cluster.gpu_hosts()}
        if not gpu_hosts:
            pytest.skip("cluster has no GPU hosts configured")

        svc = PlacementService(cluster, redis_client)
        # Use a timestamped session_id so multiple test runs don't collide.
        sid = f"smoke-{int(time.time() * 1000)}"
        res = svc.place_gpu(PlacementRequest(session_id=sid))
        assert res is not None, (
            "place_gpu returned None — either no heartbeats (run "
            "HostAgent) or capacity filter rejected everyone "
            "(check free_gpu_count on each host)."
        )
        assert res.host_id in gpu_hosts, (
            f"place_gpu picked {res.host_id}, not in cluster GPU "
            f"hosts {gpu_hosts}"
        )
