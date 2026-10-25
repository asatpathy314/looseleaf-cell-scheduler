# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""Tests for host_registry.py.

Verifies registries build correctly from ClusterConfig and produce
distinct per-host pools / managers with host_id wired through.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterator

import pytest

fakeredis = pytest.importorskip("fakeredis")

from looseleaf_backend import host_registry
from looseleaf_backend.cluster_config import ClusterConfig


@pytest.fixture()
def clean_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for key in list(os.environ):
        if key.startswith("LOOSELEAF_"):
            monkeypatch.delenv(key, raising=False)
    host_registry._reset_registries_for_test()
    yield
    host_registry._reset_registries_for_test()


@pytest.fixture()
def multi_host_config(
    clean_env: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = tmp_path / "cluster.json"
    p.write_text(json.dumps({
        "hosts": [
            {
                "host_id": "gpu-a",
                "fqdn": "10.0.0.1",
                "zygote_url": "http://10.0.0.1:8999",
                "host_agent_url": "http://10.0.0.1:8097",
                "gpu": {
                    "devices": ["0", "1"],
                    "worker_ports": [9000, 9001],
                    "pool_size": 2,
                },
                "cpu": {
                    "worker_ports": [9100, 9101],
                },
            },
            {
                "host_id": "gpu-b",
                "fqdn": "10.0.0.2",
                "zygote_url": "http://10.0.0.2:8999",
                "gpu": {
                    "devices": ["0"],
                    "worker_ports": [9000],
                },
            },
            {
                "host_id": "cpu-a",
                "fqdn": "10.0.0.3",
                "host_agent_url": "http://10.0.0.3:8097",
                "cpu": {
                    "worker_ports": [9100, 9101, 9102],
                },
            },
        ],
    }))
    monkeypatch.setenv("LOOSELEAF_CLUSTER_CONFIG", str(p))


def _with_fake_redis(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace the shared redis client with a FakeRedis."""
    client = fakeredis.FakeRedis()
    monkeypatch.setattr(
        host_registry, "_shared_redis_client", lambda: client
    )


class TestGpuRegistry:
    def test_contains_only_gpu_hosts(
        self,
        multi_host_config: None,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _with_fake_redis(monkeypatch)
        reg = host_registry.get_gpu_registry()
        assert set(reg.all_hosts()) == {"gpu-a", "gpu-b"}
        assert "cpu-a" not in reg.all_hosts()

    def test_for_host_returns_host_scoped_pool(
        self,
        multi_host_config: None,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _with_fake_redis(monkeypatch)
        reg = host_registry.get_gpu_registry()
        pool_a = reg.for_host("gpu-a")
        pool_b = reg.for_host("gpu-b")
        # Distinct namespaces
        assert ":host:gpu-a:" in pool_a._init_key()
        assert ":host:gpu-b:" in pool_b._init_key()
        # Session keys stay cross-host (no :host: segment for sessions)
        assert ":host:" not in pool_a._session_key("sess-1")

    def test_for_host_unknown_raises(
        self,
        multi_host_config: None,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _with_fake_redis(monkeypatch)
        reg = host_registry.get_gpu_registry()
        with pytest.raises(KeyError):
            reg.for_host("gpu-zzz")


class TestCpuRegistry:
    def test_contains_only_cpu_hosts(
        self,
        multi_host_config: None,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _with_fake_redis(monkeypatch)
        reg = host_registry.get_cpu_registry()
        assert set(reg.all_hosts()) == {"gpu-a", "cpu-a"}
        # gpu-b has no cpu section
        assert "gpu-b" not in reg.all_hosts()

    def test_pools_are_host_scoped(
        self,
        multi_host_config: None,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _with_fake_redis(monkeypatch)
        reg = host_registry.get_cpu_registry()
        pool_a = reg.for_host("cpu-a")
        assert ":host:cpu-a:" in pool_a._init_key()
        # Lease and container keys also host-scoped
        assert ":host:cpu-a:" in pool_a._lease_key("c1")
        assert ":host:cpu-a:" in pool_a._container_port_key("c1")


class TestZygoteRegistry:
    def test_one_manager_per_gpu_host(
        self,
        multi_host_config: None,
    ) -> None:
        reg = host_registry.get_zygote_registry()
        assert set(reg.all_hosts()) == {"gpu-a", "gpu-b"}
        mgr_a = reg.for_host("gpu-a")
        mgr_b = reg.for_host("gpu-b")
        assert mgr_a._zygote_url == "http://10.0.0.1:8999"
        assert mgr_b._zygote_url == "http://10.0.0.2:8999"
        assert mgr_a._host_id == "gpu-a"
        assert mgr_b._host_id == "gpu-b"


class TestSingleHostViaJson:
    def test_one_entry_json_yields_single_host_registries(
        self,
        clean_env: None,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Single-host deployment uses the same JSON format, one entry."""
        p = tmp_path / "cluster.json"
        p.write_text(json.dumps({
            "hosts": [{
                "host_id": "local",
                "fqdn": "127.0.0.1",
                "zygote_url": "http://127.0.0.1:8999",
                "host_agent_url": "http://127.0.0.1:8097",
                "gpu": {"devices": ["0"], "worker_ports": [9000]},
                "cpu": {"worker_ports": [9100]},
            }],
        }))
        monkeypatch.setenv(
            "LOOSELEAF_CLUSTER_CONFIG", str(p)
        )
        _with_fake_redis(monkeypatch)
        gpu_reg = host_registry.get_gpu_registry()
        cpu_reg = host_registry.get_cpu_registry()
        assert gpu_reg.all_hosts() == ["local"]
        assert cpu_reg.all_hosts() == ["local"]


class TestAllPoolsIsolation:
    def test_two_host_pools_share_redis_without_collision(
        self,
        multi_host_config: None,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Two GPU hosts on same fakeredis scope their Redis keys
        separately by host_id.

        Post-refactor, the server-side registry no longer holds remote
        hosts' port lists (those live on each host's own host.json and
        are published to Redis by that host's bringup). This test only
        asserts the Redis key SEPARATION contract — actual port
        publication is exercised per-host in test_gpu_pool."""
        _with_fake_redis(monkeypatch)
        reg = host_registry.get_gpu_registry()
        pool_a = reg.for_host("gpu-a")
        pool_b = reg.for_host("gpu-b")
        # Same Redis client, different host scopes.
        assert pool_a._redis is pool_b._redis
        assert ":host:gpu-a:" in pool_a._available_port_key()
        assert ":host:gpu-b:" in pool_b._available_port_key()
        assert ":host:gpu-a:" in pool_a._available_device_key()
        assert ":host:gpu-b:" in pool_b._available_device_key()
