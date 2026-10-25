# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""Per-host pool / manager registries.

The looseleaf-server process runs a single `CpuPoolRegistry`,
`GpuPoolRegistry` and `ZygoteManagerRegistry` — each a
``dict[host_id, ...]`` built from the cluster config. Callers that
previously used singleton ``RedisCpuPool.from_env()`` /
``RedisGpuPool.from_env()`` go through these registries so they route
requests to the correct host's state.

Worker processes (CPU worker containers, zygote-forked GPU workers) do
**not** use these registries; they construct exactly one pool for their
own host via the existing ``from_env()`` (which reads
``LOOSELEAF_HOST_ID``).
"""
from __future__ import annotations

import os
import threading
from typing import Any, Optional

from looseleaf_backend.cluster_config import (
    ClusterConfig,
    HostConfig,
)
from looseleaf_backend.cpu_pool import CpuPoolConfig, RedisCpuPool
from looseleaf_backend.gpu_pool import GpuPoolConfig, RedisGpuPool
from looseleaf_backend.host_config import HostLocalConfig
from looseleaf_backend.zygote_pool import ZygoteWorkerManager


def _shared_redis_client() -> Any:
    """One Redis client shared across all per-host pools in this process.

    All pools talk to the same Redis instance (keys are what distinguish
    hosts), so there is no reason to open multiple connections.
    """
    from looseleaf_backend._redis import client_from_env

    # blocking=True: pools BLPOP through this client (ready waits,
    # transition-done waits) with their own server-side timeouts.
    return client_from_env(blocking=True)


def _cpu_pool_for_host(
    client: Any,
    host: HostConfig,
    local: Optional[HostLocalConfig] = None,
) -> RedisCpuPool:
    """Build a CpuPool wrapper for ``host``.

    Two modes, picked by whether this is the looseleaf-server's own host:

    - LOCAL (``local.host_id == host.host_id``): ports / container_port
      come from ``local.cpu``; ``host_agent_url`` is left empty so
      ``acquire`` uses the local ``CpuContainerManager`` to docker-run
      directly. No HTTP RPC overhead for same-machine sessions.

    - REMOTE: looseleaf-server has no docker access on the remote host, so
      ``acquire`` must RPC to that host's HostAgent. ``host_agent_url``
      is propagated from cluster.json. ports / container_port aren't
      used (the remote HostAgent owns its own port pool).
    """
    prefix = "looseleaf:cpu"  # code constant (09-config-contract 1.3)

    is_local = (
        local is not None
        and local.host_id == host.host_id
        and local.cpu is not None
    )
    worker_ports: tuple[int, ...] = ()
    container_port = 9100
    host_agent_url = ""
    if is_local:
        # local is non-None and local.cpu is non-None per ``is_local``.
        assert local is not None and local.cpu is not None
        worker_ports = local.cpu.worker_ports
        container_port = local.cpu.container_port
    else:
        host_agent_url = host.host_agent_url

    return RedisCpuPool(
        redis_client=client,
        config=CpuPoolConfig(
            prefix=prefix,
            worker_host=host.fqdn,
            container_port=container_port,
            worker_ports=worker_ports,
            host_id=host.host_id,
            host_agent_url=host_agent_url,
        ),
    )


def _gpu_pool_for_host(
    client: Any,
    host: HostConfig,
    local: Optional[HostLocalConfig] = None,
) -> RedisGpuPool:
    """Build a GpuPool wrapper for ``host``.

    Same split as :func:`_cpu_pool_for_host`: full device/port config
    when this is the local host; stub when remote.
    """
    prefix = "looseleaf:gpu"  # code constant (09-config-contract 1.3)

    devices: tuple[str, ...] = ()
    worker_ports: tuple[int, ...] = ()
    container_port = 9000
    if (
        local is not None
        and local.host_id == host.host_id
        and local.gpu is not None
    ):
        devices = local.gpu.devices
        worker_ports = local.gpu.worker_ports
        container_port = local.gpu.container_port

    return RedisGpuPool(
        redis_client=client,
        config=GpuPoolConfig(
            prefix=prefix,
            devices=devices,
            worker_host=host.fqdn,
            container_port=container_port,
            worker_ports=worker_ports,
            host_id=host.host_id,
        ),
    )


def _zygote_manager_for_host(host: HostConfig) -> ZygoteWorkerManager:
    prefix = os.getenv(
        "LOOSELEAF_ZYGOTE_NAME_PREFIX", "looseleaf-zygote"
    )
    timeout = float(os.getenv("LOOSELEAF_ZYGOTE_TIMEOUT", "30"))
    data_root = os.getenv("LOOSELEAF_DATA_ROOT", "")
    mount_config: dict[str, list[str]] = {}
    config_path = os.getenv("LOOSELEAF_MOUNT_CONFIG", "")
    if config_path and os.path.isfile(config_path):
        import json

        try:
            with open(config_path) as f:
                mount_config = json.load(f)
        except Exception:
            mount_config = {}
    return ZygoteWorkerManager(
        zygote_url=host.zygote_url,
        name_prefix=prefix,
        timeout=timeout,
        data_root=data_root,
        mount_config=mount_config,
        host_id=host.host_id,
    )


class CpuPoolRegistry:
    def __init__(self, cluster: ClusterConfig, client: Any) -> None:
        self._cluster = cluster
        # Load THIS machine's host.json once so the local host's pool
        # gets real ports/container_port. Remote hosts' pools get
        # stub configs; their actual state is observed via Redis.
        local = HostLocalConfig.try_load()
        self._pools: dict[str, RedisCpuPool] = {
            h.host_id: _cpu_pool_for_host(client, h, local=local)
            for h in cluster.cpu_hosts()
        }

    def for_host(self, host_id: str) -> RedisCpuPool:
        pool = self._pools.get(host_id)
        if pool is None:
            known = ", ".join(sorted(self._pools.keys())) or "(none)"
            raise KeyError(
                f"No CPU pool for host {host_id!r}; known: {known}"
            )
        return pool

    def all_hosts(self) -> list[str]:
        return list(self._pools.keys())

    def all_pools(self) -> list[RedisCpuPool]:
        return list(self._pools.values())


class GpuPoolRegistry:
    def __init__(self, cluster: ClusterConfig, client: Any) -> None:
        self._cluster = cluster
        local = HostLocalConfig.try_load()
        self._pools: dict[str, RedisGpuPool] = {
            h.host_id: _gpu_pool_for_host(client, h, local=local)
            for h in cluster.gpu_hosts()
        }

    def for_host(self, host_id: str) -> RedisGpuPool:
        pool = self._pools.get(host_id)
        if pool is None:
            known = ", ".join(sorted(self._pools.keys())) or "(none)"
            raise KeyError(
                f"No GPU pool for host {host_id!r}; known: {known}"
            )
        return pool

    def all_hosts(self) -> list[str]:
        return list(self._pools.keys())

    def all_pools(self) -> list[RedisGpuPool]:
        return list(self._pools.values())


class ZygoteManagerRegistry:
    def __init__(self, cluster: ClusterConfig) -> None:
        self._cluster = cluster
        self._managers: dict[str, ZygoteWorkerManager] = {
            h.host_id: _zygote_manager_for_host(h)
            for h in cluster.gpu_hosts()
        }

    def for_host(self, host_id: str) -> ZygoteWorkerManager:
        mgr = self._managers.get(host_id)
        if mgr is None:
            known = ", ".join(sorted(self._managers.keys())) or "(none)"
            raise KeyError(
                f"No zygote manager for host {host_id!r}; known: {known}"
            )
        return mgr

    def all_hosts(self) -> list[str]:
        return list(self._managers.keys())


# ---------------------------------------------------------------------
# Module singletons
#
# Constructed lazily on first access so tests and import-time callers do
# not fail if Redis / cluster config is not yet configured.
# ---------------------------------------------------------------------

_lock = threading.Lock()
_cluster: Optional[ClusterConfig] = None
_cpu_registry: Optional[CpuPoolRegistry] = None
_gpu_registry: Optional[GpuPoolRegistry] = None
_zygote_registry: Optional[ZygoteManagerRegistry] = None
_redis_client: Any = None


def _ensure_cluster() -> ClusterConfig:
    global _cluster
    with _lock:
        if _cluster is None:
            _cluster = ClusterConfig.load()
        return _cluster


def _ensure_client() -> Any:
    global _redis_client
    with _lock:
        if _redis_client is None:
            _redis_client = _shared_redis_client()
        return _redis_client


def get_cluster() -> ClusterConfig:
    return _ensure_cluster()


def get_cpu_registry() -> CpuPoolRegistry:
    global _cpu_registry
    with _lock:
        if _cpu_registry is None:
            cluster = _cluster or ClusterConfig.load()
            _cpu_registry = CpuPoolRegistry(
                cluster, _redis_client or _shared_redis_client()
            )
        return _cpu_registry


def get_gpu_registry() -> GpuPoolRegistry:
    global _gpu_registry
    with _lock:
        if _gpu_registry is None:
            cluster = _cluster or ClusterConfig.load()
            _gpu_registry = GpuPoolRegistry(
                cluster, _redis_client or _shared_redis_client()
            )
        return _gpu_registry


def get_zygote_registry() -> ZygoteManagerRegistry:
    global _zygote_registry
    with _lock:
        if _zygote_registry is None:
            cluster = _cluster or ClusterConfig.load()
            _zygote_registry = ZygoteManagerRegistry(cluster)
        return _zygote_registry


def _reset_registries_for_test() -> None:
    """Clear all cached singletons. For use in test tearDown only."""
    global _cluster, _cpu_registry, _gpu_registry
    global _zygote_registry, _redis_client
    with _lock:
        _cluster = None
        _cpu_registry = None
        _gpu_registry = None
        _zygote_registry = None
        _redis_client = None


__all__ = [
    "CpuPoolRegistry",
    "GpuPoolRegistry",
    "ZygoteManagerRegistry",
    "get_cluster",
    "get_cpu_registry",
    "get_gpu_registry",
    "get_zygote_registry",
]
