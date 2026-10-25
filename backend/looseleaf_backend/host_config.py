# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""Per-machine local config for the serverless platform.

Every machine in the cluster has a ``config/host.json`` describing its
**own** hardware / ports / paths:

    {
      "host_id": "gpu-iad1",
      "gpu": {
        "devices": ["0", "1"],
        "worker_ports": [9000, 9001],
        "container_port": 9000
      },
      "cpu": {
        "worker_ports": [9100, 9101],
        "container_port": 9100
      },
      "arena_pool": {
        "path": "/mnt/hugepages/global_pool.bin",
        "size_gib": 64
      }
    }

Only facts about THIS specific machine belong here. The cluster-wide
topology (host_id ↔ fqdn, roles) lives in ``cluster.json``
(``cluster_config.py``).

Purpose split:

- **cluster.json** (identical on every host): *who* is in the cluster
  and *what roles* they play. Tiny, rarely changes. Source of truth
  for cross-host discovery.
- **host.json** (per-machine): *what hardware this machine has and
  which ports it owns*. Used at bringup by the local pool containers
  to publish device/port state to Redis. Never read by remote machines.

Remote hosts observe each other's ports/devices via the Redis state
each host's pool publishes at ``initialize_pool`` time
(``pool:devices:available`` / ``pool:ports:available`` LISTs, keyed
by host_id). Thus changing another machine's ``host.json`` never
invalidates this machine's process — the change propagates through
Redis the next time that machine boots.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass(frozen=True)
class GpuHostConfig:
    """This host's local GPU hardware."""
    devices: tuple[str, ...] = ()
    worker_ports: tuple[int, ...] = ()
    container_port: int = 9000


@dataclass(frozen=True)
class CpuHostConfig:
    """This host's local CPU worker setup."""
    worker_ports: tuple[int, ...] = ()
    container_port: int = 9100


@dataclass(frozen=True)
class ArenaPoolConfig:
    """Single host-wide hugetlbfs pool backing
    ``ArenaOwnerActor.pool_*``. See ``ARENA_POOL_DESIGN.md`` §3.1.
    Optional; when absent, ``arena.bin`` per-session legacy path is used.
    """
    path: str = "/mnt/hugepages/global_pool.bin"
    size_gib: int = 64

    def size_bytes(self) -> int:
        return self.size_gib * (1 << 30)


@dataclass(frozen=True)
class HostLocalConfig:
    """Local hardware / port config for this machine.

    Read by bringup scripts and by pool constructors on this host.
    Never read from / about a remote host — that information flows
    through Redis state.
    """

    host_id: str
    gpu: Optional[GpuHostConfig] = None
    cpu: Optional[CpuHostConfig] = None
    arena_pool: Optional[ArenaPoolConfig] = None

    @classmethod
    def load(cls, path: Optional[str] = None) -> HostLocalConfig:
        """Load ``config/host.json``.

        Resolution order for the path:
          1. Explicit ``path`` argument.
          2. ``$LOOSELEAF_HOST_CONFIG`` env.
          3. ``<project_root>/config/host.json``.
        """
        resolved = path or os.environ.get(
            "LOOSELEAF_HOST_CONFIG", "",
        ).strip()
        if not resolved:
            # Match the default layout the bringup scripts assume:
            # <backend>/config/host.json, one level above this package
            # (scripts resolve PROJECT_ROOT the same way).
            module_dir = os.path.dirname(os.path.abspath(__file__))
            project_root = os.path.abspath(os.path.join(module_dir, ".."))
            resolved = os.path.join(project_root, "config", "host.json")
        if not os.path.isfile(resolved):
            raise FileNotFoundError(
                f"host config not found at {resolved!r}; create it with "
                f"{{\"host_id\": \"...\", \"gpu\": {{...}}, \"cpu\": {{...}}}}"
            )
        with open(resolved) as f:
            raw = json.load(f)
        return _parse(raw, source=resolved)

    @classmethod
    def try_load(
        cls, path: Optional[str] = None,
    ) -> Optional[HostLocalConfig]:
        """Like ``load`` but returns None (instead of raising) when the
        file is missing. Used by the server-side looseleaf-server process
        which doesn't need host.json for remote pool access — it only
        needs it to initialize the LOCAL pool at bringup time."""
        try:
            return cls.load(path)
        except FileNotFoundError:
            return None


def _parse(raw: Any, *, source: str) -> HostLocalConfig:
    if not isinstance(raw, dict):
        raise ValueError(
            f"host config {source!r}: top-level must be an object"
        )
    host_id = raw.get("host_id")
    if not isinstance(host_id, str) or not host_id:
        raise ValueError(
            f"host config {source!r}: 'host_id' required"
        )

    gpu: Optional[GpuHostConfig] = None
    gpu_entry = raw.get("gpu")
    if gpu_entry is not None:
        if not isinstance(gpu_entry, dict):
            raise ValueError(
                f"host config {source!r}: 'gpu' must be an object"
            )
        devs = gpu_entry.get("devices", [])
        if devs and not isinstance(devs, list):
            raise ValueError(
                f"host config {source!r}: 'gpu.devices' must be a list"
            )
        ports = gpu_entry.get("worker_ports", [])
        if ports and not isinstance(ports, list):
            raise ValueError(
                f"host config {source!r}: 'gpu.worker_ports' must be a list"
            )
        device_tuple = tuple(str(d) for d in devs)
        port_tuple = tuple(int(p) for p in ports)
        gpu = GpuHostConfig(
            devices=device_tuple,
            worker_ports=port_tuple,
            container_port=int(gpu_entry.get("container_port", 9000)),
        )

    cpu: Optional[CpuHostConfig] = None
    cpu_entry = raw.get("cpu")
    if cpu_entry is not None:
        if not isinstance(cpu_entry, dict):
            raise ValueError(
                f"host config {source!r}: 'cpu' must be an object"
            )
        ports = cpu_entry.get("worker_ports", [])
        if ports and not isinstance(ports, list):
            raise ValueError(
                f"host config {source!r}: 'cpu.worker_ports' must be a list"
            )
        cpu = CpuHostConfig(
            worker_ports=tuple(int(p) for p in ports),
            container_port=int(cpu_entry.get("container_port", 9100)),
        )

    arena_pool: Optional[ArenaPoolConfig] = None
    pool_entry = raw.get("arena_pool")
    if pool_entry is not None:
        if not isinstance(pool_entry, dict):
            raise ValueError(
                f"host config {source!r}: 'arena_pool' must be an object"
            )
        path = pool_entry.get("path", "/mnt/hugepages/global_pool.bin")
        if not isinstance(path, str) or not path:
            raise ValueError(
                f"host config {source!r}: 'arena_pool.path' must be non-empty string"
            )
        try:
            size_gib = int(pool_entry.get("size_gib", 64))
        except (TypeError, ValueError):
            raise ValueError(
                f"host config {source!r}: 'arena_pool.size_gib' must be int"
            )
        if size_gib <= 0:
            raise ValueError(
                f"host config {source!r}: 'arena_pool.size_gib' must be positive"
            )
        arena_pool = ArenaPoolConfig(path=path, size_gib=size_gib)

    return HostLocalConfig(
        host_id=host_id, gpu=gpu, cpu=cpu, arena_pool=arena_pool,
    )


__all__ = [
    "ArenaPoolConfig",
    "CpuHostConfig",
    "GpuHostConfig",
    "HostLocalConfig",
]
