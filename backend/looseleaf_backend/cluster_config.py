# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""Cluster-wide host topology for the serverless platform.

A single JSON file at ``$LOOSELEAF_CLUSTER_CONFIG`` declares every
host the looseleaf-server process can dispatch to: its FQDN (for cross-host
routing), the zygote control-plane URL on that host (if it runs a
zygote), and the **roles** the host plays ("server" / "gpu" / "cpu").

This module intentionally does NOT carry per-host ports / GPU devices /
paths — those are local-hardware concerns and live in per-host
``host.json`` files loaded by ``host_config.HostLocalConfig``.

Separation of concerns:

- ``cluster.json`` (identical on every machine): topology. host_id ↔
  fqdn, and what each host does. Tiny, rarely changes.
- ``host.json`` (per-machine): ports / GPU device IDs / bind paths.
  Each machine owns its own. The host publishes its state to Redis at
  bringup; cluster-wide readers query Redis, not other machines' local
  files.

**One configuration path, regardless of host count.** A single-host dev
deployment writes a one-entry cluster config; a three-GPU-host
production deployment writes a four-entry (1 CPU + 3 GPU) cluster
config. Every process must know its cluster.

Every process (looseleaf server, each zygote, each worker) sets
``$LOOSELEAF_HOST_ID`` to identify itself.
``ClusterConfig.for_self()`` resolves that against the cluster config.

Example cluster config file::

    {
      "hosts": [
        {
          "host_id": "gpu-iad1",
          "fqdn": "10.0.0.2",
          "zygote_url": "http://10.0.0.2:8999",
          "roles": ["server", "gpu", "cpu"]
        },
        {
          "host_id": "gpu-iad0",
          "fqdn": "10.0.0.1",
          "zygote_url": "http://10.0.0.1:8999",
          "roles": ["gpu", "cpu"]
        }
      ]
    }

Exactly one host must have ``"server"`` in its roles.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any


# Known role values. Entries in a host's ``roles`` field outside this
# set are tolerated (forward compat, e.g. future "nvidia-a100") but
# don't carry semantics today.
ROLE_SERVER = "server"
ROLE_GPU = "gpu"
ROLE_CPU = "cpu"


@dataclass(frozen=True)
class HostConfig:
    """Per-host topology entry.

    Carries only cluster-wide-relevant fields: identity (host_id +
    fqdn), zygote URL (for cross-host HTTP from placement probes), and
    roles. Port / device information lives in ``HostLocalConfig`` on
    each machine's own disk.
    """

    host_id: str
    fqdn: str
    zygote_url: str = ""
    host_agent_url: str = ""
    roles: frozenset[str] = field(default_factory=frozenset)

    def is_server(self) -> bool:
        return ROLE_SERVER in self.roles

    def has_gpu(self) -> bool:
        return ROLE_GPU in self.roles

    def has_cpu(self) -> bool:
        return ROLE_CPU in self.roles


@dataclass(frozen=True)
class ClusterConfig:
    hosts: dict[str, HostConfig]

    def get(self, host_id: str) -> HostConfig:
        cfg = self.hosts.get(host_id)
        if cfg is None:
            known = ", ".join(sorted(self.hosts.keys())) or "(none)"
            raise KeyError(
                f"Unknown host_id {host_id!r}; known: {known}"
            )
        return cfg

    def gpu_hosts(self) -> list[HostConfig]:
        return [h for h in self.hosts.values() if h.has_gpu()]

    def cpu_hosts(self) -> list[HostConfig]:
        return [h for h in self.hosts.values() if h.has_cpu()]

    def server_host(self) -> HostConfig:
        """Return the single host tagged with the ``server`` role.

        Raises if zero or multiple hosts claim the role — both are
        cluster misconfigurations the operator should fix explicitly.
        """
        servers = [h for h in self.hosts.values() if h.is_server()]
        if not servers:
            raise ValueError(
                "cluster config: no host has 'server' in its roles"
            )
        if len(servers) > 1:
            ids = ", ".join(sorted(h.host_id for h in servers))
            raise ValueError(
                f"cluster config: multiple server hosts ({ids}); exactly one "
                f"host must carry the 'server' role"
            )
        return servers[0]

    def host_ids(self) -> list[str]:
        return list(self.hosts.keys())

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    @classmethod
    def load(cls) -> ClusterConfig:
        """Load the cluster config from ``$LOOSELEAF_CLUSTER_CONFIG``.

        Hard-fails if the env var is unset. There is no silent
        single-host fallback: multi-host correctness depends on every
        process reading the same topology, and an unset env var is a
        deployment bug we want to surface loudly.
        """
        path = os.getenv("LOOSELEAF_CLUSTER_CONFIG", "").strip()
        if not path:
            raise RuntimeError(
                "LOOSELEAF_CLUSTER_CONFIG is required. "
                "Write a cluster.json describing each host (even if N=1) "
                "and point this env var at it. See "
                "scripts/bringup/templates/ for examples, or "
                "run scripts/bringup/ensure_cluster_config.sh "
                "to generate a single-host default."
            )
        return cls._load_from_file(path)

    @classmethod
    def _load_from_file(cls, path: str) -> ClusterConfig:
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"LOOSELEAF_CLUSTER_CONFIG={path!r} not found"
            )
        with open(path) as f:
            raw = json.load(f)
        if not isinstance(raw, dict):
            raise ValueError(
                f"cluster config {path!r}: expected top-level object"
            )
        hosts_raw = raw.get("hosts")
        if not isinstance(hosts_raw, list):
            raise ValueError(
                f"cluster config {path!r}: 'hosts' must be a list"
            )
        hosts: dict[str, HostConfig] = {}
        for entry in hosts_raw:
            host = _parse_host_entry(entry, source=path)
            if host.host_id in hosts:
                raise ValueError(
                    f"cluster config {path!r}: duplicate host_id "
                    f"{host.host_id!r}"
                )
            hosts[host.host_id] = host
        if not hosts:
            raise ValueError(
                f"cluster config {path!r}: at least one host is required"
            )
        return cls(hosts=hosts)

    # ------------------------------------------------------------------
    # Worker-side self lookup
    # ------------------------------------------------------------------

    @classmethod
    def for_self(cls) -> HostConfig:
        """Return the ``HostConfig`` for this process.

        Hard-fails if ``$LOOSELEAF_HOST_ID`` is unset or if that
        host_id is not in the cluster config. Silent fallback would lead
        to Redis key mismatches across processes that should agree on
        host identity.
        """
        host_id = os.getenv("LOOSELEAF_HOST_ID", "").strip()
        if not host_id:
            raise RuntimeError(
                "LOOSELEAF_HOST_ID is required. Set it to the "
                "host_id this process represents — one of the 'host_id' "
                "values in the cluster config JSON."
            )
        cluster = cls.load()
        return cluster.get(host_id)


def _parse_host_entry(entry: Any, *, source: str) -> HostConfig:
    if not isinstance(entry, dict):
        raise ValueError(
            f"cluster config {source!r}: each host entry must be an object"
        )
    host_id = entry.get("host_id")
    fqdn = entry.get("fqdn")
    if not isinstance(host_id, str) or not host_id:
        raise ValueError(
            f"cluster config {source!r}: host entry missing 'host_id'"
        )
    if not isinstance(fqdn, str) or not fqdn:
        raise ValueError(
            f"cluster config {source!r}: host {host_id!r} missing 'fqdn'"
        )
    zygote_url = str(entry.get("zygote_url", "")).strip()
    host_agent_url = str(entry.get("host_agent_url", "")).strip()

    # Accept both the new ``roles: [...]`` schema and the legacy
    # ``gpu: {...}`` / ``cpu: {...}`` presence-based schema so we don't
    # break existing deployments mid-rollout. Legacy hosts auto-get
    # the roles their sections imply.
    roles_raw = entry.get("roles")
    roles: set[str] = set()
    if isinstance(roles_raw, list):
        for r in roles_raw:
            if isinstance(r, str) and r:
                roles.add(r)
    elif roles_raw is not None:
        raise ValueError(
            f"cluster config {source!r}: host {host_id!r} 'roles' must be "
            "a list of strings"
        )
    if "gpu" in entry:
        roles.add(ROLE_GPU)
    if "cpu" in entry:
        roles.add(ROLE_CPU)

    # zygote_url is per-GPU-host RPC endpoint (zygote container at
    # http://<fqdn>:8999 by default). It is meaningful exactly when the
    # host carries the ``gpu`` role; on CPU-only hosts the field is
    # noise and silently ignored, so reject it loudly to catch
    # misconfigured cluster.json before runtime.
    if ROLE_GPU in roles and not zygote_url:
        raise ValueError(
            f"cluster config {source!r}: host {host_id!r} has role 'gpu' "
            f"but no 'zygote_url' — set it to "
            f"http://{fqdn}:<zygote-port> (default port 8999)"
        )
    if ROLE_GPU not in roles and zygote_url:
        raise ValueError(
            f"cluster config {source!r}: host {host_id!r} has 'zygote_url' "
            f"but no 'gpu' role — zygote only runs on GPU hosts; either add "
            f"'gpu' to roles or remove zygote_url"
        )

    # host_agent_url is the per-host RPC endpoint looseleaf-server uses to
    # ask this host's HostAgent to docker-run / docker-rm CPU worker
    # containers on demand. Required iff the host carries the ``cpu``
    # role; meaningless on hosts without it. Symmetric to zygote_url.
    if ROLE_CPU in roles and not host_agent_url:
        raise ValueError(
            f"cluster config {source!r}: host {host_id!r} has role 'cpu' "
            f"but no 'host_agent_url' — set it to "
            f"http://{fqdn}:<host-agent-port> (default port 8097)"
        )
    if ROLE_CPU not in roles and host_agent_url:
        raise ValueError(
            f"cluster config {source!r}: host {host_id!r} has "
            f"'host_agent_url' but no 'cpu' role — the host_agent's only "
            f"role today is on-demand CPU spawn; either add 'cpu' to roles "
            f"or remove host_agent_url"
        )

    return HostConfig(
        host_id=host_id,
        fqdn=fqdn,
        zygote_url=zygote_url,
        host_agent_url=host_agent_url,
        roles=frozenset(roles),
    )


# Public surface
__all__ = [
    "HostConfig",
    "ClusterConfig",
    "ROLE_SERVER",
    "ROLE_GPU",
    "ROLE_CPU",
]
