# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""Shared fixtures for lab-side integration tests.

All tests under this directory REQUIRE a live two-host lab environment
(Redis + Ray cluster + at least one zygote/raylet on each host). They
are skipped by default so the single-machine pytest suite (308+ unit
tests) stays clean in CI.

Opt in by setting::

    export LOOSELEAF_LAB_HOSTS="server_ip,gpu_ip[,cpu_ip...]"
    pytest tests/_server/serverless/integration/

The first host is the server / Ray head; subsequent hosts are workers.
Each host must already be running its bringup scripts (see
``docs/DEPLOY.md`` Phase 3 upgrade note).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterator, Sequence

import pytest


# This directory — used to scope the skip hook so we only touch tests
# under integration/. Without this, a conftest hook at any level gets
# every collected item in the session (pytest behavior).
_INTEGRATION_DIR = str(Path(__file__).parent.resolve())


# Env var the user sets to opt in. Comma-separated IPs: first is server
# / Ray head, rest are worker hosts.
LAB_HOSTS_ENV = "LOOSELEAF_LAB_HOSTS"
# Optional: override the looseleaf-server port (default 2718).
SERVER_PORT_ENV = "LOOSELEAF_LAB_SERVER_PORT"
# Optional: override the zygote control-plane port (default 8999).
ZYGOTE_PORT_ENV = "LOOSELEAF_LAB_ZYGOTE_PORT"
# Optional: override the Redis URL (default redis://<server_ip>:6379/0).
REDIS_URL_ENV = "LOOSELEAF_LAB_REDIS_URL"
# Optional: override the Ray head address (default <server_ip>:6380).
RAY_HEAD_ENV = "LOOSELEAF_LAB_RAY_HEAD"


def _parse_hosts() -> list[str]:
    raw = os.getenv(LAB_HOSTS_ENV, "").strip()
    if not raw:
        return []
    hosts = [h.strip() for h in raw.split(",") if h.strip()]
    return hosts


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item],
) -> None:
    """Skip every test **in this directory** unless LOOSELEAF_LAB_HOSTS
    is set to at least two comma-separated IPs.

    pytest invokes this hook once per collected conftest.py but hands
    it the *full* item list — we must filter by path so we don't
    accidentally skip unit tests outside integration/.
    """
    hosts = _parse_hosts()
    if len(hosts) >= 2:
        return
    reason = (
        f"lab integration test: set {LAB_HOSTS_ENV}=server_ip,host_ip[,...]"
    )
    skip = pytest.mark.skip(reason=reason)
    for item in items:
        if _INTEGRATION_DIR in str(item.fspath):
            item.add_marker(skip)


@pytest.fixture(scope="session")
def lab_hosts() -> Sequence[str]:
    """Full list of lab host IPs — first is the server, rest are workers."""
    hosts = _parse_hosts()
    assert len(hosts) >= 2, (
        f"{LAB_HOSTS_ENV} must list at least 2 hosts"
    )
    return tuple(hosts)


@pytest.fixture(scope="session")
def server_ip(lab_hosts: Sequence[str]) -> str:
    return lab_hosts[0]


@pytest.fixture(scope="session")
def worker_ips(lab_hosts: Sequence[str]) -> Sequence[str]:
    return tuple(lab_hosts[1:])


@pytest.fixture(scope="session")
def server_url(server_ip: str) -> str:
    port = os.getenv(SERVER_PORT_ENV, "2718")
    return f"http://{server_ip}:{port}"


@pytest.fixture(scope="session")
def zygote_port() -> int:
    return int(os.getenv(ZYGOTE_PORT_ENV, "8999"))


@pytest.fixture(scope="session")
def redis_url(server_ip: str) -> str:
    return os.getenv(REDIS_URL_ENV, f"redis://{server_ip}:6379/0")


@pytest.fixture(scope="session")
def ray_head(server_ip: str) -> str:
    return os.getenv(RAY_HEAD_ENV, f"{server_ip}:6380")


@pytest.fixture(scope="session")
def redis_client(redis_url: str) -> Iterator[object]:
    """Connect to the lab's Redis so individual tests can inspect
    heartbeat / pool / placement state directly."""
    import redis
    client = redis.Redis.from_url(redis_url, socket_connect_timeout=2)
    try:
        client.ping()
    except Exception as exc:
        pytest.skip(f"Redis at {redis_url} unreachable: {exc}")
    yield client
    try:
        client.close()
    except Exception:
        pass


@pytest.fixture(scope="session")
def ray_session(ray_head: str) -> Iterator[object]:
    """Connect to the lab's Ray head as a driver for this test session.
    Skips the suite if Ray is unreachable."""
    ray = pytest.importorskip("ray")
    namespace = os.getenv(
        "LOOSELEAF_RAY_NAMESPACE", "looseleaf",
    )
    try:
        ray.init(
            address=ray_head,
            namespace=namespace,
            ignore_reinit_error=True,
            log_to_driver=False,
        )
    except Exception as exc:
        pytest.skip(f"Ray at {ray_head} unreachable: {exc}")
    yield ray
    try:
        ray.shutdown()
    except Exception:
        pass
