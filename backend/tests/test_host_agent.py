# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""Tests for host_agent.py."""
from __future__ import annotations

import json
import os
import signal
import threading
import time
from pathlib import Path
from typing import Iterator

import pytest

fakeredis = pytest.importorskip("fakeredis")

from looseleaf_backend.host_agent import (
    HEARTBEAT_KEY_FMT,
    ZYGOTE_REGISTRY_KEY,
    HostAgent,
    agent_from_env,
)


@pytest.fixture()
def clean_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for key in list(os.environ):
        if key.startswith("LOOSELEAF_"):
            monkeypatch.delenv(key, raising=False)
    yield


def _write_cluster(tmp_path: Path, host_ids: list[str]) -> Path:
    p = tmp_path / "cluster.json"
    p.write_text(json.dumps({
        "hosts": [
            {
                "host_id": h,
                "fqdn": f"10.0.0.{i + 1}",
                "zygote_url": f"http://10.0.0.{i + 1}:8999",
                "gpu": {"devices": ["0"], "worker_ports": [9000]},
            }
            for i, h in enumerate(host_ids)
        ],
    }))
    return p


class TestHostAgent:
    def test_initial_tick_writes_heartbeat_and_registry(self) -> None:
        client = fakeredis.FakeRedis()
        agent = HostAgent(
            host_id="gpu-a",
            redis_client=client,
            zygote_url="http://10.0.0.1:8999",
            interval_seconds=1,
        )
        agent.start_background_thread()
        try:
            hb = client.get(HEARTBEAT_KEY_FMT.format(host_id="gpu-a"))
            assert hb is not None
            reg = client.hget(ZYGOTE_REGISTRY_KEY, "gpu-a")
            assert reg == b"http://10.0.0.1:8999"
        finally:
            agent.stop()

    def test_heartbeat_has_ttl(self) -> None:
        client = fakeredis.FakeRedis()
        agent = HostAgent(
            host_id="h1", redis_client=client, interval_seconds=1,
            ttl_seconds=5,
        )
        agent.start_background_thread()
        try:
            ttl = client.ttl(HEARTBEAT_KEY_FMT.format(host_id="h1"))
            assert 0 < ttl <= 5
        finally:
            agent.stop()

    def test_no_zygote_registry_write_when_url_empty(self) -> None:
        client = fakeredis.FakeRedis()
        agent = HostAgent(
            host_id="cpu-a", redis_client=client, zygote_url="",
            interval_seconds=1,
        )
        agent.start_background_thread()
        try:
            assert client.hget(ZYGOTE_REGISTRY_KEY, "cpu-a") is None
            # but heartbeat is still written
            assert client.get(
                HEARTBEAT_KEY_FMT.format(host_id="cpu-a")
            ) is not None
        finally:
            agent.stop()

    def test_stop_joins_thread(self) -> None:
        client = fakeredis.FakeRedis()
        agent = HostAgent(
            host_id="h", redis_client=client, interval_seconds=1,
        )
        agent.start_background_thread()
        agent.stop()
        assert agent._thread is None or not agent._thread.is_alive()

    def test_tick_error_does_not_crash_loop(self) -> None:
        """A Redis error during a tick should be logged and swallowed."""

        class BoomRedis:
            def __init__(self) -> None:
                self.calls = 0

            def set(self, *a, **kw):  # noqa: ANN001
                self.calls += 1
                raise RuntimeError("simulated redis failure")

            def hset(self, *a, **kw):  # noqa: ANN001
                raise RuntimeError("simulated redis failure")

            def ttl(self, *a, **kw):  # noqa: ANN001
                return -2

        boom = BoomRedis()
        agent = HostAgent(
            host_id="h",
            redis_client=boom,
            zygote_url="http://x:1",
            interval_seconds=1,
        )
        agent.start_background_thread()
        try:
            # give it a brief moment to attempt a second tick
            time.sleep(0.05)
            assert boom.calls >= 1
        finally:
            agent.stop()


class TestAgentFromEnv:
    """agent_from_env must validate HOST_ID against cluster config so
    typos don't silently disable liveness advertisement.
    """

    def test_rejects_missing_host_id(
        self,
        clean_env: None,
    ) -> None:
        with pytest.raises(RuntimeError, match="HOST_ID is required"):
            agent_from_env(fakeredis.FakeRedis())

    def test_rejects_unknown_host_id(
        self,
        clean_env: None,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        p = _write_cluster(tmp_path, ["gpu-a", "gpu-b"])
        monkeypatch.setenv("LOOSELEAF_CLUSTER_CONFIG", str(p))
        monkeypatch.setenv("LOOSELEAF_HOST_ID", "gpu-typo")
        with pytest.raises(RuntimeError, match="not in the cluster config"):
            agent_from_env(fakeredis.FakeRedis())

    def test_accepts_known_host_id(
        self,
        clean_env: None,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        p = _write_cluster(tmp_path, ["gpu-a", "gpu-b"])
        monkeypatch.setenv("LOOSELEAF_CLUSTER_CONFIG", str(p))
        monkeypatch.setenv("LOOSELEAF_HOST_ID", "gpu-a")
        agent = agent_from_env(fakeredis.FakeRedis())
        assert agent._host_id == "gpu-a"


class TestRunForever:
    """Integration-ish test for the standalone HostAgent entrypoint used
    by scripts/serverless/bringup/start_cpu_agent.sh.
    """

    def test_run_forever_starts_agent_and_stops_on_signal(
        self,
        clean_env: None,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from unittest.mock import MagicMock, patch

        p = _write_cluster(tmp_path, ["gpu-a"])
        monkeypatch.setenv("LOOSELEAF_CLUSTER_CONFIG", str(p))
        monkeypatch.setenv("LOOSELEAF_HOST_ID", "gpu-a")

        fake_agent = MagicMock()
        installed_handlers: dict[int, object] = {}

        def fake_signal(sig: int, handler: object) -> None:
            installed_handlers[sig] = handler

        # _run_forever now also boots a uvicorn HTTP server. The server
        # build path (CpuContainerManager.from_env) requires env vars
        # we don't want to set in this unit test, and uvicorn.run would
        # block forever — patch both out and verify only the heartbeat
        # half of _run_forever still wires up correctly.
        fake_app = MagicMock()
        with patch(
            "looseleaf_backend.host_agent.agent_from_env",
            return_value=fake_agent,
        ), patch("signal.signal", side_effect=fake_signal), patch(
            "looseleaf_backend.host_agent._build_http_app",
            return_value=fake_app,
        ), patch("uvicorn.run") as fake_uvicorn_run:
            from looseleaf_backend.host_agent import _run_forever

            thread = threading.Thread(target=_run_forever, daemon=True)
            thread.start()
            # Wait briefly for setup.
            for _ in range(50):
                if fake_uvicorn_run.called:
                    break
                time.sleep(0.01)
            assert fake_agent.start_background_thread.called
            # Signal handlers must be installed for clean shutdown.
            assert signal.SIGTERM in installed_handlers
            assert signal.SIGINT in installed_handlers
            # uvicorn.run was reached, agent + HTTP server lifecycle
            # both wired in.
            assert fake_uvicorn_run.called

            # Trigger the handler; agent.stop fires (uvicorn.run was
            # mocked synchronous so the thread is already past it).
            installed_handlers[signal.SIGTERM](None, None)
            thread.join(timeout=2.0)
            assert not thread.is_alive()
            fake_agent.stop.assert_called()


# NOTE: The Phase-1 prespawn regression tests
# (``TestAcquireFailsOnMissingPrespawnName``) were dropped along with
# the ``register_prespawned_container`` / ``_port_container_key`` API.
# On-demand spawn doesn't have a half-torn-down state to recover from
# — RedisCpuPool.acquire either calls into a live container_manager /
# host_agent_url RPC and gets back a complete handle, or returns None.


# ---------------------------------------------------------------------
# HostAgent HTTP endpoints — /cpu/spawn, /cpu/release, /health
#
# These exercise the FastAPI app via TestClient; no real docker, no
# uvicorn, no real port binding. CpuContainerManager is replaced with
# a fake whose start_container returns a synthetic (cid, name).
# ---------------------------------------------------------------------


@pytest.fixture()
def fake_container_manager(monkeypatch: pytest.MonkeyPatch):
    """Replace CpuContainerManager.from_env with a manager whose
    start_container/stop_container record calls and never touch docker.
    """
    from unittest.mock import MagicMock
    from looseleaf_backend import cpu_pool as cp

    fake = MagicMock()
    fake._call_count = 0

    def _start_container(*, host_port, container_port):
        fake._call_count += 1
        return f"cid-{fake._call_count}", f"name-{fake._call_count}"

    fake.start_container.side_effect = _start_container
    monkeypatch.setattr(cp.CpuContainerManager, "from_env", lambda: fake)
    return fake


@pytest.fixture()
def http_client(
    fake_container_manager,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Build the HostAgent FastAPI app for host_id 'h1' with a 2-port
    pool (9100, 9101) declared in host.json. Returns a Starlette
    TestClient bound to the app.
    """
    from fastapi.testclient import TestClient

    host_json = tmp_path / "host.json"
    host_json.write_text(json.dumps({
        "host_id": "h1",
        "cpu": {"worker_ports": [9100, 9101], "container_port": 9100},
    }))
    monkeypatch.setenv("LOOSELEAF_HOST_CONFIG", str(host_json))
    monkeypatch.setenv("LOOSELEAF_HOST_ID", "h1")
    monkeypatch.setenv("LOOSELEAF_HOST_ADVERTISE_IP", "10.5.5.5")

    from looseleaf_backend.host_agent import _build_http_app
    app = _build_http_app("h1")
    return TestClient(app)


class TestHostAgentHttpEndpoints:
    def test_health_reports_pool_state(self, http_client) -> None:
        body = http_client.get("/health").json()
        assert body == {
            "ok": True,
            "host_id": "h1",
            "ports_total": 2,
            "ports_free": 2,
            "active_sessions": 0,
        }

    def test_spawn_runs_container_and_returns_handle(
        self, http_client, fake_container_manager,
    ) -> None:
        resp = http_client.post(
            "/cpu/spawn", json={"session_id": "sess-1"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["container_id"] == "cid-1"
        assert body["container_name"] == "name-1"
        assert body["port"] == 9100
        assert body["worker_url"] == "http://10.5.5.5:9100"
        # Pool capacity bookkeeping
        h = http_client.get("/health").json()
        assert h["ports_free"] == 1
        assert h["active_sessions"] == 1

    def test_spawn_is_idempotent_per_session(
        self, http_client, fake_container_manager,
    ) -> None:
        first = http_client.post(
            "/cpu/spawn", json={"session_id": "sess-1"},
        ).json()
        second = http_client.post(
            "/cpu/spawn", json={"session_id": "sess-1"},
        ).json()
        # Same session_id = same container, NOT a new spawn.
        assert first["container_id"] == second["container_id"]
        assert fake_container_manager.start_container.call_count == 1

    def test_spawn_503_when_no_free_ports(
        self, http_client, fake_container_manager,
    ) -> None:
        http_client.post("/cpu/spawn", json={"session_id": "sess-1"})
        http_client.post("/cpu/spawn", json={"session_id": "sess-2"})
        # All 2 ports in use; third spawn must be rejected.
        third = http_client.post(
            "/cpu/spawn", json={"session_id": "sess-3"},
        )
        assert third.status_code == 503
        assert "ports busy" in third.json()["detail"]

    def test_release_returns_port_to_pool(
        self, http_client, fake_container_manager,
    ) -> None:
        spawn = http_client.post(
            "/cpu/spawn", json={"session_id": "sess-1"},
        ).json()
        # release by session_id
        rel = http_client.post(
            "/cpu/release", json={"session_id": "sess-1"},
        ).json()
        assert rel["ok"] is True
        assert rel["released"] is True
        assert rel["container_id"] == spawn["container_id"]
        h = http_client.get("/health").json()
        assert h["ports_free"] == 2
        assert h["active_sessions"] == 0
        fake_container_manager.stop_container.assert_called_with(
            spawn["container_id"],
        )

    def test_release_unknown_is_noop(self, http_client) -> None:
        rel = http_client.post(
            "/cpu/release", json={"session_id": "ghost-session"},
        ).json()
        assert rel == {"ok": True, "released": False}


# ---------------------------------------------------------------------
# RedisCpuPool dispatch on host_agent_url
# ---------------------------------------------------------------------


class TestRedisCpuPoolRemoteDispatch:
    """When host_agent_url is set, acquire/release must go through HTTP
    RPC, not container_manager. Mock httpx so we don't need a live
    HostAgent.
    """

    def _pool(self, *, host_agent_url: str):
        from looseleaf_backend.cpu_pool import (
            CpuPoolConfig, RedisCpuPool,
        )
        return RedisCpuPool(
            redis_client=fakeredis.FakeRedis(),
            config=CpuPoolConfig(
                prefix="test:cpu",
                host_id="cpu-remote",
                worker_host="10.7.7.7",
                worker_ports=(9100,),
                host_agent_url=host_agent_url,
            ),
        )

    def test_acquire_rpcs_when_remote(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from unittest.mock import MagicMock
        pool = self._pool(host_agent_url="http://10.7.7.7:8097")

        captured = {}

        def fake_spawn(self_, session_id):
            captured["session_id"] = session_id
            return {
                "container_id": "remote-cid",
                "container_name": "remote-name",
                "port": 9100,
                "worker_url": "http://10.7.7.7:9100",
            }

        monkeypatch.setattr(
            type(pool), "_rpc_spawn", fake_spawn, raising=True,
        )
        # container_manager passed in but should NOT be called in
        # remote mode.
        manager = MagicMock()
        cid = pool.acquire("sess-1", container_manager=manager)
        assert cid == "remote-cid"
        assert captured["session_id"] == "sess-1"
        manager.start_container.assert_not_called()
        # Session bookkeeping uses the URL the agent returned (remote
        # IP), not a local guess.
        assert pool.get_session_worker_url("sess-1") == (
            "http://10.7.7.7:9100"
        )

    def test_acquire_returns_none_when_rpc_fails(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        pool = self._pool(host_agent_url="http://10.7.7.7:8097")
        monkeypatch.setattr(
            type(pool), "_rpc_spawn", lambda self_, sid: None,
            raising=True,
        )
        assert pool.acquire("sess-1", container_manager=None) is None

    def test_release_rpcs_when_remote(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from unittest.mock import MagicMock
        pool = self._pool(host_agent_url="http://10.7.7.7:8097")
        monkeypatch.setattr(
            type(pool), "_rpc_spawn",
            lambda self_, sid: {
                "container_id": "remote-cid",
                "container_name": "remote-name",
                "port": 9100,
                "worker_url": "http://10.7.7.7:9100",
            },
            raising=True,
        )
        release_calls = []
        monkeypatch.setattr(
            type(pool), "_rpc_release",
            lambda self_, cid: release_calls.append(cid),
            raising=True,
        )

        manager = MagicMock()
        pool.acquire("sess-1", container_manager=manager)
        pool.release("sess-1", container_manager=manager)
        # Remote release went via RPC; container_manager was untouched
        # because the docker daemon lives on the remote host.
        assert release_calls == ["remote-cid"]
        manager.stop_container.assert_not_called()
