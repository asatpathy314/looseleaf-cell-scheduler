# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""Route-level tests for the Phase F session liveness endpoints.

The 8998 proxy tests pin the forwarding; these pin the backend side:
POST /sessions/{sid}/ping writes last_seen, POST /sessions/{sid}/close
runs the close_session fan-out, and _touch degrades silently when
Redis is unavailable (liveness is best-effort, requests must not fail).
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

fakeredis = pytest.importorskip("fakeredis")

import looseleaf_backend.server as server_mod
from looseleaf_backend.session_reaper import LAST_SEEN_KEY


def _request(sid: str):
    return SimpleNamespace(path_params={"sid": sid})


@pytest.fixture()
def redis_client(monkeypatch) -> "fakeredis.FakeRedis":
    from looseleaf_backend import host_registry

    client = fakeredis.FakeRedis()
    monkeypatch.setattr(
        host_registry, "_shared_redis_client", lambda: client,
    )
    return client


class TestPingRoute:
    def test_ping_writes_last_seen(self, redis_client) -> None:
        resp = asyncio.run(server_mod.ping_session(_request("s1")))
        assert resp.status_code == 204
        assert redis_client.get(LAST_SEEN_KEY.format(sid="s1")) is not None

    def test_ping_survives_redis_down(self, monkeypatch) -> None:
        from looseleaf_backend import host_registry

        def boom():
            raise RuntimeError("redis down")

        monkeypatch.setattr(host_registry, "_shared_redis_client", boom)
        resp = asyncio.run(server_mod.ping_session(_request("s1")))
        assert resp.status_code == 204  # best-effort, never fails


class TestBeaconCloseRoute:
    def test_close_runs_fanout(self, monkeypatch) -> None:
        closed: list[str] = []
        monkeypatch.setattr(server_mod, "close_session", closed.append)
        resp = asyncio.run(
            server_mod.close_session_beacon(_request("s-gone"))
        )
        assert resp.status_code == 204
        assert closed == ["s-gone"]


class TestTouchOnRequests:
    def test_create_session_touches(self, redis_client, monkeypatch) -> None:
        # create_session's _touch runs before the prewarm task; stub the
        # dispatcher bits so no real prewarm fires.
        import looseleaf_backend.dispatcher as dispatcher_mod

        async def fake_prewarm(sid: str) -> None:
            return None

        monkeypatch.setattr(
            dispatcher_mod, "prewarm_cpu_worker", fake_prewarm,
        )
        monkeypatch.setattr(
            dispatcher_mod, "register_prewarm_task", lambda sid, t: None,
        )

        async def go():
            req = SimpleNamespace(
                path_params={},
                headers={"X-LooseLeaf-Session": "s-new"},
            )

            async def _json():
                return {"session_id": "s-new"}

            req.json = _json
            return await server_mod.create_session(req)

        resp = asyncio.run(go())
        assert resp.status_code == 200
        assert (
            redis_client.get(LAST_SEEN_KEY.format(sid="s-new")) is not None
        )
