"""Prod mode: the server is a passthrough proxy for looseleaf_backend.server.

A fake backend (same three routes) runs on a local port; the server is
pointed at it via ``backend_url``. What we pin: /run streams the backend's
SSE bytes verbatim with the session header, /prefetch forwards the body +
header, DELETE /api/sessions/{sid} fans out, and backend errors surface
as error+done events (never a broken stream)."""
from __future__ import annotations

import socket
import threading
import time

import pytest
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from looseleaf_jupyter_server.app import SESSION_HEADER, create_app
from looseleaf_jupyter_server.protocol import parse_sse, sse_event

SEEN: dict[str, list] = {
    "run": [], "prefetch": [], "deleted": [], "created": [],
    "closed": [], "pinged": [],
}


async def _run(request: Request):
    body = await request.json()
    SEEN["run"].append((request.headers.get(SESSION_HEADER), body))
    if body.get("code") == "boom":
        return JSONResponse({"error": "no gpu"}, status_code=503)

    async def gen():
        yield sse_event("status", {"state": "busy"})
        yield sse_event("stream", {"name": "stdout", "text": "hi\n"})
        yield sse_event("execute_result", {"execution_count": 3, "data": {"text/plain": "7"}, "metadata": {}})
        yield sse_event("done", {"status": "ok"})
    return StreamingResponse(gen(), media_type="text/event-stream")


async def _prefetch(request: Request):
    SEEN["prefetch"].append((request.headers.get(SESSION_HEADER), await request.json()))
    return JSONResponse({"ok": True})


async def _create(request: Request):
    body = await request.json()
    SEEN["created"].append((request.headers.get(SESSION_HEADER), body.get("session_id")))
    return JSONResponse({"session_id": body.get("session_id"), "prewarm": "started"})


async def _delete(request: Request):
    SEEN["deleted"].append(request.path_params["sid"])
    return Response(status_code=204)


async def _close(request: Request):
    SEEN["closed"].append(request.path_params["sid"])
    return Response(status_code=204)


async def _ping(request: Request):
    SEEN["pinged"].append(request.path_params["sid"])
    return Response(status_code=204)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def backend_url():
    app = Starlette(routes=[
        Route("/run", _run, methods=["POST"]),
        Route("/prefetch", _prefetch, methods=["POST"]),
        Route("/sessions", _create, methods=["POST"]),
        Route("/sessions/{sid}", _delete, methods=["DELETE"]),
        Route("/sessions/{sid}/close", _close, methods=["POST"]),
        Route("/sessions/{sid}/ping", _ping, methods=["POST"]),
    ])
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    t.join(timeout=5)


@pytest.fixture()
def client(backend_url):
    for v in SEEN.values():
        v.clear()
    return TestClient(create_app(backend_url=backend_url))


def test_run_is_verbatim_passthrough_with_session_header(client):
    resp = client.post("/api/run", json={"session_id": "s1", "cell_id": "c", "code": "x", "refs": ["a"]})
    assert resp.status_code == 200
    events = parse_sse(resp.text)
    assert [k for k, _ in events] == ["status", "stream", "execute_result", "done"]
    assert dict(events)["execute_result"]["data"] == {"text/plain": "7"}
    (hdr, body), = SEEN["run"]
    assert hdr == "s1" and body["refs"] == ["a"] and body["code"] == "x"


def test_backend_http_error_becomes_error_done(client):
    resp = client.post("/api/run", json={"session_id": "s1", "cell_id": "c", "code": "boom"})
    events = parse_sse(resp.text)
    assert [k for k, _ in events] == ["error", "done"]
    assert "503" in dict(events)["error"]["evalue"]
    assert dict(events)["done"] == {"status": "error"}


def test_backend_unreachable_becomes_error_done():
    c = TestClient(create_app(backend_url="http://127.0.0.1:9"))  # nothing listens
    resp = c.post("/api/run", json={"session_id": "s1", "cell_id": "c", "code": "x"})
    events = parse_sse(resp.text)
    assert [k for k, _ in events] == ["error", "done"]


def test_prefetch_forwards_body_and_header(client):
    resp = client.post("/api/prefetch", json={"session_id": "s9", "cellId": "c1", "refs": ["m"], "defs": [], "refImports": []})
    assert resp.status_code == 204
    (hdr, body), = SEEN["prefetch"]
    assert hdr == "s9" and body["cellId"] == "c1" and body["refs"] == ["m"]


def test_prefetch_requires_session(client):
    assert client.post("/api/prefetch", json={"cellId": "c1"}).status_code == 400


def test_session_end_fans_out(client):
    assert client.delete("/api/sessions/s3").status_code == 204
    assert client.post("/api/reset", json={"session_id": "s4"}).status_code == 204
    assert SEEN["deleted"] == ["s3", "s4"]


def test_session_create_forwards_connect_hook(client):
    sid = client.post("/api/sessions").json()["session_id"]
    assert SEEN["created"] == [(sid, sid)]


def test_beacon_close_forwards_to_backend(client):
    """pagehide's sendBeacon POST must reach the backend close fan-out
    (Batch 2 Phase F). Beacons cannot DELETE — the POST twin is the
    whole point of the route."""
    resp = client.post("/api/sessions/s-gone/close")
    assert resp.status_code == 204
    assert SEEN["closed"] == ["s-gone"]
    assert SEEN["deleted"] == []  # distinct from the DELETE path


def test_ping_forwards_to_backend(client):
    resp = client.post("/api/sessions/s-alive/ping")
    assert resp.status_code == 204
    assert SEEN["pinged"] == ["s-alive"]


def test_close_and_ping_are_204_in_dev_mode():
    """No backend configured: both must no-op cleanly (the kernel pings
    unconditionally; dev must not 500)."""
    dev = TestClient(create_app(backend_url=None))
    assert dev.post("/api/sessions/sx/close").status_code == 204
    assert dev.post("/api/sessions/sx/ping").status_code == 204


def test_close_survives_unreachable_backend():
    """Beacon fires while the backend is down: swallow, 204 — the
    backend reaper is the fallback net, the page must not see errors
    during unload."""
    dead = TestClient(create_app(backend_url="http://127.0.0.1:9"))
    assert dead.post("/api/sessions/sx/close").status_code == 204
    assert dead.post("/api/sessions/sx/ping").status_code == 204
