"""Starlette app: sessions, prefetch forwarding, SSE run endpoint."""

from __future__ import annotations

import asyncio
import os
import uuid
from collections import defaultdict
from typing import Any, Optional

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from looseleaf_jupyter_server.executor import DevExecutor
from looseleaf_jupyter_server.protocol import sse_event

_DONE = object()


class _RunService:
    def __init__(self, backend_url: Optional[str]) -> None:
        self.backend_url = backend_url
        self.executor = DevExecutor()
        self.execution_counts: dict[str, int] = defaultdict(int)
        self._locks: dict[str, asyncio.Lock] = {}

    def lock(self, session_id: str) -> asyncio.Lock:
        return self._locks.setdefault(session_id, asyncio.Lock())


async def _health(_request: Request) -> JSONResponse:
    return JSONResponse({"ok": True})


async def _create_session(request: Request) -> JSONResponse:
    svc = _svc(request)
    session_id = uuid.uuid4().hex
    if svc.backend_url is not None:
        # Backend connect hook (CPU prewarm etc.); it returns immediately
        # and does the work in the background — best-effort here.
        try:
            import httpx

            async with httpx.AsyncClient(timeout=5.0) as client:
                await client.post(
                    f"{_backend(svc)}/sessions",
                    json={"session_id": session_id},
                    headers={SESSION_HEADER: session_id},
                )
        except Exception:
            pass
    return JSONResponse({"session_id": session_id})


SESSION_HEADER = "X-LooseLeaf-Session"


def _backend(svc: "_RunService") -> str:
    return svc.backend_url.rstrip("/")  # type: ignore[union-attr]


async def _prefetch(request: Request) -> Response:
    """Forward speculation to the LooseLeaf backend; no-op in dev.

    Payload is the frontend PrefetchRequest (session_id, cellId, refs,
    defs, refImports); ``looseleaf_backend.server`` ``/prefetch`` reads
    exactly that shape (placement, premirror, warmup kick).
    """
    svc = _svc(request)
    if svc.backend_url is None:
        return Response(status_code=204)
    body = await request.body()
    try:
        import json

        sid = (json.loads(body) or {}).get("session_id")
    except Exception:
        sid = None
    if not sid:
        return JSONResponse({"error": "session_id required"}, status_code=400)
    try:
        import httpx

        async with httpx.AsyncClient(timeout=5.0) as client:
            await client.post(
                f"{_backend(svc)}/prefetch",
                content=body,
                headers={"content-type": "application/json", SESSION_HEADER: str(sid)},
            )
    except Exception:
        pass  # speculation is best-effort by contract
    return Response(status_code=204)


async def _proxy_run(svc: "_RunService", payload: dict[str, Any]) -> Response:
    """Prod: stream the backend's /run SSE through verbatim (same contract)."""
    import httpx

    session_id = str(payload["session_id"])

    async def stream():
        try:
            async with httpx.AsyncClient(timeout=None) as client:
                async with client.stream(
                    "POST", f"{_backend(svc)}/run", json=payload,
                    headers={SESSION_HEADER: session_id},
                ) as resp:
                    if resp.status_code >= 400:
                        text = (await resp.aread()).decode(errors="replace")[:500]
                        msg = f"backend /run HTTP {resp.status_code}: {text}"
                        yield sse_event("error", {"ename": "RuntimeError", "evalue": msg, "traceback": [msg]})
                        yield sse_event("done", {"status": "error"})
                        return
                    async for chunk in resp.aiter_bytes():
                        yield chunk
        except Exception as exc:  # backend unreachable / dropped mid-stream
            msg = f"backend unreachable: {exc}"
            yield sse_event("error", {"ename": "RuntimeError", "evalue": msg, "traceback": [msg]})
            yield sse_event("done", {"status": "error"})

    return StreamingResponse(stream(), media_type="text/event-stream")


async def _run(request: Request) -> Response:
    svc = _svc(request)
    payload = await request.json()
    session_id = payload.get("session_id")
    code = payload.get("code", "")
    if not session_id:
        return JSONResponse({"error": "session_id required"}, status_code=400)

    if svc.backend_url is not None:
        return await _proxy_run(svc, payload)

    async def stream():
        async with svc.lock(session_id):
            yield sse_event("status", {"state": "busy"})

            loop = asyncio.get_running_loop()
            queue: asyncio.Queue[Any] = asyncio.Queue()

            def on_stream(name: str, text: str) -> None:
                loop.call_soon_threadsafe(
                    queue.put_nowait, ("stream", {"name": name, "text": text})
                )

            def run_cell():
                result = svc.executor.execute(session_id, code, on_stream)
                loop.call_soon_threadsafe(queue.put_nowait, ("execute_result", result))
                loop.call_soon_threadsafe(queue.put_nowait, _DONE)

            task = loop.run_in_executor(None, run_cell)
            result = None
            while True:
                item = await queue.get()
                if item is _DONE:
                    break
                kind, data = item
                if kind == "stream":
                    yield sse_event("stream", data)
                else:
                    result = data
            await task

            svc.execution_counts[session_id] += 1
            count = svc.execution_counts[session_id]
            if result is not None and result.ok:
                if result.data is not None:
                    yield sse_event(
                        "execute_result",
                        {
                            "execution_count": count,
                            "data": result.data,
                            "metadata": {},
                        },
                    )
                yield sse_event("done", {"status": "ok"})
            else:
                yield sse_event(
                    "error",
                    {
                        "ename": result.ename if result else "Error",
                        "evalue": result.evalue if result else "",
                        "traceback": result.traceback if result else [],
                    },
                )
                yield sse_event("done", {"status": "error"})

    return StreamingResponse(stream(), media_type="text/event-stream")


async def _end_session(svc: "_RunService", session_id: str) -> None:
    if svc.backend_url is not None:
        try:
            import httpx

            async with httpx.AsyncClient(timeout=30.0) as client:
                await client.delete(f"{_backend(svc)}/sessions/{session_id}")
        except Exception:
            pass  # backend cleans up on its own TTLs; best-effort
        return
    svc.executor.reset_session(session_id)
    svc.execution_counts.pop(session_id, None)


async def _reset_session(request: Request) -> Response:
    svc = _svc(request)
    payload = await request.json()
    session_id = str(payload.get("session_id", ""))
    if session_id:
        await _end_session(svc, session_id)
    return Response(status_code=204)


async def _delete_session(request: Request) -> Response:
    svc = _svc(request)
    session_id = request.path_params["sid"]
    await _end_session(svc, session_id)
    return Response(status_code=204)


async def _close_session_beacon(request: Request) -> Response:
    """POST twin of the DELETE for navigator.sendBeacon (which can only
    POST). pagehide fires it: closing the page closes the session."""
    svc = _svc(request)
    session_id = request.path_params["sid"]
    if svc.backend_url is None:
        svc.executor.reset_session(session_id)
        svc.execution_counts.pop(session_id, None)
        return Response(status_code=204)
    try:
        import httpx

        async with httpx.AsyncClient(timeout=30.0) as client:
            await client.post(
                f"{_backend(svc)}/sessions/{session_id}/close"
            )
    except Exception:
        pass  # the backend's idle reaper is the fallback net
    return Response(status_code=204)


async def _ping_session(request: Request) -> Response:
    """Page keepalive forward: refreshes the backend's last_seen so its
    idle reaper knows the page is still open. Best-effort."""
    svc = _svc(request)
    session_id = request.path_params["sid"]
    if svc.backend_url is None:
        return Response(status_code=204)
    try:
        import httpx

        async with httpx.AsyncClient(timeout=5.0) as client:
            await client.post(
                f"{_backend(svc)}/sessions/{session_id}/ping"
            )
    except Exception:
        pass
    return Response(status_code=204)


async def _proxy_json(request: Request, path: str, empty: dict) -> JSONResponse:
    svc = _svc(request)
    body = await request.body()
    try:
        import json as _json
        sid = (_json.loads(body) or {}).get("session_id")
    except Exception:
        sid = None
    if svc.backend_url is None or not sid:
        return JSONResponse(empty)
    try:
        import httpx

        async with httpx.AsyncClient(timeout=6.0) as client:
            resp = await client.post(
                f"{_backend(svc)}/{path}", content=body,
                headers={"content-type": "application/json", SESSION_HEADER: str(sid)},
            )
        return JSONResponse(resp.json())
    except Exception:
        return JSONResponse(empty)


async def _complete(request: Request) -> JSONResponse:
    return await _proxy_json(request, "complete",
                             {"matches": [], "cursor_start": 0, "cursor_end": 0})


async def _inspect(request: Request) -> JSONResponse:
    return await _proxy_json(request, "inspect", {"found": False, "data": {}})


def _svc(request: Request) -> _RunService:
    return request.app.state.svc  # type: ignore[no-any-return]


def create_app(backend_url: Optional[str] = None) -> Starlette:
    from starlette.middleware import Middleware
    from starlette.middleware.cors import CORSMiddleware

    # LOOSELEAF_CORS_ORIGINS: comma-separated allowed origins.
    # Default "*" serves the dev split-origin setup (8997 static site vs
    # this API); real deployments set the site origin(s) explicitly
    # (09-config-contract 1.4, 11-C Must-fix).
    origins = [
        o.strip()
        for o in os.environ.get("LOOSELEAF_CORS_ORIGINS", "*").split(",")
        if o.strip()
    ]
    app = Starlette(
        middleware=[
            Middleware(
                CORSMiddleware,
                allow_origins=origins,
                allow_methods=["*"],
                allow_headers=["*"],
            ),
        ],
        routes=[
            Route("/api/health", _health, methods=["GET"]),
            Route("/api/sessions", _create_session, methods=["POST"]),
            Route("/api/prefetch", _prefetch, methods=["POST"]),
            Route("/api/run", _run, methods=["POST"]),
            Route("/api/reset", _reset_session, methods=["POST"]),
            Route("/api/sessions/{sid}", _delete_session, methods=["DELETE"]),
            Route("/api/sessions/{sid}/close", _close_session_beacon, methods=["POST"]),
            Route("/api/sessions/{sid}/ping", _ping_session, methods=["POST"]),
            Route("/api/complete", _complete, methods=["POST"]),
            Route("/api/inspect", _inspect, methods=["POST"]),
        ],
    )
    resolved_backend = (
        backend_url
        if backend_url is not None
        else os.environ.get("LOOSELEAF_BACKEND_URL")
    )
    # 11-D5: dev mode (in-process executor) vs prod proxy is an easy
    # thing to run in by accident — say which one this is, once.
    print(
        f"looseleaf-jupyter-server mode: "
        f"{'PROXY -> ' + resolved_backend if resolved_backend else 'DEV (in-process executor, no backend)'}",
        flush=True,
    )
    app.state.svc = _RunService(resolved_backend)
    return app


app = create_app()
