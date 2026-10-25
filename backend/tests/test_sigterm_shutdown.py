# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""Tests for the SIGTERM cleanup path (Batch 2 Phase B).

Deliberate teardown chain: docker stop -> zygote uvicorn catches
SIGTERM -> tree SIGTERMs workers -> each worker's uvicorn drains and
runs the FastAPI shutdown event -> `_perform_shutdown("sigterm")`
releases device/port/routing keys immediately (instead of waiting out
the liveness lease).

Unit scope here: the shutdown event exists, invokes
`_perform_shutdown` exactly once, and the `_SHUTDOWN_DONE` guard
prevents a second release (`release_device_and_port` is a bare RPUSH —
double release corrupts the available pool). End-to-end docker-stop
coverage lives in the Batch 2 validation script.
"""
from __future__ import annotations

import pytest

import looseleaf_backend.gpu_worker as gw


def _find_shutdown_handler(app):
    handlers = list(app.router.on_shutdown)
    assert handlers, "no shutdown event registered on the worker app"
    named = [h for h in handlers if h.__name__ == "_on_sigterm_shutdown"]
    assert named, f"_on_sigterm_shutdown not among {handlers}"
    return named[0]


@pytest.fixture()
def shutdown_calls(monkeypatch):
    """Stub _perform_shutdown; reset the done-guard around each test."""
    calls: list[str] = []

    async def fake_perform_shutdown(reason: str) -> bool:
        calls.append(reason)
        gw._SHUTDOWN_DONE = True  # what the real one does on success
        return True

    monkeypatch.setattr(gw, "_perform_shutdown", fake_perform_shutdown)
    monkeypatch.setattr(gw, "_SHUTDOWN_DONE", False)
    return calls


@pytest.mark.asyncio
async def test_shutdown_event_runs_perform_shutdown(
    shutdown_calls,
) -> None:
    app = gw.create_app()
    handler = _find_shutdown_handler(app)
    await handler()
    assert shutdown_calls == ["sigterm"]


@pytest.mark.asyncio
async def test_shutdown_event_is_single_shot(shutdown_calls) -> None:
    """After one successful cleanup (evict or a prior event run), the
    event must not release device/port a second time."""
    app = gw.create_app()
    handler = _find_shutdown_handler(app)
    await handler()
    await handler()
    assert shutdown_calls == ["sigterm"]


@pytest.mark.asyncio
async def test_shutdown_event_skips_after_evict(shutdown_calls) -> None:
    """_SHUTDOWN_DONE set (the /evict path completed) -> event no-ops."""
    gw._SHUTDOWN_DONE = True
    app = gw.create_app()
    handler = _find_shutdown_handler(app)
    await handler()
    assert shutdown_calls == []


@pytest.mark.asyncio
async def test_shutdown_event_swallows_failure(monkeypatch) -> None:
    """Cleanup failure must not propagate — the process is dying and
    the liveness-lease expiry is the fallback net."""

    async def boom(reason: str) -> bool:
        raise RuntimeError("redis down")

    monkeypatch.setattr(gw, "_perform_shutdown", boom)
    monkeypatch.setattr(gw, "_SHUTDOWN_DONE", False)
    app = gw.create_app()
    handler = _find_shutdown_handler(app)
    await handler()  # must not raise
