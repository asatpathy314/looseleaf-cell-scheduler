# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""Tests for ZygoteWorkerManager HTTP client helpers.

Focused on Phase 4 ``get_zygote_score`` — the HTTP round-trip that
placement uses to score each candidate host's zygote tree.
``urllib.request.urlopen`` is monkeypatched to avoid standing up a
real FastAPI server for what is ultimately string-level JSON I/O.
"""
from __future__ import annotations

import io
import json
import socket
import urllib.error
from contextlib import contextmanager
from unittest.mock import MagicMock, patch

import pytest

from looseleaf_backend.zygote_pool import ZygoteWorkerManager


def _mk_manager() -> ZygoteWorkerManager:
    return ZygoteWorkerManager(zygote_url="http://fake-host:8999")


@contextmanager
def _mock_urlopen(payload: dict, status: int = 200):
    """Yield a monkeypatched urlopen returning the given JSON payload."""
    resp = MagicMock()
    resp.read.return_value = json.dumps(payload).encode()
    resp.__enter__ = MagicMock(return_value=resp)
    resp.__exit__ = MagicMock(return_value=False)
    with patch(
        "urllib.request.urlopen", return_value=resp,
    ) as p:
        yield p


@contextmanager
def _mock_urlopen_raises(exc: BaseException):
    with patch("urllib.request.urlopen", side_effect=exc) as p:
        yield p


class TestGetZygoteScore:
    def test_happy_path_returns_overlap_and_total(self) -> None:
        mgr = _mk_manager()
        with _mock_urlopen({
            "ok": True, "overlap": 3, "total": 5, "nodes": 2,
        }) as up:
            result = mgr.get_zygote_score(["torch", "numpy"])
        assert result == (3, 5)
        # Correct URL + payload.
        req = up.call_args.args[0]
        assert req.full_url == "http://fake-host:8999/zygote_score"
        body = json.loads(req.data.decode())
        assert body == {"required_packages": ["torch", "numpy"]}

    def test_server_error_collapses_to_zero(self) -> None:
        """Server responds ok=False → placement treats as base tier."""
        mgr = _mk_manager()
        with _mock_urlopen({"ok": False, "error": "boom"}):
            assert mgr.get_zygote_score(["torch"]) == (0, 0)

    def test_network_error_returns_zero(self) -> None:
        """urllib raises URLError (host unreachable) → (0, 0)."""
        mgr = _mk_manager()
        with _mock_urlopen_raises(
            urllib.error.URLError("connection refused"),
        ):
            assert mgr.get_zygote_score(["torch"]) == (0, 0)

    def test_socket_timeout_returns_zero(self) -> None:
        """Placement must not hang — timeout returns (0, 0)."""
        mgr = _mk_manager()
        with _mock_urlopen_raises(socket.timeout("timed out")):
            # socket.timeout subclasses OSError in py3.10+; handler
            # catches it via the OSError branch.
            assert mgr.get_zygote_score(["torch"]) == (0, 0)

    def test_malformed_json_returns_zero(self) -> None:
        mgr = _mk_manager()
        resp = MagicMock()
        resp.read.return_value = b"not json at all"
        resp.__enter__ = MagicMock(return_value=resp)
        resp.__exit__ = MagicMock(return_value=False)
        with patch("urllib.request.urlopen", return_value=resp):
            assert mgr.get_zygote_score(["torch"]) == (0, 0)

    def test_missing_fields_default_to_zero(self) -> None:
        """If the server returns an ok=True but omits overlap/total
        (future skew, partial upgrade), we default to 0 — safe."""
        mgr = _mk_manager()
        with _mock_urlopen({"ok": True}):
            assert mgr.get_zygote_score(["torch"]) == (0, 0)

    def test_timeout_param_passed_to_urlopen(self) -> None:
        """Caller's timeout should reach urllib so slow hosts can't
        drag down placement latency."""
        mgr = _mk_manager()
        with _mock_urlopen({
            "ok": True, "overlap": 1, "total": 1,
        }) as up:
            mgr.get_zygote_score(["torch"], timeout=0.25)
        assert up.call_args.kwargs["timeout"] == 0.25
