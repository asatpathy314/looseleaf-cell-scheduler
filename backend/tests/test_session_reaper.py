# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""Tests for the idle-session reaper (Batch 2 Phase F).

Simple disconnect semantics: the page beacons a close on pagehide, and
this reaper is the bottom net — a session whose last_seen went stale
(page gone: browser crash, network loss) is closed unless its worker
is BUSY, in which case the sweep defers to the next pass.
"""
from __future__ import annotations

import time

import pytest

fakeredis = pytest.importorskip("fakeredis")

import looseleaf_backend.session_reaper as reaper_mod
from looseleaf_backend.session_reaper import (
    LAST_SEEN_KEY,
    delete_last_seen,
    reap_idle_sessions,
    touch_session,
)


@pytest.fixture()
def client() -> "fakeredis.FakeRedis":
    return fakeredis.FakeRedis()


@pytest.fixture()
def closed(monkeypatch) -> list[str]:
    """Record close_session calls; never busy unless a test overrides."""
    calls: list[str] = []
    import looseleaf_backend.server as server_mod

    monkeypatch.setattr(server_mod, "close_session", calls.append)
    monkeypatch.setattr(reaper_mod, "_session_busy", lambda sid: False)
    return calls


def _age(client, sid: str, seconds: float) -> None:
    client.set(
        LAST_SEEN_KEY.format(sid=sid), str(time.time() - seconds),
    )


class TestTouch:
    def test_touch_sets_timestamped_key_with_ttl(self, client) -> None:
        touch_session(client, "s1")
        key = LAST_SEEN_KEY.format(sid="s1")
        assert float(client.get(key)) == pytest.approx(
            time.time(), abs=5,
        )
        assert client.ttl(key) > 0

    def test_delete_last_seen(self, client) -> None:
        touch_session(client, "s1")
        delete_last_seen(client, "s1")
        assert client.get(LAST_SEEN_KEY.format(sid="s1")) is None


class TestReap:
    def test_fresh_session_survives(self, client, closed) -> None:
        touch_session(client, "s1")
        assert reap_idle_sessions(client, ddl_seconds=300) == 0
        assert closed == []

    def test_stale_session_closed_and_key_deleted(
        self, client, closed,
    ) -> None:
        _age(client, "s1", 400)
        assert reap_idle_sessions(client, ddl_seconds=300) == 1
        assert closed == ["s1"]
        assert client.get(LAST_SEEN_KEY.format(sid="s1")) is None

    def test_busy_session_deferred(
        self, client, closed, monkeypatch,
    ) -> None:
        # A long training cell mid-run: idle past the DDL but BUSY —
        # the sweep must defer, keeping the evidence for the next pass.
        _age(client, "s1", 4000)
        monkeypatch.setattr(reaper_mod, "_session_busy", lambda sid: True)
        assert reap_idle_sessions(client, ddl_seconds=300) == 0
        assert closed == []
        assert client.get(LAST_SEEN_KEY.format(sid="s1")) is not None

    def test_mixed_sessions(self, client, closed) -> None:
        touch_session(client, "fresh")
        _age(client, "stale-a", 500)
        _age(client, "stale-b", 800)
        assert reap_idle_sessions(client, ddl_seconds=300) == 2
        assert sorted(closed) == ["stale-a", "stale-b"]
        assert client.get(LAST_SEEN_KEY.format(sid="fresh")) is not None

    def test_busy_finishes_then_next_sweep_closes(
        self, client, closed, monkeypatch,
    ) -> None:
        """The manual scenario, unit-shaped: page closed mid-cell.
        Sweep 1 sees BUSY (cell running) and defers; the cell finishes
        (BUSY clears — Phase C: marker deleted or lease expired);
        sweep 2 closes the session."""
        _age(client, "s1", 4000)
        monkeypatch.setattr(reaper_mod, "_session_busy", lambda sid: True)
        assert reap_idle_sessions(client, ddl_seconds=300) == 0
        assert closed == []
        monkeypatch.setattr(reaper_mod, "_session_busy", lambda sid: False)
        assert reap_idle_sessions(client, ddl_seconds=300) == 1
        assert closed == ["s1"]

    def test_close_failure_keeps_evidence_for_retry(
        self, client, monkeypatch,
    ) -> None:
        import looseleaf_backend.server as server_mod

        def boom(sid: str) -> None:
            raise RuntimeError("fan-out failed")

        monkeypatch.setattr(server_mod, "close_session", boom)
        monkeypatch.setattr(reaper_mod, "_session_busy", lambda sid: False)
        _age(client, "s1", 400)
        assert reap_idle_sessions(client, ddl_seconds=300) == 0
        # Key survives so the next sweep retries.
        assert client.get(LAST_SEEN_KEY.format(sid="s1")) is not None


class TestStartThread:
    def test_disabled_by_zero_ddl(self, monkeypatch) -> None:
        monkeypatch.setenv("LOOSELEAF_SESSION_IDLE_CLOSE_SECONDS", "0")
        assert reaper_mod.start_session_reaper_thread() is False
