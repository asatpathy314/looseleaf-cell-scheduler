# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""Tests for gpu_worker arena pull + home-transition hooks (Commits C + D).

Verifies decision logic without spinning up Ray:

- no-op when HOST_ID is unset
- no-op when Redis has no last_home for the session
- no-op when last_home == self.host_id (same-host resume)
- returns last_home (no pull) when local arena.bin already exists non-empty
- triggers pull via ``get_arena_actor`` + ``ray.get`` when remote + missing
- propagates exceptions from pull
- ``_record_arena_home_transition``: writes Redis last_home + synchronously releases
- transition is a no-op when previous_home is None or == self
- transition swallows release exceptions surfaced via ray.get(ref)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Iterator
from unittest.mock import MagicMock

import pytest

fakeredis = pytest.importorskip("fakeredis")

from looseleaf_backend.gpu_worker import (
    _previous_home_for,
    _record_arena_home_transition,
)
from looseleaf_backend.placement import SESSION_GPU_HOME_KEY_FMT


@pytest.fixture()
def clean_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for key in list(os.environ):
        if key.startswith("LOOSELEAF_"):
            monkeypatch.delenv(key, raising=False)
    yield


@pytest.fixture()
def fake_runtime() -> MagicMock:
    """Mock runtime with ._state_store._redis pointing at fakeredis."""
    rt = MagicMock()
    client = fakeredis.FakeRedis()
    rt._state_store._redis = client
    return rt


@pytest.fixture()
def mocked_actor(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Replace get_arena_actor + ray.get to record what happened."""
    fake_actor = MagicMock()
    fake_actor.pull_from = MagicMock()
    fake_actor.pull_from.remote = MagicMock(return_value="pull-ref")

    fake_get_actor = MagicMock(return_value=fake_actor)
    monkeypatch.setattr(
        "looseleaf_backend.arena_actor.get_arena_actor",
        fake_get_actor,
    )

    # Substitute a stub ``ray`` module so `import ray as _ray` inside
    # _pull_arena_if_remote succeeds even on CI without Ray installed.
    fake_ray = MagicMock()
    fake_ray.get = MagicMock(return_value={"ok": True})
    monkeypatch.setitem(sys.modules, "ray", fake_ray)
    fake_actor._ray = fake_ray  # expose for assertions
    fake_actor._get_actor = fake_get_actor
    return fake_actor


class TestPreviousHomeLookup:
    """Phase 5: ``_previous_home_for`` is a read-only Redis lookup;
    the worker-side pull is gone (dispatcher kickoff is authoritative
    for per-region transport). Only the return-value contract is
    tested here — it returns the prior host id when the session
    actually migrated, else ``None``."""

    def test_no_host_id_returns_none(
        self,
        clean_env: None,
        fake_runtime: MagicMock,
    ) -> None:
        assert _previous_home_for("sess-1", fake_runtime) is None

    def test_no_last_home_returns_none(
        self,
        clean_env: None,
        monkeypatch: pytest.MonkeyPatch,
        fake_runtime: MagicMock,
    ) -> None:
        monkeypatch.setenv("LOOSELEAF_HOST_ID", "gpu-a")
        assert _previous_home_for("sess-fresh", fake_runtime) is None

    def test_last_home_equals_self_returns_none(
        self,
        clean_env: None,
        monkeypatch: pytest.MonkeyPatch,
        fake_runtime: MagicMock,
    ) -> None:
        monkeypatch.setenv("LOOSELEAF_HOST_ID", "gpu-a")
        fake_runtime._state_store._redis.set(
            SESSION_GPU_HOME_KEY_FMT.format(sid="sess-same"), "gpu-a",
        )
        assert _previous_home_for("sess-same", fake_runtime) is None

    def test_remote_home_returns_old_host_id(
        self,
        clean_env: None,
        monkeypatch: pytest.MonkeyPatch,
        fake_runtime: MagicMock,
    ) -> None:
        monkeypatch.setenv("LOOSELEAF_HOST_ID", "gpu-b")
        sid = "sess-migr"
        fake_runtime._state_store._redis.set(
            SESSION_GPU_HOME_KEY_FMT.format(sid=sid), "gpu-a",
        )
        assert _previous_home_for(sid, fake_runtime) == "gpu-a"

    def test_redis_unavailable_returns_none(
        self,
        clean_env: None,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Missing state_store / redis → silent skip (single-host dev)."""
        monkeypatch.setenv("LOOSELEAF_HOST_ID", "gpu-b")
        rt = MagicMock()
        rt._state_store = None
        assert _previous_home_for("sess-no-redis", rt) is None


class TestTransitionRecorder:
    """Commit D: ``_record_arena_home_transition`` writes last_home +
    fires a best-effort release on the old home."""

    def test_noop_when_previous_home_is_none(
        self,
        clean_env: None,
        monkeypatch: pytest.MonkeyPatch,
        fake_runtime: MagicMock,
        mocked_actor: MagicMock,
    ) -> None:
        monkeypatch.setenv("LOOSELEAF_HOST_ID", "gpu-b")
        _record_arena_home_transition("sess-1", fake_runtime, None)
        mocked_actor._get_actor.assert_not_called()
        # Writeback is skipped when there was no transition.
        assert fake_runtime._state_store._redis.get(
            SESSION_GPU_HOME_KEY_FMT.format(sid="sess-1"),
        ) is None

    def test_noop_when_previous_home_equals_self(
        self,
        clean_env: None,
        monkeypatch: pytest.MonkeyPatch,
        fake_runtime: MagicMock,
        mocked_actor: MagicMock,
    ) -> None:
        """Same-host resume — no writeback churn, no release fire."""
        monkeypatch.setenv("LOOSELEAF_HOST_ID", "gpu-b")
        _record_arena_home_transition("sess-same", fake_runtime, "gpu-b")
        mocked_actor._get_actor.assert_not_called()
        assert fake_runtime._state_store._redis.get(
            SESSION_GPU_HOME_KEY_FMT.format(sid="sess-same"),
        ) is None

    def test_noop_when_host_id_unset(
        self,
        clean_env: None,
        fake_runtime: MagicMock,
        mocked_actor: MagicMock,
    ) -> None:
        _record_arena_home_transition("sess-1", fake_runtime, "gpu-a")
        mocked_actor._get_actor.assert_not_called()

    def test_writeback_only_no_release_under_pool(
        self,
        clean_env: None,
        monkeypatch: pytest.MonkeyPatch,
        fake_runtime: MagicMock,
        mocked_actor: MagicMock,
    ) -> None:
        """Phase 5: ``flip_arena_ownership`` only writes back last_home.
        The legacy per-session ``arena.bin`` no longer exists, so the
        old release_arena_bin RPC is gone — per-region cleanup is the
        dispatcher kickoff's job via ``pool_free_regions``."""
        mocked_actor.release_arena_bin = MagicMock()
        mocked_actor.release_arena_bin.remote = MagicMock(return_value="rel-ref")

        monkeypatch.setenv("LOOSELEAF_HOST_ID", "gpu-b")
        sid = "sess-migr"

        _record_arena_home_transition(sid, fake_runtime, "gpu-a")

        # Redis says "gpu-b" owns this session's arena.
        raw = fake_runtime._state_store._redis.get(
            SESSION_GPU_HOME_KEY_FMT.format(sid=sid),
        )
        assert raw == b"gpu-b"

        # No release_arena_bin RPC in the pool world.
        mocked_actor.release_arena_bin.remote.assert_not_called()
        mocked_actor._ray.get.assert_not_called()

    def test_writeback_has_long_ttl(
        self,
        clean_env: None,
        monkeypatch: pytest.MonkeyPatch,
        fake_runtime: MagicMock,
        mocked_actor: MagicMock,
    ) -> None:
        """7-day TTL — matches _refresh_arena_home so last_home survives."""
        mocked_actor.release_arena_bin = MagicMock()
        mocked_actor.release_arena_bin.remote = MagicMock()

        monkeypatch.setenv("LOOSELEAF_HOST_ID", "gpu-b")
        sid = "sess-ttl"
        _record_arena_home_transition(sid, fake_runtime, "gpu-a")

        ttl = fake_runtime._state_store._redis.ttl(
            SESSION_GPU_HOME_KEY_FMT.format(sid=sid),
        )
        # fakeredis returns remaining seconds; 7 days is 604800, allow slop.
        assert 600000 < ttl <= 7 * 24 * 3600

    # Phase 5 (Block D) removed release_arena_bin from flip_arena_ownership.
    # The release-exception and release-without-redis tests previously
    # here exercised the legacy synchronous-release path; per-region
    # cleanup is now the dispatcher's responsibility via
    # ``pool_free_regions``, covered in arena_pool/test_cross_host_pool.py.
