# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""Tests for dispatcher._maybe_kickoff_arena_pull (Phase 2 Commit E).

Verifies the parallel-pull helper without spinning up Ray or Redis:

- returns None when no prior home, or prior home equals target
- returns a Task when prior home != target, task calls ray.get(pull_ref)
- returns None when placement lookup raises (degrade to worker-side retry)
- returns None when ray import or actor lookup fails
- a slow pull + slow spawn run in parallel (wall time ≈ max, not sum)
"""
from __future__ import annotations

import asyncio
import sys
import time
from typing import Optional
from unittest.mock import MagicMock

import pytest

from looseleaf_backend.dispatcher import _maybe_kickoff_arena_pull


@pytest.fixture()
def mocked_placement(monkeypatch: pytest.MonkeyPatch):
    """Replace dispatcher._get_placement with a MagicMock whose
    .host_for_session_gpu(sid) is caller-controlled."""
    placement = MagicMock()
    placement.host_for_session_gpu = MagicMock(return_value=None)
    monkeypatch.setattr(
        "looseleaf_backend.dispatcher._get_placement",
        lambda: placement,
    )
    return placement


@pytest.fixture()
def mocked_actor_and_ray(monkeypatch: pytest.MonkeyPatch):
    """Mock get_arena_actor + install a stub ray module so the kickoff
    can import ray and call actor.pull_from.remote(...).

    Returns a MagicMock where:
      .pull_from.remote(...) returns 'pull-ref'
      ._ray.get is the (thread-safe) get stub — tests can side-effect it.
    """
    fake_actor = MagicMock()
    fake_actor.pull_from = MagicMock()
    fake_actor.pull_from.remote = MagicMock(return_value="pull-ref")

    fake_get_actor = MagicMock(return_value=fake_actor)
    monkeypatch.setattr(
        "looseleaf_backend.arena_actor.get_arena_actor",
        fake_get_actor,
    )

    fake_ray = MagicMock()
    fake_ray.get = MagicMock(return_value={"ok": True})
    monkeypatch.setitem(sys.modules, "ray", fake_ray)

    fake_actor._ray = fake_ray
    fake_actor._get_actor = fake_get_actor
    return fake_actor


class TestNoOp:
    @pytest.mark.asyncio
    async def test_no_last_home_returns_none(
        self, mocked_placement, mocked_actor_and_ray,
    ) -> None:
        mocked_placement.host_for_session_gpu.return_value = None
        assert _maybe_kickoff_arena_pull("sess-1", "gpu-b") is None
        mocked_actor_and_ray._get_actor.assert_not_called()

    @pytest.mark.asyncio
    async def test_same_host_returns_none(
        self, mocked_placement, mocked_actor_and_ray,
    ) -> None:
        mocked_placement.host_for_session_gpu.return_value = "gpu-b"
        assert _maybe_kickoff_arena_pull("sess-1", "gpu-b") is None
        mocked_actor_and_ray._get_actor.assert_not_called()

    @pytest.mark.asyncio
    async def test_placement_error_returns_none(
        self, mocked_placement, mocked_actor_and_ray,
    ) -> None:
        """Placement lookup failures must not crash the dispatcher —
        fall back to worker-side retry."""
        mocked_placement.host_for_session_gpu.side_effect = RuntimeError(
            "redis down",
        )
        assert _maybe_kickoff_arena_pull("sess-1", "gpu-b") is None
        mocked_actor_and_ray._get_actor.assert_not_called()

    @pytest.mark.asyncio
    async def test_actor_remote_call_error_returns_none(
        self, mocked_placement, mocked_actor_and_ray,
    ) -> None:
        """If actor.pull_from.remote raises synchronously (e.g. Ray
        not initialized), kickoff degrades to None — worker retries."""
        mocked_placement.host_for_session_gpu.return_value = "gpu-a"
        mocked_actor_and_ray.pull_from.remote.side_effect = RuntimeError(
            "ray not initialized",
        )
        assert _maybe_kickoff_arena_pull("sess-1", "gpu-b") is None


# Phase 5 (Block D) removed the flag-off whole-arena ``pull_from`` path
# that TestKickoff / TestParallelism exercised. ``_maybe_kickoff_arena_pull``
# now delegates to ``_maybe_kickoff_pool_pull`` (per-region pull); the
# pool path is covered by ``arena_pool/test_cross_host_pool.py`` at the
# actor level. The "returns None on edge cases" tests above still cover
# the kickoff dispatcher's error / no-op branches.


class TestMultiWriterClosure:
    """Fix 2: dispatcher walks ``manifest.units`` and buckets buf_idxs
    by each unit's ``oob_host``. Writers ≠ target get pulled from in
    parallel."""

    def test_computes_writer_to_idxs_from_manifest(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from looseleaf_backend.dispatcher import (
            _compute_oob_writer_to_idxs,
        )
        from looseleaf_backend.manifest import (
            PersistenceManifest, SemanticUnitEntry,
        )

        manifest = PersistenceManifest.empty()
        manifest.units[1] = SemanticUnitEntry(
            unit_id=1, root_names=["x"], backend="checkpoint",
            oob_range=(0, 2), oob_host="gpu-a",
        )
        manifest.units[2] = SemanticUnitEntry(
            unit_id=2, root_names=["y"], backend="checkpoint",
            oob_range=(2, 4), oob_host="cpu-c",
        )
        manifest.units[3] = SemanticUnitEntry(
            unit_id=3, root_names=["z"], backend="checkpoint",
            oob_range=(4, 5), oob_host="gpu-b",   # target — should be excluded
        )
        manifest.root_to_unit = {"x": 1, "y": 2, "z": 3}

        fake_placement = MagicMock()
        fake_placement._redis = MagicMock()
        monkeypatch.setattr(
            "looseleaf_backend.dispatcher._get_placement",
            lambda: fake_placement,
        )
        monkeypatch.setattr(
            "looseleaf_backend.manifest.PersistenceManifest.load_redis",
            classmethod(lambda cls, _r, _s: manifest),
        )

        result = _compute_oob_writer_to_idxs(
            "sess", ["x", "y", "z"], target="gpu-b",
        )
        assert result == {
            "gpu-a": [0, 1],
            "cpu-c": [2, 3],
        }

    def test_excludes_units_missing_oob_host(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from looseleaf_backend.dispatcher import (
            _compute_oob_writer_to_idxs,
        )
        from looseleaf_backend.manifest import (
            PersistenceManifest, SemanticUnitEntry,
        )

        manifest = PersistenceManifest.empty()
        # Legacy entry: has oob_range but no oob_host (pre-Fix 2).
        manifest.units[1] = SemanticUnitEntry(
            unit_id=1, root_names=["x"], backend="checkpoint",
            oob_range=(0, 2), oob_host=None,
        )
        manifest.root_to_unit = {"x": 1}

        fake_placement = MagicMock()
        fake_placement._redis = MagicMock()
        monkeypatch.setattr(
            "looseleaf_backend.dispatcher._get_placement",
            lambda: fake_placement,
        )
        monkeypatch.setattr(
            "looseleaf_backend.manifest.PersistenceManifest.load_redis",
            classmethod(lambda cls, _r, _s: manifest),
        )

        result = _compute_oob_writer_to_idxs("sess", ["x"], target="gpu-b")
        # Missing oob_host → can't dispatch pull; worker-side fallback
        # (local layout) handles it if at all possible.
        assert result == {}
