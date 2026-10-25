# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""Shared fixtures for the serverless unit-test suite.

Phase 5 (ARENA_POOL_DESIGN) made the arena pool mandatory and removed
the ``LOOSELEAF_ARENA_POOL_ENABLED`` flag: ``_ArenaOwnerActor.__init__``
now attempts to init a pool from ``LOOSELEAF_ARENA_POOL_PATH`` /
``LOOSELEAF_ARENA_POOL_SIZE_GIB`` whenever the resolved parent dir
exists. On lab machines that parent (``/mnt/hugepages``) IS a real
hugetlbfs mount holding the live host actor's ``global_pool.bin`` —
so a unit test that constructs an actor without explicit pool args
would otherwise re-mmap the production pool and re-initialize its
dlmalloc segment header, corrupting the live actor.

The autouse fixture below redirects ``LOOSELEAF_ARENA_POOL_PATH`` at
every unit test to a per-test tmp_path-rooted ``missing-dir/pool.bin``
that doesn't exist, so the init guard in
``_ArenaOwnerActor.__init__`` skips pool boot. Tests that want a
real pool (e.g. ``actor_with_pool`` in test_actor_pool.py) construct
the actor with explicit ``pool_path=`` / ``pool_size_bytes=``, which
bypasses this fixture.

Integration tests live under ``integration/`` and have their own
conftest; this file does not apply there.
"""
from __future__ import annotations
import os

# LOOSELEAF_HOST_ID is required by the save pipeline and pool from_env
# (09-config-contract 1.4 deleted the silent "default"/"local"
# fallbacks). Tests that exercise cross-host behavior override this.
os.environ.setdefault("LOOSELEAF_HOST_ID", "local")

import pytest


@pytest.fixture(autouse=True)
def _isolate_segment_registry():
    """Reset the process-wide anchored-memo registry around every test
    (docs/design/08 §3.1). Tests that go through save/restore with the
    module default ``REGISTRY`` (session key "") must not see each
    other's segments or anchors."""
    from looseleaf_backend.segments import REGISTRY
    REGISTRY.drop_all()
    yield
    REGISTRY.drop_all()


@pytest.fixture(autouse=True)
def _isolate_arena_pool_env(
    tmp_path: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    missing = tmp_path / "no-hugepages-here" / "pool.bin"
    monkeypatch.setenv("LOOSELEAF_ARENA_POOL_PATH", str(missing))
