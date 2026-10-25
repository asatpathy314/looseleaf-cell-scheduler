# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""Tests for session-close pin sweeping (Batch 2 Phase E).

Wave 1 pins unit blobs under ``{session_key}:su:unit:{uid}:g{gen}``,
which the per-var unpin loop in ``cleanup_session`` cannot see — so a
closed session's model blobs stayed pinned in the ref-store actor
forever. ``unpin_prefix`` sweeps every pin under the session prefix in
one actor message; after close, no pin for the session survives.
"""
from __future__ import annotations

from looseleaf_backend.runtime import (
    InMemoryStateStore,
    ObjectRefWrapper,
    ObjectStore,
    RayObjectRefStore,
    ServerlessRuntime,
)


class TestActorUnpinPrefix:
    def _store(self) -> RayObjectRefStore:
        # Plain-class instance — the actor wrapper adds nothing to the
        # dict logic under test.
        store = RayObjectRefStore()
        store.pin("session:s1:model", ObjectRefWrapper("r1"))
        store.pin("session:s1:su:unit:5:g3", ObjectRefWrapper("r2"))
        store.pin("session:s1:su:unit:7:g1", ObjectRefWrapper("r3"))
        store.pin("session:s10:su:unit:1:g1", ObjectRefWrapper("r4"))
        return store

    def test_sweeps_all_session_pins(self) -> None:
        store = self._store()
        assert store.unpin_prefix("session:s1:") == 3
        assert store.get_ref("session:s1:su:unit:5:g3") is None
        assert store.get_ref("session:s1:model") is None

    def test_prefix_boundary_protects_other_sessions(self) -> None:
        # "session:s1:" must not match "session:s10:..." — the trailing
        # colon is the boundary.
        store = self._store()
        store.unpin_prefix("session:s1:")
        assert store.get_ref("session:s10:su:unit:1:g1") is not None

    def test_no_match_returns_zero(self) -> None:
        store = self._store()
        assert store.unpin_prefix("session:absent:") == 0


class _RecordingObjectStore(ObjectStore):
    def __init__(self) -> None:
        self.unpinned: list[str] = []
        self.prefixes: list[str] = []

    def unpin(self, key: str) -> None:
        self.unpinned.append(key)

    def unpin_prefix(self, prefix: str) -> int:
        self.prefixes.append(prefix)
        return 2


class TestCleanupSessionSweep:
    def test_cleanup_session_sweeps_session_prefix(self) -> None:
        state = InMemoryStateStore()
        objects = _RecordingObjectStore()
        runtime = ServerlessRuntime(
            state_store=state, object_store=objects, enabled=True,
        )
        runtime.cleanup_session("s1")
        assert objects.prefixes == ["session:s1:"]

    def test_base_store_default_is_noop(self) -> None:
        # Stores without pinning must tolerate the sweep silently.
        assert ObjectStore().unpin_prefix("session:s1:") == 0
