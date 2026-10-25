# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""Tests for the cross-host migration policy (LOOSELEAF_MIGRATION_POLICY).

eager (default; the paper sim's ADOPTED migrate_policy): a migration
pulls ALL of the session's foreign-owned units — the whole session
evacuates, the source frees, the arena never scatters. closure: only
the cell's closure moves; other units stay behind on their old home.

The byte-level transfer itself is covered by the loopback dual-host
suite (tests/arena_pool/test_cross_host_pool.py); here we pin the
DECISION: which units the two collectors select under each policy.
"""
from __future__ import annotations

import pytest

fakeredis = pytest.importorskip("fakeredis")

import looseleaf_backend.dispatcher as dispatcher_mod
from looseleaf_backend.dispatcher import (
    _compute_cross_host_pool_regions,
    _compute_cross_host_unit_blobs,
    _migration_required_uids,
)
from looseleaf_backend.manifest import PersistenceManifest, SemanticUnitEntry


def _manifest_two_hosts() -> PersistenceManifest:
    """Three units: 0 = model on host-a (checkpoint, GPU regions),
    1 = helper on host-a (checkpoint), 2 = tokenizer on host-a (ray).
    The cell's closure covers ONLY unit 1 (root "helper")."""
    m = PersistenceManifest.empty()
    m.units[0] = SemanticUnitEntry(
        unit_id=0, root_names=["model"], backend="checkpoint",
        owned_sids=[10, 11], blob_ref="/x/unit_0.g2.pkl",
        arena_host="host-a", arena_layout={10: (0, 4096), 11: (4096, 4096)},
        arena_slice_size=8192,
    )
    m.units[1] = SemanticUnitEntry(
        unit_id=1, root_names=["helper"], backend="checkpoint",
        owned_sids=[12], blob_ref="/x/unit_1.g1.pkl",
        arena_host="host-a", arena_layout={12: (8192, 1024)},
        arena_slice_size=1024,
    )
    m.units[2] = SemanticUnitEntry(
        unit_id=2, root_names=["tokenizer"], backend="ray",
        arena_host="host-a",
    )
    m.root_to_unit = {"model": 0, "helper": 1, "tokenizer": 2}
    return m


@pytest.fixture()
def wired(monkeypatch):
    """Wire the collectors to a fakeredis-backed manifest."""
    client = fakeredis.FakeRedis()
    m = _manifest_two_hosts()
    m.save_redis(client, "s1")

    class _FakePlacement:
        _redis = client

    monkeypatch.setattr(
        dispatcher_mod, "_get_placement", lambda: _FakePlacement(),
    )
    return client, m


class TestRequiredUids:
    def test_eager_is_all_units(self, monkeypatch) -> None:
        monkeypatch.setenv("LOOSELEAF_MIGRATION_POLICY", "eager")
        m = _manifest_two_hosts()
        assert _migration_required_uids(
            m, ["helper"], region_closure=True,
        ) == {0, 1, 2}

    def test_closure_is_selective(self, monkeypatch) -> None:
        monkeypatch.setenv("LOOSELEAF_MIGRATION_POLICY", "closure")
        m = _manifest_two_hosts()
        assert _migration_required_uids(
            m, ["helper"], region_closure=True,
        ) == {1}

    def test_default_is_eager(self, monkeypatch) -> None:
        monkeypatch.delenv("LOOSELEAF_MIGRATION_POLICY", raising=False)
        m = _manifest_two_hosts()
        assert _migration_required_uids(
            m, ["helper"], region_closure=False,
        ) == {0, 1, 2}

    def test_bad_value_falls_back_to_eager(self, monkeypatch) -> None:
        monkeypatch.setenv("LOOSELEAF_MIGRATION_POLICY", "bogus")
        m = _manifest_two_hosts()
        assert _migration_required_uids(
            m, ["helper"], region_closure=True,
        ) == {0, 1, 2}


class TestCollectorsUnderPolicy:
    def test_eager_migration_pulls_whole_session(
        self, wired, monkeypatch,
    ) -> None:
        monkeypatch.setenv("LOOSELEAF_MIGRATION_POLICY", "eager")
        regions_by_src, region_to_uid = _compute_cross_host_pool_regions(
            "s1", ["helper"], target="host-b",
        )
        # Both checkpoint units' GPU regions move, not just the closure's.
        rids = {rid for specs in regions_by_src.values() for rid, _ in specs}
        assert {0, 1} <= rids
        blobs = _compute_cross_host_unit_blobs("s1", ["helper"], "host-b")
        names = [n for ns in blobs.values() for n in ns]
        assert sorted(names) == ["unit_0.g2.pkl", "unit_1.g1.pkl"]
        assert set(blobs) == {"host-a"}

    def test_closure_migration_pulls_only_closure(
        self, wired, monkeypatch,
    ) -> None:
        monkeypatch.setenv("LOOSELEAF_MIGRATION_POLICY", "closure")
        regions_by_src, _ = _compute_cross_host_pool_regions(
            "s1", ["helper"], target="host-b",
        )
        rids = {rid for specs in regions_by_src.values() for rid, _ in specs}
        assert 1 in rids and 0 not in rids  # model stays behind (scatters)
        blobs = _compute_cross_host_unit_blobs("s1", ["helper"], "host-b")
        names = [n for ns in blobs.values() for n in ns]
        assert names == ["unit_1.g1.pkl"]

    def test_no_migration_is_noop_either_way(
        self, wired, monkeypatch,
    ) -> None:
        # Target == owner: the foreign filter yields nothing — eager
        # never causes same-host traffic.
        monkeypatch.setenv("LOOSELEAF_MIGRATION_POLICY", "eager")
        regions_by_src, _ = _compute_cross_host_pool_regions(
            "s1", ["helper"], target="host-a",
        )
        assert regions_by_src == {}
        assert _compute_cross_host_unit_blobs("s1", ["helper"], "host-a") == {}

    def test_ray_units_never_produce_blob_pulls(
        self, wired, monkeypatch,
    ) -> None:
        # Unit 2 is ray-backend: its blob lives in the Ray object
        # store, not a file — even eager must skip it.
        monkeypatch.setenv("LOOSELEAF_MIGRATION_POLICY", "eager")
        blobs = _compute_cross_host_unit_blobs("s1", ["helper"], "host-b")
        names = [n for ns in blobs.values() for n in ns]
        assert not any("unit_2" in n for n in names)
