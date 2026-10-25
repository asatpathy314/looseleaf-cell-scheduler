# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""Reserved marking + two-class eviction ordering (B2).

A reserved worker (prepared, awaiting its Run) is the LAST eviction
class: ``list_idle_workers`` returns keep-warm rows (min-L first)
before reserved rows, so GreedyDual victim picking only reaches a
reserved worker when no keep-warm victim exists.
"""
from __future__ import annotations

import pytest

fakeredis = pytest.importorskip("fakeredis")

from looseleaf_backend.gpu_pool import (
    GpuPoolConfig,
    RedisGpuPool,
)


@pytest.fixture()
def pool() -> RedisGpuPool:
    client = fakeredis.FakeRedis()
    return RedisGpuPool(
        redis_client=client,
        config=GpuPoolConfig(prefix="test:gpu"),
    )


def _seed_session(
    pool: RedisGpuPool,
    sid: str,
    container_id: str,
    container_name: str,
    anchor: int,
    loaded: list[tuple[int, int]],
    last_access: float,
) -> None:
    prefix = pool._config.prefix
    host = pool._config.host_id
    pool._redis.set(f"{prefix}:session:{sid}:gpu", container_id)
    pool._redis.set(
        f"{prefix}:host:{host}:container:{container_id}:name",
        container_name,
    )
    pool.add_session_to_host(host, sid)
    pool.set_anchor(host, sid, anchor)
    pool.set_loaded_sids(sid, loaded)
    pool.set_last_access(sid, ts=last_access)


class TestReservedFlag:
    def test_set_clear_roundtrip(self, pool: RedisGpuPool) -> None:
        assert pool.is_reserved("s1") is False
        pool.set_reserved("s1", "cell-a")
        assert pool.is_reserved("s1") is True
        pool.clear_reserved("s1")
        assert pool.is_reserved("s1") is False

    def test_reservation_transfers_to_new_cell(
        self, pool: RedisGpuPool,
    ) -> None:
        pool.set_reserved("s1", "cell-a")
        pool.set_reserved("s1", "cell-b")  # user moved to another cell
        raw = pool._decode(pool._redis.get(pool._reserved_key("s1")))
        assert raw == "cell-b"  # single key: ≤1 reservation per session

    def test_delete_warm_worker_clears_reservation(
        self, pool: RedisGpuPool,
    ) -> None:
        pool.set_reserved("s1", "cell-a")
        pool.delete_warm_worker("s1")
        assert pool.is_reserved("s1") is False

    def test_delete_session_routing_clears_reservation(
        self, pool: RedisGpuPool,
    ) -> None:
        pool.set_reserved("s1", "cell-a")
        pool.delete_session_routing("s1")
        assert pool.is_reserved("s1") is False


class TestTwoClassEviction:
    def test_reserved_sorts_after_keep_warm(
        self, pool: RedisGpuPool,
    ) -> None:
        # sid_r has the SMALLEST L but is reserved → must come last.
        _seed_session(
            pool, "sid_r", "cid_r", "name_r",
            anchor=0, loaded=[(1, 1)], last_access=100.0,
        )
        _seed_session(
            pool, "sid_a", "cid_a", "name_a",
            anchor=10, loaded=[(2, 20)], last_access=100.0,
        )
        _seed_session(
            pool, "sid_b", "cid_b", "name_b",
            anchor=5, loaded=[(3, 5)], last_access=100.0,
        )
        pool.set_reserved("sid_r", "cell-x")

        rows = pool.list_idle_workers()
        sids = [r[0] for r in rows]
        # keep-warm class first (min-L order), reserved class last.
        assert sids == ["sid_b", "sid_a", "sid_r"]

    def test_all_reserved_still_returned_min_l_first(
        self, pool: RedisGpuPool,
    ) -> None:
        _seed_session(
            pool, "sid_a", "cid_a", "name_a",
            anchor=10, loaded=[(1, 20)], last_access=100.0,
        )
        _seed_session(
            pool, "sid_b", "cid_b", "name_b",
            anchor=5, loaded=[(2, 5)], last_access=100.0,
        )
        pool.set_reserved("sid_a")
        pool.set_reserved("sid_b")
        rows = pool.list_idle_workers()
        # Reserved workers remain evictable as the last resort,
        # min-L order within the class.
        assert [r[0] for r in rows] == ["sid_b", "sid_a"]

    def test_run_consumption_restores_keep_warm_class(
        self, pool: RedisGpuPool,
    ) -> None:
        _seed_session(
            pool, "sid_r", "cid_r", "name_r",
            anchor=0, loaded=[(1, 1)], last_access=100.0,
        )
        _seed_session(
            pool, "sid_a", "cid_a", "name_a",
            anchor=10, loaded=[(2, 20)], last_access=100.0,
        )
        pool.set_reserved("sid_r", "cell-x")
        assert [r[0] for r in pool.list_idle_workers()] == [
            "sid_a", "sid_r",
        ]
        pool.clear_reserved("sid_r")  # the Run consumed the speculation
        assert [r[0] for r in pool.list_idle_workers()] == [
            "sid_r", "sid_a",
        ]
