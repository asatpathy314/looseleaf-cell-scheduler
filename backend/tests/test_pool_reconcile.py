# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""Tests for bringup-time pool reconciliation (Batch 2 Phase D).

``reconcile_pool`` rebuilds the available device/port free-lists as
(expected from host config) − (held by tracked containers). It heals
drift that lease-expiry recovery cannot model — duplicate entries from
a double release, entries lost to a crashed pipeline, a grown
host.json — while never touching what a live container holds, and
never running for a remote-host pool view (empty in-memory config).
"""
from __future__ import annotations

import pytest

fakeredis = pytest.importorskip("fakeredis")

from looseleaf_backend.cpu_pool import CpuPoolConfig, RedisCpuPool
from looseleaf_backend.gpu_pool import GpuPoolConfig, RedisGpuPool


def _gpu_pool(devices=("0", "1"), ports=(9000, 9001)) -> RedisGpuPool:
    return RedisGpuPool(
        redis_client=fakeredis.FakeRedis(),
        config=GpuPoolConfig(
            prefix="test:gpu", devices=tuple(devices),
            worker_ports=tuple(ports),
        ),
    )


def _lrange(pool, key) -> list[str]:
    return [x.decode() for x in pool._redis.lrange(key, 0, -1)]


class TestGpuReconcile:
    def test_restores_lost_entries(self) -> None:
        # Drained free-lists (the "devices:0 with idle GPUs" incident),
        # nothing actually in use -> full config restored.
        pool = _gpu_pool()
        res = pool.reconcile_pool()
        assert res["devices"] == ["0", "1"]
        assert res["ports"] == ["9000", "9001"]
        assert _lrange(pool, pool._available_device_key()) == ["0", "1"]

    def test_respects_in_use(self) -> None:
        pool = _gpu_pool()
        c = pool._redis
        c.sadd(pool._all_key(), "c1")
        c.set(pool._container_device_key("c1"), "0")
        c.set(pool._container_port_key("c1"), "9000")
        res = pool.reconcile_pool()
        assert res["devices"] == ["1"]
        assert res["ports"] == ["9001"]
        assert res["in_use_devices"] == ["0"]

    def test_respects_multi_gpu_binding(self) -> None:
        pool = _gpu_pool(devices=("0", "1", "2", "3"))
        c = pool._redis
        c.sadd(pool._all_key(), "c1")
        c.set(pool._container_device_key("c1"), "1,3")
        res = pool.reconcile_pool()
        assert res["devices"] == ["0", "2"]

    def test_dedupes_double_release(self) -> None:
        # A historic double release put device 0 in the list twice —
        # reconcile self-heals at the next bringup.
        pool = _gpu_pool()
        c = pool._redis
        c.rpush(pool._available_device_key(), "0", "0", "1")
        res = pool.reconcile_pool()
        assert res["devices"] == ["0", "1"]
        assert _lrange(pool, pool._available_device_key()) == ["0", "1"]

    def test_remote_view_is_noop(self) -> None:
        # Server-side pool for a remote host has no config knowledge —
        # it must never clear that host's lists.
        pool = _gpu_pool(devices=(), ports=())
        pool._redis.rpush(pool._available_device_key(), "0")
        res = pool.reconcile_pool()
        assert res == {"skipped": True}
        assert _lrange(pool, pool._available_device_key()) == ["0"]

    def test_sets_init_key(self) -> None:
        # After reconcile, initialize_pool must not re-seed on top.
        pool = _gpu_pool()
        pool.reconcile_pool()
        pool.initialize_pool()
        assert _lrange(pool, pool._available_device_key()) == ["0", "1"]


class TestCpuReconcile:
    def test_ports_restored_minus_in_use(self) -> None:
        pool = RedisCpuPool(
            redis_client=fakeredis.FakeRedis(),
            config=CpuPoolConfig(
                prefix="test:cpu", host_id="h1",
                worker_ports=(9100, 9101, 9102),
            ),
        )
        c = pool._redis
        c.sadd(pool._all_key(), "c1")
        c.set(pool._container_port_key("c1"), "9101")
        c.rpush(pool._available_port_key(), "9100", "9100")  # drifted
        res = pool.reconcile_pool()
        assert res["ports"] == ["9100", "9102"]
        assert [
            x.decode()
            for x in c.lrange(pool._available_port_key(), 0, -1)
        ] == ["9100", "9102"]

    def test_remote_view_is_noop(self) -> None:
        pool = RedisCpuPool(
            redis_client=fakeredis.FakeRedis(),
            config=CpuPoolConfig(
                prefix="test:cpu", host_id="h1", worker_ports=(),
            ),
        )
        assert pool.reconcile_pool() == {"skipped": True}


class TestLegacyFlagMigration:
    def test_persistent_flag_gets_lease_ttl(self) -> None:
        """Pre-lease-epoch debris: a no-TTL ready_flag blocks recovery
        forever. Reconcile stamps the lease TTL so it expires into the
        recovery sweep."""
        pool = _gpu_pool()
        c = pool._redis
        c.set(pool._ready_flag_key("old-epoch-worker"), "1")  # no TTL
        assert c.ttl(pool._ready_flag_key("old-epoch-worker")) == -1
        pool.reconcile_pool()
        ttl = c.ttl(pool._ready_flag_key("old-epoch-worker"))
        assert 0 < ttl <= 3600

    def test_leased_flag_untouched(self) -> None:
        # A flag already under lease keeps its own (renewed) TTL.
        pool = _gpu_pool()
        c = pool._redis
        c.set(pool._ready_flag_key("new-worker"), "1", ex=7)
        pool.reconcile_pool()
        assert 0 < c.ttl(pool._ready_flag_key("new-worker")) <= 7

    def test_cpu_pool_stamps_too(self) -> None:
        from looseleaf_backend.cpu_pool import CpuPoolConfig, RedisCpuPool

        pool = RedisCpuPool(
            redis_client=fakeredis.FakeRedis(),
            config=CpuPoolConfig(
                prefix="test:cpu", host_id="h1", worker_ports=(9100,),
            ),
        )
        c = pool._redis
        c.set(pool._ready_flag_key("old-cpu-worker"), "1")
        pool.reconcile_pool()
        assert c.ttl(pool._ready_flag_key("old-cpu-worker")) > 0


class TestAcquireLeakByPop:
    """The live incident that emptied the pool: prefetch-driven spawns
    against a still-booting zygote raised inside start_container AFTER
    device/port were popped — no tracking existed yet, so nothing ever
    returned them. The guard releases on the way out of the raise."""

    def test_gpu_spawn_raise_returns_device_and_port(self) -> None:
        pool = _gpu_pool(devices=("0",), ports=(9000,))
        pool.initialize_pool()

        class BoomManager:
            def generate_container_name(self) -> str:
                return "w-boom"

            def start_container(self, **kw):
                raise ConnectionError("zygote still booting")

        with pytest.raises(ConnectionError):
            pool.acquire("s1", container_manager=BoomManager())
        assert _lrange(pool, pool._available_device_key()) == ["0"]
        ports = _lrange(pool, pool._available_port_key())
        assert ports == ["9000"]

    def test_cpu_spawn_raise_returns_port(self) -> None:
        pool = RedisCpuPool(
            redis_client=fakeredis.FakeRedis(),
            config=CpuPoolConfig(
                prefix="test:cpu", host_id="h1", worker_ports=(9100,),
            ),
        )
        pool.initialize_pool()

        class BoomManager:
            def start_container(self, **kw):
                raise ConnectionError("agent down")

        with pytest.raises(ConnectionError):
            pool.acquire("s1", container_manager=BoomManager())
        assert [
            x.decode()
            for x in pool._redis.lrange(pool._available_port_key(), 0, -1)
        ] == ["9100"]


class TestIdempotentRelease:
    """Live incident: a reaper close fires BOTH the server-side
    release() and (via stop_container's SIGTERM) the worker's shutdown
    release — the free-list ended as ['0','0','1','1']. Release is now
    LREM+RPUSH, so double release nets one entry."""

    def test_double_device_release_single_entry(self) -> None:
        pool = _gpu_pool()
        pool._release_device("0")
        pool._release_device("0")
        assert _lrange(pool, pool._available_device_key()) == ["0"]

    def test_double_multi_release_single_entries(self) -> None:
        pool = _gpu_pool(devices=("0", "1", "2"))
        pool._release_devices(["0", "2"])
        pool._release_devices(["0", "2"])
        assert _lrange(pool, pool._available_device_key()) == ["0", "2"]

    def test_double_port_release_both_pools(self) -> None:
        gpool = _gpu_pool()
        gpool._release_port(9000)
        gpool._release_port(9000)
        assert _lrange(gpool, gpool._available_port_key()) == ["9000"]
        cpool = RedisCpuPool(
            redis_client=fakeredis.FakeRedis(),
            config=CpuPoolConfig(
                prefix="test:cpu", host_id="h1", worker_ports=(9100,),
            ),
        )
        cpool._release_port(9100)
        cpool._release_port(9100)
        assert [
            x.decode()
            for x in cpool._redis.lrange(cpool._available_port_key(), 0, -1)
        ] == ["9100"]
