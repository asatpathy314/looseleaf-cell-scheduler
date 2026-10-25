# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""Tests for marker lease semantics (Batch 2 Phase C).

Every Redis marker is now a lease:
- the BUSY / transitioning marker always carries a TTL; the unbounded
  /run window is kept alive by the worker's LivenessLease (renew_also),
  so a worker that dies mid-cell stops renewing, the marker expires
  with the ready_flag, and recover_leaked_devices reclaims the device —
  the exact case that used to block recovery forever;
- reserved is a bounded promise (a /run is imminent) and expires if the
  Run never comes;
- warm_worker / CPU spawn-grace carry safety TTLs;
- the CPU pool's cleanup_expired reaps a container whose worker died
  under a live session (flag gone, grace elapsed) without touching
  live or still-spawning containers.
"""
from __future__ import annotations

import time

import pytest

fakeredis = pytest.importorskip("fakeredis")

import looseleaf_backend._liveness as liveness_mod
from looseleaf_backend._liveness import LivenessLease
from looseleaf_backend.cpu_pool import CpuPoolConfig, RedisCpuPool
from looseleaf_backend.gpu_pool import GpuPoolConfig, RedisGpuPool


def _wait_until(cond, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if cond():
            return True
        time.sleep(0.02)
    return cond()


@pytest.fixture()
def gpu_pool() -> RedisGpuPool:
    return RedisGpuPool(
        redis_client=fakeredis.FakeRedis(),
        config=GpuPoolConfig(prefix="test:gpu"),
    )


class TestGpuMarkerTtls:
    def test_reserved_expires(self, gpu_pool: RedisGpuPool) -> None:
        gpu_pool.set_reserved("s1", "cell-1")
        ttl = gpu_pool._redis.ttl(gpu_pool._reserved_key("s1"))
        assert 0 < ttl <= 600

    def test_warm_worker_has_safety_ttl(
        self, gpu_pool: RedisGpuPool,
    ) -> None:
        gpu_pool.set_warm_worker("s1", "http://h:9000", "0", 9000)
        ttl = gpu_pool._redis.ttl(gpu_pool._warm_worker_key("s1"))
        assert 0 < ttl <= 86400
        # Content unaffected by the TTL.
        warm = gpu_pool.get_warm_worker("s1")
        assert warm is not None and warm["url"] == "http://h:9000"

    def test_busy_marker_expiry_unblocks_recovery(
        self, gpu_pool: RedisGpuPool,
    ) -> None:
        """A stale BUSY marker (dead worker, no renewal) must stop
        blocking recover_leaked_devices once its TTL lapses."""
        client = gpu_pool._redis
        cid, name = "c-busy-dead", "w-busy-dead"
        client.sadd(gpu_pool._all_key(), cid)
        client.set(gpu_pool._container_name_key(cid), name)
        client.set(gpu_pool._container_device_key(cid), "2")
        client.set(gpu_pool._container_port_key(cid), "9200")
        # Dead worker: no ready_flag, but BUSY marker still present.
        gpu_pool.set_transitioning(name, ttl=1)
        assert gpu_pool.recover_leaked_devices() == 0  # marker blocks
        assert _wait_until(
            lambda: not client.exists(gpu_pool._transitioning_key(name)),
        )
        assert gpu_pool.recover_leaked_devices() == 1  # now reclaimed
        devices = [
            d.decode()
            for d in client.lrange(gpu_pool._available_device_key(), 0, -1)
        ]
        assert "2" in devices


class TestDiedMidCell:
    def test_lease_renews_busy_then_death_releases_all(
        self, gpu_pool: RedisGpuPool, monkeypatch,
    ) -> None:
        """End-to-end Phase C headline: while the worker lives, the
        LivenessLease renews flag AND busy marker (a long training cell
        is untouchable); when it dies, both expire and recovery
        reclaims the device."""
        monkeypatch.setattr(liveness_mod, "TTL_SECONDS", 1)
        monkeypatch.setattr(liveness_mod, "RENEW_SECONDS", 0.05)
        client = gpu_pool._redis
        cid, name = "c-mid-cell", "w-mid-cell"
        client.sadd(gpu_pool._all_key(), cid)
        client.set(gpu_pool._container_name_key(cid), name)
        client.set(gpu_pool._container_device_key(cid), "1")
        client.set(gpu_pool._container_port_key(cid), "9300")

        lease = LivenessLease(client, gpu_pool._ready_flag_key(name))
        lease.start()
        busy_key = gpu_pool._transitioning_key(name)
        gpu_pool.set_transitioning(name, ttl=1)
        lease.renew_also(busy_key, 1)

        # Alive and renewing: several TTL periods pass, nothing reaped.
        time.sleep(0.5)
        assert client.exists(busy_key)
        assert gpu_pool.recover_leaked_devices() == 0
        assert client.sismember(gpu_pool._all_key(), cid)

        # Death = renewal stops. Both leases lapse; recovery reclaims.
        lease.stop()
        assert _wait_until(
            lambda: not client.exists(gpu_pool._ready_flag_key(name))
            and not client.exists(busy_key),
        )
        assert gpu_pool.recover_leaked_devices() == 1
        assert not client.sismember(gpu_pool._all_key(), cid)


class TestCpuDeadWorkerReap:
    def _pool(self) -> RedisCpuPool:
        return RedisCpuPool(
            redis_client=fakeredis.FakeRedis(),
            config=CpuPoolConfig(
                prefix="test:cpu",
                host_id="h1",
                worker_ports=(9100, 9101),
            ),
        )

    def _seed_bound_container(
        self, pool: RedisCpuPool, cid: str, name: str, sid: str,
        port: int, *, flag: bool, grace: bool,
    ) -> None:
        c = pool._redis
        c.sadd(pool._all_key(), cid)
        c.set(pool._container_port_key(cid), str(port))
        c.set(pool._container_name_key(cid), name)
        c.set(pool._lease_key(cid), sid)
        c.set(pool._session_key(sid), cid)
        c.set(pool._session_worker_url_key(sid), f"http://h:{port}")
        if flag:
            c.set(pool._ready_flag_key(name), "1", ex=90)
        if grace:
            c.set(pool._spawn_grace_key(cid), "1", ex=180)

    def test_live_worker_not_reaped(self) -> None:
        pool = self._pool()
        self._seed_bound_container(
            pool, "c1", "w1", "s1", 9100, flag=True, grace=False,
        )
        pool.cleanup_expired()
        assert pool._redis.sismember(pool._all_key(), "c1")
        assert pool.get_session_container("s1") == "c1"

    def test_spawning_worker_not_reaped(self) -> None:
        # Flag not yet published, but inside the spawn grace window.
        pool = self._pool()
        self._seed_bound_container(
            pool, "c1", "w1", "s1", 9100, flag=False, grace=True,
        )
        pool.cleanup_expired()
        assert pool._redis.sismember(pool._all_key(), "c1")

    def test_dead_worker_under_live_session_is_reaped(self) -> None:
        pool = self._pool()
        self._seed_bound_container(
            pool, "c1", "w1", "s1", 9100, flag=False, grace=False,
        )
        pool.cleanup_expired()
        # Container tracking + session binding gone; port back in pool.
        assert not pool._redis.sismember(pool._all_key(), "c1")
        assert pool.get_session_container("s1") is None
        ports = [
            p.decode()
            for p in pool._redis.lrange(pool._available_port_key(), 0, -1)
        ]
        assert "9100" in ports

    def test_orphan_without_lease_still_reaped(self) -> None:
        # Pre-existing behavior: lease-less container is an orphan.
        pool = self._pool()
        c = pool._redis
        c.sadd(pool._all_key(), "c9")
        c.set(pool._container_port_key("c9"), "9101")
        c.set(pool._container_name_key("c9"), "w9")
        pool.cleanup_expired()
        assert not c.sismember(pool._all_key(), "c9")
        ports = [
            p.decode()
            for p in c.lrange(pool._available_port_key(), 0, -1)
        ]
        assert "9101" in ports
