# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""Tests for the worker liveness lease (Batch 2 Phase A).

The lease contract under test:
- ``start`` sets the ready flag WITH a TTL (a claim, not a fact);
- the renewal thread extends the TTL while the worker lives;
- deleting the flag (clean shutdown / operator) makes the thread exit
  without resurrecting it;
- extra keys registered via ``renew_also`` ride the same cadence and are
  auto-dropped once their owner releases them;
- a worker that stops renewing (unclean death) is reclaimed by
  ``recover_leaked_devices`` once the TTL lapses — the end-to-end net.
"""
from __future__ import annotations

import time

import pytest

fakeredis = pytest.importorskip("fakeredis")

import looseleaf_backend._liveness as liveness_mod
from looseleaf_backend._liveness import LivenessLease
from looseleaf_backend.gpu_pool import GpuPoolConfig, RedisGpuPool

FLAG = "test:gpu:host:h1:container:w1:ready_flag"


@pytest.fixture()
def client() -> "fakeredis.FakeRedis":
    return fakeredis.FakeRedis()


def _wait_until(cond, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if cond():
            return True
        time.sleep(0.02)
    return cond()


class TestLivenessLease:
    def test_start_sets_flag_with_ttl(self, client) -> None:
        lease = LivenessLease(client, FLAG)
        lease.start()
        try:
            assert client.get(FLAG) == b"1"
            ttl = client.ttl(FLAG)
            assert 0 < ttl <= liveness_mod.TTL_SECONDS
        finally:
            lease.stop()

    def test_renewal_extends_ttl(self, client, monkeypatch) -> None:
        monkeypatch.setattr(liveness_mod, "RENEW_SECONDS", 0.05)
        lease = LivenessLease(client, FLAG)
        lease.start()
        try:
            # Artificially shorten the TTL; the renewal thread must
            # push it back up to the full lease length.
            client.expire(FLAG, 5)
            assert _wait_until(lambda: client.ttl(FLAG) > 5)
        finally:
            lease.stop()

    def test_deleted_flag_stops_thread_without_resurrection(
        self, client, monkeypatch,
    ) -> None:
        monkeypatch.setattr(liveness_mod, "RENEW_SECONDS", 0.05)
        lease = LivenessLease(client, FLAG)
        lease.start()
        # Clean-shutdown path: someone deliberately deletes the flag.
        client.delete(FLAG)
        assert _wait_until(lambda: not lease._thread.is_alive())
        # EXPIRE-only renewal can never bring the flag back.
        time.sleep(0.15)
        assert client.get(FLAG) is None

    def test_stop_halts_renewal_but_leaves_keys(self, client) -> None:
        lease = LivenessLease(client, FLAG)
        lease.start()
        lease.stop()
        assert _wait_until(lambda: not lease._thread.is_alive())
        # stop() must not touch the keys — the shutdown path deletes
        # them explicitly, in its own order.
        assert client.get(FLAG) == b"1"

    def test_renew_also_extends_extra_key(self, client, monkeypatch) -> None:
        monkeypatch.setattr(liveness_mod, "RENEW_SECONDS", 0.05)
        busy = "test:gpu:host:h1:container:w1:busy"
        client.set(busy, "1", ex=5)
        lease = LivenessLease(client, FLAG)
        lease.start()
        try:
            lease.renew_also(busy, 60)
            assert _wait_until(lambda: client.ttl(busy) > 5)
        finally:
            lease.stop()

    def test_released_extra_key_is_auto_dropped(
        self, client, monkeypatch,
    ) -> None:
        monkeypatch.setattr(liveness_mod, "RENEW_SECONDS", 0.05)
        busy = "test:gpu:host:h1:container:w1:busy"
        client.set(busy, "1", ex=60)
        lease = LivenessLease(client, FLAG)
        lease.start()
        try:
            lease.renew_also(busy, 60)
            # Owner releases the marker; renewal must notice (EXPIRE
            # returns 0) and stop tracking it — never re-create it.
            client.delete(busy)
            assert _wait_until(lambda: busy not in lease._extra)
            time.sleep(0.15)
            assert client.get(busy) is None
        finally:
            lease.stop()

    def test_redis_blip_does_not_kill_renewal(
        self, client, monkeypatch,
    ) -> None:
        monkeypatch.setattr(liveness_mod, "RENEW_SECONDS", 0.05)

        class Flaky:
            def __init__(self, inner, fail_times: int) -> None:
                self._inner = inner
                self._fail = fail_times

            def set(self, *a, **kw):
                return self._inner.set(*a, **kw)

            def expire(self, *a, **kw):
                if self._fail > 0:
                    self._fail -= 1
                    raise ConnectionError("redis blip")
                return self._inner.expire(*a, **kw)

        lease = LivenessLease(Flaky(client, fail_times=2), FLAG)
        lease.start()
        try:
            client.expire(FLAG, 5)
            # First two renewals fail; the thread must survive them and
            # eventually extend the TTL anyway.
            assert _wait_until(lambda: client.ttl(FLAG) > 5)
        finally:
            lease.stop()


class TestExpiredLeaseRecovery:
    def test_dead_worker_is_reaped_after_lease_expiry(
        self, client, monkeypatch,
    ) -> None:
        """End-to-end: a worker that stops renewing (SIGKILL) is
        reclaimed by recover_leaked_devices once its lease lapses —
        with no transitioning marker or explicit cleanup involved."""
        pool = RedisGpuPool(
            redis_client=client,
            config=GpuPoolConfig(prefix="test:gpu"),
        )
        cid = "container-sigkilled"
        name = "worker-sigkilled"
        client.sadd(pool._all_key(), cid)
        client.set(pool._container_name_key(cid), name)
        client.set(pool._container_device_key(cid), "3")
        client.set(pool._container_port_key(cid), "9100")

        # 1-second lease, renewal effectively disabled = unclean death.
        monkeypatch.setattr(liveness_mod, "TTL_SECONDS", 1)
        monkeypatch.setattr(liveness_mod, "RENEW_SECONDS", 60)
        lease = LivenessLease(client, pool._ready_flag_key(name))
        lease.start()
        lease.stop()

        # While the lease holds, the watchdog must not touch it.
        assert pool.recover_leaked_devices() == 0
        assert client.sismember(pool._all_key(), cid)

        # Lease lapses → same observable state as flag-absent → reaped.
        assert _wait_until(
            lambda: client.get(pool._ready_flag_key(name)) is None,
            timeout=3.0,
        )
        assert pool.recover_leaked_devices() == 1
        assert not client.sismember(pool._all_key(), cid)
        devices = [
            d.decode() for d in client.lrange(
                pool._available_device_key(), 0, -1,
            )
        ]
        ports = [
            p.decode() for p in client.lrange(
                pool._available_port_key(), 0, -1,
            )
        ]
        assert "3" in devices
        assert "9100" in ports
