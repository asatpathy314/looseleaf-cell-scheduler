# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""Two-pool-same-Redis isolation test.

Verifies that two ``RedisGpuPool`` (or ``RedisCpuPool``) instances with
different ``host_id`` sharing one Redis do not cross-contaminate:

- pool-internal keys (pool, container, lease) live in disjoint namespaces
- acquire on host-a's pool cannot see host-b's container registry
- release on host-a's pool does not drop host-b's container bindings
- session-scoped keys stay cross-host (a session's warm_worker JSON is
  visible from either pool)
"""
from __future__ import annotations

from typing import Tuple

import pytest

fakeredis = pytest.importorskip("fakeredis")

from looseleaf_backend.cpu_pool import CpuPoolConfig, RedisCpuPool
from looseleaf_backend.gpu_pool import GpuPoolConfig, RedisGpuPool


@pytest.fixture()
def two_gpu_pools() -> Tuple[RedisGpuPool, RedisGpuPool]:
    client = fakeredis.FakeRedis()
    pool_a = RedisGpuPool(
        redis_client=client,
        config=GpuPoolConfig(
            prefix="test:gpu",
            host_id="gpu-a",
            devices=("0", "1"),
            worker_host="10.0.0.1",
            worker_ports=(9000, 9001),
        ),
    )
    pool_b = RedisGpuPool(
        redis_client=client,
        config=GpuPoolConfig(
            prefix="test:gpu",
            host_id="gpu-b",
            devices=("0",),
            worker_host="10.0.0.2",
            worker_ports=(9000,),
        ),
    )
    return pool_a, pool_b


@pytest.fixture()
def two_cpu_pools() -> Tuple[RedisCpuPool, RedisCpuPool]:
    client = fakeredis.FakeRedis()
    pool_a = RedisCpuPool(
        redis_client=client,
        config=CpuPoolConfig(
            prefix="test:cpu",
            host_id="cpu-a",
            worker_host="10.0.0.1",
            worker_ports=(9100, 9101),
        ),
    )
    pool_b = RedisCpuPool(
        redis_client=client,
        config=CpuPoolConfig(
            prefix="test:cpu",
            host_id="cpu-b",
            worker_host="10.0.0.2",
            worker_ports=(9100,),
        ),
    )
    return pool_a, pool_b


class TestGpuPoolIsolation:
    def test_initialize_pool_is_per_host(
        self,
        two_gpu_pools: Tuple[RedisGpuPool, RedisGpuPool],
    ) -> None:
        a, b = two_gpu_pools
        a.initialize_pool()
        b.initialize_pool()
        assert a._redis.exists(a._init_key())
        assert b._redis.exists(b._init_key())
        assert a._init_key() != b._init_key()

    def test_device_pool_disjoint(
        self,
        two_gpu_pools: Tuple[RedisGpuPool, RedisGpuPool],
    ) -> None:
        a, b = two_gpu_pools
        a.initialize_pool()
        b.initialize_pool()
        # host-a has 2 devices, host-b has 1 — independent lists
        a_devs = a._redis.lrange(a._available_device_key(), 0, -1)
        b_devs = b._redis.lrange(b._available_device_key(), 0, -1)
        assert len(a_devs) == 2
        assert len(b_devs) == 1

    def test_port_pool_disjoint(
        self,
        two_gpu_pools: Tuple[RedisGpuPool, RedisGpuPool],
    ) -> None:
        a, b = two_gpu_pools
        a.initialize_pool()
        b.initialize_pool()
        assert a._redis.llen(a._available_port_key()) == 2
        assert b._redis.llen(b._available_port_key()) == 1
        assert a._available_port_key() != b._available_port_key()

    def test_warm_worker_is_cross_host(
        self,
        two_gpu_pools: Tuple[RedisGpuPool, RedisGpuPool],
    ) -> None:
        """warm_worker is session-scoped → both pools see the same record."""
        a, b = two_gpu_pools
        a.set_warm_worker("sess-1", "http://10.0.0.1:9000", "0", 9000)
        warm_from_a = a.get_warm_worker("sess-1")
        warm_from_b = b.get_warm_worker("sess-1")
        assert warm_from_a is not None
        assert warm_from_b is not None
        # Same record, both should see host_id=gpu-a (who wrote it).
        assert warm_from_a["host_id"] == "gpu-a"
        assert warm_from_b["host_id"] == "gpu-a"

    def test_transition_lock_is_cross_host(
        self,
        two_gpu_pools: Tuple[RedisGpuPool, RedisGpuPool],
    ) -> None:
        """Transition lock is session-scoped; both pools see it."""
        a, b = two_gpu_pools
        token = a.acquire_transition_lock("sess-1", "starting", ttl=60)
        assert token is not None
        # host-b cannot grab it — it's the same lock
        assert b.acquire_transition_lock("sess-1", "starting", ttl=60) is None
        a.release_transition_lock("sess-1", token)
        # Now host-b can acquire it
        assert (
            b.acquire_transition_lock("sess-1", "starting", ttl=60)
            is not None
        )

    def test_container_registry_disjoint(
        self,
        two_gpu_pools: Tuple[RedisGpuPool, RedisGpuPool],
    ) -> None:
        """Same container_id on two hosts must not collide."""
        a, b = two_gpu_pools
        cid = "containerXYZ"
        a._redis.set(a._container_port_key(cid), "9000")
        b._redis.set(b._container_port_key(cid), "9001")
        assert a.get_container_port(cid) == 9000
        assert b.get_container_port(cid) == 9001


class TestCpuPoolOnDemand:
    """The on-demand CPU pool: looseleaf-server tracks (session → container)
    bindings in Redis, but spawn / release happens via the local
    ``CpuContainerManager`` (same-host) or via HTTP RPC to a remote
    ``HostAgent`` (cross-host). No idle pool of pre-spawned containers.
    """

    def test_acquire_returns_none_when_no_capacity(self) -> None:
        """No remote agent and no local container_manager = no capacity.
        Returning ``None`` lets the dispatcher fall back to a local
        kernel rather than hanging.
        """
        client = fakeredis.FakeRedis()
        pool = RedisCpuPool(
            redis_client=client,
            config=CpuPoolConfig(
                prefix="test:cpu",
                host_id="cpu-remote",
                worker_host="10.1.1.1",
                worker_ports=(9100,),
                # No host_agent_url → not in remote mode.
            ),
        )
        pool.initialize_pool()
        # acquire with no container_manager AND no host_agent_url → bail.
        assert pool.acquire("sess-1", container_manager=None) is None

    def test_acquire_with_container_manager_writes_session_state(self) -> None:
        """Local-mode acquire (same-host as looseleaf-server) should record
        session→container, container→port, and worker_url in Redis so a
        later get_session_worker_url returns the right URL.
        """
        from unittest.mock import MagicMock

        client = fakeredis.FakeRedis()
        pool = RedisCpuPool(
            redis_client=client,
            config=CpuPoolConfig(
                prefix="test:cpu",
                host_id="cpu-a",
                worker_host="10.0.0.1",
                worker_ports=(9100,),
            ),
        )
        pool.initialize_pool()

        manager = MagicMock()
        manager.start_container.return_value = ("cid-A", "looseleaf-cpu-A")

        cid = pool.acquire("sess-1", container_manager=manager)
        assert cid == "cid-A"
        manager.start_container.assert_called_once()
        assert pool.get_session_container("sess-1") == "cid-A"
        assert pool.get_session_worker_url("sess-1") == "http://10.0.0.1:9100"

    def test_release_calls_container_manager_stop(self) -> None:
        """On release, the on-demand container is torn down — no idle
        reuse (that was the prespawn-pool model)."""
        from unittest.mock import MagicMock

        client = fakeredis.FakeRedis()
        pool = RedisCpuPool(
            redis_client=client,
            config=CpuPoolConfig(
                prefix="test:cpu",
                host_id="cpu-a",
                worker_host="10.0.0.1",
                worker_ports=(9100,),
            ),
        )
        pool.initialize_pool()
        manager = MagicMock()
        manager.start_container.return_value = ("cid-A", "looseleaf-cpu-A")

        pool.acquire("sess-1", container_manager=manager)
        pool.release("sess-1", container_manager=manager)
        manager.stop_container.assert_called_once_with("cid-A")
        # Session bookkeeping cleared.
        assert pool.get_session_container("sess-1") is None

    def test_session_scoped_keys_have_no_ttl(self) -> None:
        """Session-scoped keys must persist for the full session lifetime
        and only be deleted by ``release()`` — no reaper, no TTL."""
        from unittest.mock import MagicMock

        client = fakeredis.FakeRedis()
        pool = RedisCpuPool(
            redis_client=client,
            config=CpuPoolConfig(
                prefix="test:cpu",
                host_id="cpu-a",
                worker_host="10.0.0.1",
                worker_ports=(9100,),
            ),
        )
        pool.initialize_pool()
        manager = MagicMock()
        manager.start_container.return_value = (
            "cid-A", "looseleaf-cpu-cpu-a-9100",
        )
        pool.acquire("sess-1", container_manager=manager)

        # Every session-scoped key written by acquire should be persistent
        # (TTL == -1). The old TTL-refresh model raced its own heartbeat
        # and reaped live containers; ``release()`` is the only legitimate
        # cleanup path now.
        for key in (
            "test:cpu:host:cpu-a:lease:cid-A",
            "test:cpu:session:sess-1:cpu",
            "test:cpu:session:sess-1:worker_url",
            "looseleaf:session:sess-1:cpu_worker_host",
        ):
            assert client.ttl(key) == -1, f"{key} should be persistent"

        # heartbeat() is a no-op liveness probe — must not introduce a TTL.
        assert pool.heartbeat("sess-1") is True
        for key in (
            "test:cpu:host:cpu-a:lease:cid-A",
            "test:cpu:session:sess-1:cpu",
        ):
            assert client.ttl(key) == -1, (
                f"heartbeat must not set TTL on {key}"
            )

    def test_release_deletes_ready_flag(self) -> None:
        """release() must clean up the ready_flag/ready signal keys that
        the worker's _publish_ready writes — they have no TTL and would
        otherwise leak forever."""
        from unittest.mock import MagicMock

        client = fakeredis.FakeRedis()
        pool = RedisCpuPool(
            redis_client=client,
            config=CpuPoolConfig(
                prefix="test:cpu",
                host_id="cpu-a",
                worker_host="10.0.0.1",
                worker_ports=(9100,),
            ),
        )
        pool.initialize_pool()
        manager = MagicMock()
        manager.start_container.return_value = (
            "cid-A", "looseleaf-cpu-cpu-a-9100",
        )
        pool.acquire("sess-1", container_manager=manager)

        # Simulate the worker's _publish_ready setting the flag/signal.
        flag_key = (
            "test:cpu:host:cpu-a:container:looseleaf-cpu-cpu-a-9100:ready_flag"
        )
        signal_key = (
            "test:cpu:host:cpu-a:container:looseleaf-cpu-cpu-a-9100:ready"
        )
        client.set(flag_key, "1")
        client.rpush(signal_key, "ready")

        pool.release("sess-1", container_manager=manager)

        assert not client.exists(flag_key)
        assert not client.exists(signal_key)


class TestCpuPoolIsolation:
    def test_lease_keys_disjoint(
        self,
        two_cpu_pools: Tuple[RedisCpuPool, RedisCpuPool],
    ) -> None:
        a, b = two_cpu_pools
        assert a._lease_key("cid-1") != b._lease_key("cid-1")
        assert ":host:cpu-a:" in a._lease_key("cid-1")
        assert ":host:cpu-b:" in b._lease_key("cid-1")

    def test_ready_key_disjoint(
        self,
        two_cpu_pools: Tuple[RedisCpuPool, RedisCpuPool],
    ) -> None:
        a, b = two_cpu_pools
        assert a._ready_key("c1") != b._ready_key("c1")

    def test_session_key_cross_host(
        self,
        two_cpu_pools: Tuple[RedisCpuPool, RedisCpuPool],
    ) -> None:
        a, b = two_cpu_pools
        # Session key must be identical — a session only has one CPU worker
        assert a._session_key("sess-1") == b._session_key("sess-1")
        assert ":host:" not in a._session_key("sess-1")
