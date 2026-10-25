# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""Tests for the per-session prefetch mailbox in RedisGpuPool.

The endpoint /serverless/prefetch HSETs a per-cell item into the mailbox
(last write per cell wins). The worker /drain pops items one-by-one with
an atomic Lua script and warms each cell independently. There is no
union across cells — strict per-cell minimum dependency sets.
"""
from __future__ import annotations

import pytest

fakeredis = pytest.importorskip("fakeredis")

from looseleaf_backend.gpu_pool import GpuPoolConfig, RedisGpuPool


@pytest.fixture()
def pool() -> RedisGpuPool:
    client = fakeredis.FakeRedis()
    return RedisGpuPool(
        redis_client=client,
        config=GpuPoolConfig(prefix="test:gpu"),
    )


class TestPrefetchMailbox:
    def test_put_and_pop_single_cell(self, pool: RedisGpuPool) -> None:
        pool.put_prefetch_item(
            "s1", "cell-a",
            refs=["model", "tokenizer"],
            ref_imports=[
                {"module": "torch", "definition": "torch"},
                {"module": "transformers", "definition": "AutoModel"},
            ],
        )

        item = pool.pop_prefetch_item("s1")
        assert item is not None
        cell_id, refs, imports = item
        assert cell_id == "cell-a"
        assert refs == ["model", "tokenizer"]
        assert {imp["module"] for imp in imports} == {"torch", "transformers"}

        # Mailbox is now empty.
        assert pool.pop_prefetch_item("s1") is None

    def test_overwrite_keeps_only_latest_payload_per_cell(
        self, pool: RedisGpuPool
    ) -> None:
        """Two prefetches for the same cell — last write wins."""
        pool.put_prefetch_item(
            "s1", "cell-a",
            refs=["model"],
            ref_imports=[{"module": "torch", "definition": "torch"}],
        )
        pool.put_prefetch_item(
            "s1", "cell-a",
            refs=["model", "tokenizer"],
            ref_imports=[
                {"module": "torch", "definition": "torch"},
                {"module": "transformers", "definition": "AutoModel"},
            ],
        )

        item = pool.pop_prefetch_item("s1")
        assert item is not None
        cell_id, refs, imports = item
        assert cell_id == "cell-a"
        assert set(refs) == {"model", "tokenizer"}
        assert len(imports) == 2

        # No second item — overwrite did not duplicate.
        assert pool.pop_prefetch_item("s1") is None

    def test_drain_loop_processes_each_cell_separately(
        self, pool: RedisGpuPool
    ) -> None:
        """Multiple cells in the mailbox — each drained as its own item.

        The worker /drain loop pops items one-by-one and calls warmup
        per cell. There is no union: each pop returns exactly one cell's
        deps so warmup_container() honors the per-cell minimum set.
        """
        pool.put_prefetch_item(
            "s1", "cell-a",
            refs=["model"],
            ref_imports=[{"module": "torch", "definition": "torch"}],
        )
        pool.put_prefetch_item(
            "s1", "cell-b",
            refs=["dataset"],
            ref_imports=[{"module": "datasets", "definition": "load_dataset"}],
        )

        seen: dict[str, dict] = {}
        while True:
            item = pool.pop_prefetch_item("s1")
            if item is None:
                break
            cell_id, refs, imports = item
            assert cell_id not in seen, "duplicate pop for same cell"
            seen[cell_id] = {"refs": refs, "imports": imports}

        assert set(seen.keys()) == {"cell-a", "cell-b"}
        assert seen["cell-a"]["refs"] == ["model"]
        assert seen["cell-b"]["refs"] == ["dataset"]
        assert seen["cell-a"]["imports"][0]["module"] == "torch"
        assert seen["cell-b"]["imports"][0]["module"] == "datasets"

    def test_pop_is_destructive(self, pool: RedisGpuPool) -> None:
        """A successful pop removes the item from the mailbox."""
        pool.put_prefetch_item(
            "s1", "cell-a",
            refs=["model"],
            ref_imports=[{"module": "torch", "definition": "torch"}],
        )

        first = pool.pop_prefetch_item("s1")
        assert first is not None

        # Second pop returns None — popping is destructive.
        assert pool.pop_prefetch_item("s1") is None

    def test_session_isolation(self, pool: RedisGpuPool) -> None:
        pool.put_prefetch_item(
            "s1", "cell-a",
            refs=["model"],
            ref_imports=[{"module": "torch", "definition": "torch"}],
        )
        pool.put_prefetch_item(
            "s2", "cell-a",
            refs=["data"],
            ref_imports=[{"module": "numpy", "definition": "np"}],
        )

        item_s1 = pool.pop_prefetch_item("s1")
        item_s2 = pool.pop_prefetch_item("s2")
        assert item_s1 is not None and item_s2 is not None
        _, refs_s1, _ = item_s1
        _, refs_s2, _ = item_s2
        assert refs_s1 == ["model"]
        assert refs_s2 == ["data"]

    def test_pop_empty_returns_none(self, pool: RedisGpuPool) -> None:
        assert pool.pop_prefetch_item("nonexistent") is None

    def test_clear_mailbox(self, pool: RedisGpuPool) -> None:
        pool.put_prefetch_item(
            "s1", "cell-a",
            refs=["model"],
            ref_imports=[{"module": "torch", "definition": "torch"}],
        )
        pool.put_prefetch_item(
            "s1", "cell-b",
            refs=["data"],
            ref_imports=[],
        )

        pool.clear_prefetch_mailbox("s1")
        assert pool.pop_prefetch_item("s1") is None

    def test_late_write_during_drain_is_picked_up_by_loop(
        self, pool: RedisGpuPool
    ) -> None:
        """A new put_prefetch_item that races a drain loop is picked up.

        Because pop_prefetch_item is atomic (Lua HKEYS+HGET+HDEL), the
        drain loop's next iteration will see the new item without any
        ad-hoc race protection.
        """
        pool.put_prefetch_item(
            "s1", "cell-a",
            refs=["model"],
            ref_imports=[],
        )

        # Iter 1: pop A.
        item = pool.pop_prefetch_item("s1")
        assert item is not None
        assert item[0] == "cell-a"

        # Simulate concurrent endpoint write before the loop's next pop.
        pool.put_prefetch_item(
            "s1", "cell-b",
            refs=["dataset"],
            ref_imports=[],
        )

        # Iter 2: pop B (the late write).
        item = pool.pop_prefetch_item("s1")
        assert item is not None
        assert item[0] == "cell-b"

        # Iter 3: empty.
        assert pool.pop_prefetch_item("s1") is None

    def test_overwrite_to_empty_clears_cell_payload(
        self, pool: RedisGpuPool
    ) -> None:
        """If a re-prefetch reduces deps to empty, that's what drain sees."""
        pool.put_prefetch_item(
            "s1", "cell-a",
            refs=["model"],
            ref_imports=[{"module": "torch", "definition": "torch"}],
        )
        pool.put_prefetch_item(
            "s1", "cell-a",
            refs=[],
            ref_imports=[],
        )

        item = pool.pop_prefetch_item("s1")
        assert item is not None
        cell_id, refs, imports = item
        assert cell_id == "cell-a"
        assert refs == []
        assert imports == []


class TestTransitionLock:
    """Tests for the per-session transition lock state machine."""

    def test_acquire_and_release(self, pool: RedisGpuPool) -> None:
        token = pool.acquire_transition_lock("s1", "starting")
        assert token is not None
        assert pool.get_transition_state("s1") == "starting"

        released = pool.release_transition_lock("s1", token)
        assert released is True
        assert pool.get_transition_state("s1") is None

    def test_acquire_fails_when_held(self, pool: RedisGpuPool) -> None:
        token = pool.acquire_transition_lock("s1", "starting")
        assert token is not None

        second = pool.acquire_transition_lock("s1", "stopping")
        assert second is None

        pool.release_transition_lock("s1", token)

    def test_release_wrong_token_is_noop(self, pool: RedisGpuPool) -> None:
        token = pool.acquire_transition_lock("s1", "starting")
        assert token is not None

        released = pool.release_transition_lock("s1", "bogus-token")
        assert released is False
        assert pool.get_transition_state("s1") == "starting"

        # No done signal should have been pushed (bug fix: CAS-failed
        # release must not wake waiters).
        done_key = pool._transition_done_key("s1")
        assert pool._redis.llen(done_key) == 0

        pool.release_transition_lock("s1", token)

    def test_stopping_blocks_starting(self, pool: RedisGpuPool) -> None:
        """If a worker holds 'stopping', a spawn attempt must wait."""
        stop_token = pool.acquire_transition_lock("s1", "stopping")
        assert stop_token is not None
        assert pool.get_transition_state("s1") == "stopping"

        start_token = pool.acquire_transition_lock("s1", "starting")
        assert start_token is None

        pool.release_transition_lock("s1", stop_token)
        assert pool.get_transition_state("s1") is None

        start_token = pool.acquire_transition_lock("s1", "starting")
        assert start_token is not None
        pool.release_transition_lock("s1", start_token)

    def test_session_isolation(self, pool: RedisGpuPool) -> None:
        t1 = pool.acquire_transition_lock("s1", "starting")
        t2 = pool.acquire_transition_lock("s2", "stopping")
        assert t1 is not None
        assert t2 is not None
        assert pool.get_transition_state("s1") == "starting"
        assert pool.get_transition_state("s2") == "stopping"

        pool.release_transition_lock("s1", t1)
        pool.release_transition_lock("s2", t2)

    def test_wait_returns_immediately_when_no_lock(
        self, pool: RedisGpuPool,
    ) -> None:
        # No lock held — should return immediately without blocking.
        pool.wait_for_transition_done("s1")

    def test_release_pushes_done_signal(self, pool: RedisGpuPool) -> None:
        token = pool.acquire_transition_lock("s1", "starting")
        assert token is not None
        pool.release_transition_lock("s1", token)

        done_key = pool._transition_done_key("s1")
        length = pool._redis.llen(done_key)
        assert length >= 1

    def test_get_state_returns_none_for_unknown_session(
        self, pool: RedisGpuPool,
    ) -> None:
        assert pool.get_transition_state("nonexistent") is None

    def test_wait_blocks_until_released(self, pool: RedisGpuPool) -> None:
        """wait_for_transition_done only returns after state becomes None."""
        token = pool.acquire_transition_lock("s1", "stopping")
        assert token is not None

        # Release the lock — done signal is pushed.
        pool.release_transition_lock("s1", token)

        # Now wait should return immediately (state is None).
        pool.wait_for_transition_done("s1")
        assert pool.get_transition_state("s1") is None

    def test_cas_fail_does_not_wake_waiter(self, pool: RedisGpuPool) -> None:
        """A CAS-failed release must not push a done signal."""
        token = pool.acquire_transition_lock("s1", "starting")
        assert token is not None

        # Wrong token → CAS fail → no signal
        pool.release_transition_lock("s1", "wrong")
        done_key = pool._transition_done_key("s1")
        assert pool._redis.llen(done_key) == 0
        # Lock still held
        assert pool.get_transition_state("s1") == "starting"

        # Correct token → CAS success → signal pushed
        pool.release_transition_lock("s1", token)
        assert pool._redis.llen(done_key) == 1
        assert pool.get_transition_state("s1") is None


class TestDeleteSessionRouting:
    """Tests for delete_session_routing + release_device_and_port."""

    def _setup_worker(self, pool: RedisGpuPool, sid: str = "s1") -> str:
        """Simulate a fully-routed worker: session keys + container keys."""
        pool.initialize_pool()
        container_id = "42"
        prefix = pool._config.prefix
        r = pool._redis
        # Session-level routing
        r.set(pool._session_key(sid), container_id)
        r.set(pool._session_device_key(sid), "0")
        r.set(pool._session_worker_url_key(sid), "http://127.0.0.1:9000")
        r.set(pool._session_num_gpus_key(sid), "1")
        pool.set_warm_worker(sid, "http://127.0.0.1:9000", "0", 9000)
        # Container-level routing
        r.sadd(pool._all_key(), container_id)
        r.set(pool._container_name_key(container_id), "gpu-worker-1")
        r.set(pool._container_device_key(container_id), "0")
        r.set(pool._container_port_key(container_id), "9000")
        r.set(pool._ready_flag_key("gpu-worker-1"), "1")
        return container_id

    def test_delete_session_routing_clears_all_keys(
        self, pool: RedisGpuPool,
    ) -> None:
        cid = self._setup_worker(pool, "s1")

        pool.delete_session_routing("s1", container_id=cid)

        assert pool.get_warm_worker("s1") is None
        assert pool.get_session_container("s1") is None
        assert pool.get_session_worker_url("s1") is None
        assert pool.get_session_num_gpus("s1") is None
        assert pool.get_container_name(cid) is None
        assert not pool.is_container_ready(cid)

    def test_delete_session_routing_without_container_id(
        self, pool: RedisGpuPool,
    ) -> None:
        """When container_id is None, only session keys are deleted."""
        cid = self._setup_worker(pool, "s1")

        pool.delete_session_routing("s1")

        # Session keys gone
        assert pool.get_warm_worker("s1") is None
        assert pool.get_session_container("s1") is None
        # Container keys still exist
        assert pool.get_container_name(cid) == "gpu-worker-1"

    def test_delete_does_not_release_device_port(
        self, pool: RedisGpuPool,
    ) -> None:
        """delete_session_routing must NOT rpush device/port back."""
        pool.initialize_pool()
        cid = self._setup_worker(pool, "s1")
        dev_key = pool._available_device_key()
        port_key = pool._available_port_key()
        devs_before = pool._redis.llen(dev_key)
        ports_before = pool._redis.llen(port_key)

        pool.delete_session_routing("s1", container_id=cid)

        assert pool._redis.llen(dev_key) == devs_before
        assert pool._redis.llen(port_key) == ports_before

    def test_release_device_and_port(self, pool: RedisGpuPool) -> None:
        r = pool._redis
        pool_with_hw = RedisGpuPool(
            redis_client=r,
            config=GpuPoolConfig(
                prefix="test:gpu",
                devices=("0", "1"),
                worker_ports=(9000, 9001),
            ),
        )
        pool_with_hw.initialize_pool()
        # Drain a device and port to simulate worker holding them
        r.lpop(pool_with_hw._available_device_key())
        r.lpop(pool_with_hw._available_port_key())
        devs_before = r.llen(pool_with_hw._available_device_key())
        ports_before = r.llen(pool_with_hw._available_port_key())

        pool_with_hw.release_device_and_port("0", 9000)

        assert r.llen(pool_with_hw._available_device_key()) == devs_before + 1
        assert r.llen(pool_with_hw._available_port_key()) == ports_before + 1

    def test_release_multi_gpu_device(self, pool: RedisGpuPool) -> None:
        r = pool._redis
        pool_with_hw = RedisGpuPool(
            redis_client=r,
            config=GpuPoolConfig(
                prefix="test:gpu",
                devices=("0", "1", "2", "3"),
                worker_ports=(9000,),
            ),
        )
        pool_with_hw.initialize_pool()
        for _ in range(3):
            r.lpop(pool_with_hw._available_device_key())
        devs_before = r.llen(pool_with_hw._available_device_key())

        pool_with_hw.release_device_and_port("0,1,2", None)

        assert r.llen(pool_with_hw._available_device_key()) == devs_before + 3

    def test_release_none_is_safe(self, pool: RedisGpuPool) -> None:
        pool.initialize_pool()
        pool.release_device_and_port(None, None)


class TestFreeGpuCount:
    """Phase 4 placement helper: free_gpu_count wraps Redis LLEN on
    the host-scoped available-device list."""

    def _make_pool(self, devices: tuple[str, ...], host_id: str = "h1"):
        client = fakeredis.FakeRedis()
        return RedisGpuPool(
            redis_client=client,
            config=GpuPoolConfig(
                prefix="test:gpu",
                devices=devices,
                worker_ports=(9000,) * len(devices),
                host_id=host_id,
            ),
        )

    def test_zero_before_initialize(self) -> None:
        """Fresh pool, never initialized → LLEN on non-existent key
        returns 0, which we expose as 0."""
        pool = self._make_pool(("0", "1"))
        assert pool.free_gpu_count() == 0

    def test_full_capacity_after_init(self) -> None:
        """After initialize_pool, all devices are in the available list."""
        pool = self._make_pool(("0", "1", "2", "3"))
        pool.initialize_pool()
        assert pool.free_gpu_count() == 4

    def test_decrements_on_acquire(self) -> None:
        pool = self._make_pool(("0", "1", "2"))
        pool.initialize_pool()
        assert pool.free_gpu_count() == 3
        pool._acquire_device()
        assert pool.free_gpu_count() == 2
        pool._acquire_device()
        assert pool.free_gpu_count() == 1

    def test_increments_on_release(self) -> None:
        pool = self._make_pool(("0", "1"))
        pool.initialize_pool()
        d = pool._acquire_device()
        assert pool.free_gpu_count() == 1
        pool._release_device(d)
        assert pool.free_gpu_count() == 2

    def test_isolated_per_host(self) -> None:
        """Two pools backed by the same redis but different host_ids
        do not share their device lists."""
        client = fakeredis.FakeRedis()
        pool_a = RedisGpuPool(
            redis_client=client,
            config=GpuPoolConfig(
                prefix="test:gpu",
                devices=("0", "1"),
                worker_ports=(9000, 9001),
                host_id="host-a",
            ),
        )
        pool_b = RedisGpuPool(
            redis_client=client,
            config=GpuPoolConfig(
                prefix="test:gpu",
                devices=("0", "1", "2"),
                worker_ports=(9000, 9001, 9002),
                host_id="host-b",
            ),
        )
        pool_a.initialize_pool()
        pool_b.initialize_pool()
        assert pool_a.free_gpu_count() == 2
        assert pool_b.free_gpu_count() == 3
        pool_a._acquire_device()
        assert pool_a.free_gpu_count() == 1
        assert pool_b.free_gpu_count() == 3   # host-b unaffected

    def test_redis_error_returns_zero(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """If Redis throws (network glitch, disconnected), placement
        treats the host as unavailable rather than crashing."""
        pool = self._make_pool(("0",))
        pool.initialize_pool()

        def _boom(*_a, **_k) -> None:
            raise RuntimeError("redis down")
        monkeypatch.setattr(pool._redis, "llen", _boom)
        assert pool.free_gpu_count() == 0


class TestTransitioningMarker:
    """Tests for the per-container BUSY marker that prevents the watchdog
    from reaping containers with in-flight work.

    Post-refactor (Batch 2 Phase C): the marker is a single bit with
    lease semantics — presence means BUSY, value is always ``"1"``, and
    SET always carries a TTL (renewed by the worker's LivenessLease for
    unbounded windows). The ``phase`` parameter is accepted but ignored.
    """

    def test_set_and_clear(self, pool: RedisGpuPool) -> None:
        pool.set_transitioning("c-abc", ttl=90)
        key = pool._transitioning_key("c-abc")
        assert pool._redis.exists(key) == 1
        # Marker value is the single-bit placeholder regardless of the
        # phase string passed in.
        assert pool._decode(pool._redis.get(key)) == "1"
        pool.clear_transitioning("c-abc")
        assert pool._redis.exists(key) == 0

    def test_set_is_idempotent(self, pool: RedisGpuPool) -> None:
        # Repeated sets land on the same single-bit value.
        for _ in range(3):
            pool.set_transitioning("c-y", ttl=90)
            key = pool._transitioning_key("c-y")
            assert pool._decode(pool._redis.get(key)) == "1"

    def test_marker_always_has_ttl(self, pool: RedisGpuPool) -> None:
        # Phase C inverted the old no-TTL contract: the marker is a
        # lease, so SET must always carry an expiry. A persistent
        # marker from a dead claimant would block recovery forever.
        pool.set_transitioning("c-z", ttl=90)
        ttl = pool._redis.ttl(pool._transitioning_key("c-z"))
        assert 0 < ttl <= 90

    def test_clear_when_absent_is_noop(self, pool: RedisGpuPool) -> None:
        # No marker set — clear should not raise.
        pool.clear_transitioning("c-never-set")

    def test_watchdog_skips_transitioning_container(
        self, pool: RedisGpuPool,
    ) -> None:
        """Watchdog must not reap a container whose transitioning marker
        is set, even if its ready_flag is missing."""
        # Set up: container in _all_key, with device/port, name, BUT no
        # ready_flag — i.e. the spawn-window state.
        cid = "container-spawn"
        name = "marimo-worker-spawn"
        pool._redis.sadd(pool._all_key(), cid)
        pool._redis.set(pool._container_name_key(cid), name)
        pool._redis.set(pool._container_device_key(cid), "0")
        pool._redis.set(pool._container_port_key(cid), "9000")
        # Pre-seed available pools so we can detect false-positive recovery.
        pool._redis.rpush(pool._available_device_key(), "9")
        pool._redis.rpush(pool._available_port_key(), "9999")
        n_devices_before = pool._redis.llen(pool._available_device_key())
        n_ports_before = pool._redis.llen(pool._available_port_key())

        # WITHOUT marker: watchdog would reap (no ready_flag).
        # WITH marker: watchdog must skip.
        pool.set_transitioning(name, ttl=90)
        recovered = pool.recover_leaked_devices()

        assert recovered == 0
        # Available pools unchanged — nothing was released back.
        assert pool._redis.llen(pool._available_device_key()) == n_devices_before
        assert pool._redis.llen(pool._available_port_key()) == n_ports_before
        # Container still in _all_key.
        assert pool._redis.sismember(pool._all_key(), cid)

    def test_watchdog_reaps_after_marker_expires(
        self, pool: RedisGpuPool,
    ) -> None:
        """When the transitioning marker is gone AND ready_flag is absent,
        the container is reaped (SIGKILL recovery path)."""
        cid = "container-dead"
        name = "marimo-worker-dead"
        pool._redis.sadd(pool._all_key(), cid)
        pool._redis.set(pool._container_name_key(cid), name)
        pool._redis.set(pool._container_device_key(cid), "0")
        pool._redis.set(pool._container_port_key(cid), "9001")
        # Simulate spawn that started and crashed: marker was set then
        # expired (we just DEL it to simulate expiry).
        pool.set_transitioning(name, ttl=90)
        pool.clear_transitioning(name)

        recovered = pool.recover_leaked_devices()
        assert recovered == 1
        # Container should be gone from _all_key.
        assert not pool._redis.sismember(pool._all_key(), cid)
        # Device/port returned to the available pools.
        devices = [pool._decode(d) for d in pool._redis.lrange(
            pool._available_device_key(), 0, -1)]
        ports = [pool._decode(p) for p in pool._redis.lrange(
            pool._available_port_key(), 0, -1)]
        assert "0" in devices
        assert "9001" in ports

    def test_watchdog_skips_when_ready_flag_present(
        self, pool: RedisGpuPool,
    ) -> None:
        """Sanity: pre-existing behavior is not regressed. Container with
        ready_flag (no marker needed) is skipped."""
        cid = "container-live"
        name = "marimo-worker-live"
        pool._redis.sadd(pool._all_key(), cid)
        pool._redis.set(pool._container_name_key(cid), name)
        pool._redis.set(pool._container_device_key(cid), "0")
        pool._redis.set(pool._container_port_key(cid), "9002")
        pool._redis.set(pool._ready_flag_key(name), "1")

        recovered = pool.recover_leaked_devices()
        assert recovered == 0
        assert pool._redis.sismember(pool._all_key(), cid)

    def test_release_clears_transitioning(self, pool: RedisGpuPool) -> None:
        """The release pipe must also DEL the transitioning marker,
        otherwise a stale marker would survive container teardown."""
        cid = "container-rel"
        name = "marimo-worker-rel"
        # Simulate a held session bound to this container. Include the
        # device + port keys: ``release()`` short-circuits when they
        # are absent (host-not-owner guard), so a real acquire flow
        # would always set them.
        pool._redis.sadd(pool._all_key(), cid)
        pool._redis.set(pool._container_name_key(cid), name)
        pool._redis.set(pool._container_device_key(cid), "0")
        pool._redis.set(pool._container_port_key(cid), "9002")
        pool._redis.set(pool._session_key("s1"), cid)
        pool.set_transitioning(name, ttl=90)
        assert pool._redis.exists(pool._transitioning_key(name)) == 1

        pool.release("s1")
        # Marker cleared as part of release pipe.
        assert pool._redis.exists(pool._transitioning_key(name)) == 0


class TestTransitioningModuleHelpers:
    """The module-level set_/clear_ helpers are exposed for worker
    processes (gpu_worker.py) to wrap long saves without constructing a
    pool object."""

    def test_module_set_and_clear(self) -> None:
        """``set_container_busy`` / ``clear_container_busy`` — the only
        module-level marker API (the deprecated *_transitioning aliases
        are gone, Batch 2 Phase G)."""
        from looseleaf_backend.gpu_pool import (
            clear_container_busy,
            set_container_busy,
            _transitioning_key,
        )
        client = fakeredis.FakeRedis()
        set_container_busy(
            client, prefix="test:gpu", host_id="hX",
            container_name="cZ", ttl=90,
        )
        key = _transitioning_key("test:gpu", "hX", "cZ")
        assert client.exists(key) == 1
        assert client.get(key) == b"1"
        clear_container_busy(
            client, prefix="test:gpu", host_id="hX", container_name="cZ",
        )
        assert client.exists(key) == 0

    def test_module_helpers_dont_raise_on_redis_failure(self) -> None:
        from looseleaf_backend.gpu_pool import (
            clear_container_busy,
            set_container_busy,
        )

        class _BadRedis:
            def set(self, *_a, **_k) -> None:
                raise RuntimeError("redis down")

            def delete(self, *_a, **_k) -> None:
                raise RuntimeError("redis down")

        # Best-effort: never raise into the caller (watchdog skip is the
        # safe fallback for spawn; legitimate races are rare).
        set_container_busy(
            _BadRedis(), prefix="x", host_id="y", container_name="z",
            ttl=90,
        )
        clear_container_busy(
            _BadRedis(), prefix="x", host_id="y", container_name="z",
        )
