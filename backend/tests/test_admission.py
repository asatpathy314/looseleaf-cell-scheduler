# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""Policy-driven GPU admission queue (admission.py).

Most tests drive ``AdmissionQueue`` against an in-memory pool view and a
fake ``acquire_fn`` that hands out devices or raises the dispatcher's
exhaustion error; one test builds the scheduler state from a real
``RedisGpuPool`` on fakeredis. Runs without a cluster:

    LOOSELEAF_HOST_ID=local pytest --noconftest tests/test_admission.py
"""
from __future__ import annotations

import asyncio
import os

import pytest

os.environ.setdefault("LOOSELEAF_HOST_ID", "local")

pytest.importorskip("looseleaf_sim")

from looseleaf_backend import admission                                        # noqa: E402
from looseleaf_backend.admission import AdmissionQueue, RedisPoolView           # noqa: E402
from looseleaf_backend.dispatcher import DispatchError, RunRequest              # noqa: E402
from looseleaf_sim.model import BUSY, IDLE, RESERVED                            # noqa: E402
from looseleaf_sim.policies import make_policy                                  # noqa: E402
from looseleaf_sim.predictor import EwmaCellPredictor                           # noqa: E402
from looseleaf_sim.prefetch_gate import make_gate                               # noqa: E402


class FakeCluster:
    """One host with ``slots`` devices; sessions hold a device while listed."""

    def __init__(self, slots: int = 1) -> None:
        self.slots = slots
        self.held: dict = {}            # sid -> status
        self.warm: set = set()
        self.fail_next = 0
        self.order: list = []           # sids in acquisition order

    # PoolView
    def hosts(self):
        return ["h0"]

    def free(self, host):
        return self.slots - len(self.held)

    def sessions(self, host):
        return list(self.held)

    def status(self, host, sid):
        return self.held.get(sid, "none")

    def L(self, host, sid):
        return 1.0

    def last_access(self, host, sid):
        return 0.0

    def has_warm_worker(self, sid):
        return sid in self.warm

    # acquire_fn factory
    def acquirer(self, sid):
        async def go():
            if self.fail_next:
                self.fail_next -= 1
                raise DispatchError("No GPU containers available")
            if sid in self.warm or self.free("h0") > 0:
                self.held[sid] = BUSY
                self.order.append(sid)
                return f"worker-{sid}"
            raise DispatchError("No GPU containers available")
        return go

    def finish(self, sid):
        self.held.pop(sid, None)


def run_req(sid, code="x = 1", user=None, cell_id=None):
    return RunRequest(session_id=sid, code=code, cell_id=cell_id, target="gpu", user=user)


def queue_for(cluster, policy="fifo", **kw):
    kw.setdefault("poll_s", 0.01)
    return AdmissionQueue(make_policy(policy, **({} if "gate" not in kw else {"gate": kw.pop("gate")})),
                          kw.pop("predictor", None), cluster, **kw)


def test_disabled_by_default(monkeypatch):
    monkeypatch.delenv("LOOSELEAF_SCHED_POLICY", raising=False)
    admission.reset_admission()
    assert admission.get_admission() is None
    monkeypatch.setenv("LOOSELEAF_SCHED_POLICY", "default")
    admission.reset_admission()
    assert admission.get_admission() is None
    admission.reset_admission()


def test_env_configures_policy(monkeypatch):
    monkeypatch.setenv("LOOSELEAF_SCHED_POLICY", "sjf")
    monkeypatch.setenv("LOOSELEAF_SCHED_PREFETCH_GATE", "selective")
    monkeypatch.setattr(admission, "RedisPoolView", lambda: None)
    admission.reset_admission()
    adm = admission.get_admission()
    assert adm is not None and adm.policy.name == "sjf" and adm.policy.gate.name == "selective"
    admission.reset_admission()


def test_default_policy_object_does_not_queue():
    c = FakeCluster(1)
    c.held["busy"] = BUSY
    q = AdmissionQueue(make_policy("default"), None, c)

    async def go():
        with pytest.raises(DispatchError):
            await q.acquire(run_req("a"), c.acquirer("a"))
    asyncio.run(go())


def test_exhaustion_queues_instead_of_failing():
    c = FakeCluster(1)
    c.held["busy"] = BUSY
    q = queue_for(c)

    async def go():
        task = asyncio.create_task(q.acquire(run_req("a"), c.acquirer("a")))
        await asyncio.sleep(0.05)
        assert not task.done() and len(q.pending) == 1          # waiting, not failed
        c.finish("busy")
        q.notify()
        assert await asyncio.wait_for(task, 2) == "worker-a"
    asyncio.run(go())
    assert q.granted == 1


def test_sjf_orders_waiters_by_predicted_runtime():
    c = FakeCluster(1)
    c.held["busy"] = BUSY
    pred = EwmaCellPredictor()
    q = queue_for(c, "sjf", predictor=pred)
    long_code, short_code = "for i in range(10000):\n    step()\n", "y = model(x)\n"
    long_run, short_run = run_req("L", long_code, user="ul"), run_req("S", short_code, user="us")
    # teach the predictor what these cells cost
    q.record_completion(long_run, admission.cell_from_run(long_run), True, 60.0)
    q.record_completion(short_run, admission.cell_from_run(short_run), True, 0.5)

    async def go():
        t_long = asyncio.create_task(q.acquire(long_run, c.acquirer("L")))
        await asyncio.sleep(0.03)
        t_short = asyncio.create_task(q.acquire(short_run, c.acquirer("S")))
        await asyncio.sleep(0.03)
        assert len(q.pending) == 2
        c.finish("busy")
        q.notify()
        await asyncio.wait_for(t_short, 2)
        assert not t_long.done()
        c.finish("S")
        q.notify()
        await asyncio.wait_for(t_long, 2)
    asyncio.run(go())
    assert c.order == ["S", "L"]                                  # FIFO would give L, S


def test_fifo_keeps_arrival_order():
    c = FakeCluster(1)
    c.held["busy"] = BUSY
    q = queue_for(c, "fifo")

    async def go():
        ta = asyncio.create_task(q.acquire(run_req("A", "for i in range(9999): f()"), c.acquirer("A")))
        await asyncio.sleep(0.02)
        tb = asyncio.create_task(q.acquire(run_req("B"), c.acquirer("B")))
        await asyncio.sleep(0.02)
        c.finish("busy")
        q.notify()
        await asyncio.wait_for(ta, 2)
        c.finish("A")
        q.notify()
        await asyncio.wait_for(tb, 2)
    asyncio.run(go())
    assert c.order == ["A", "B"]


def test_timeout_raises_dispatch_error():
    c = FakeCluster(1)
    c.held["busy"] = BUSY
    q = queue_for(c, timeout_s=0.15)

    async def go():
        with pytest.raises(DispatchError, match="no GPU within"):
            await q.acquire(run_req("a"), c.acquirer("a"))
    asyncio.run(go())
    assert q.timeouts == 1 and not q.pending


def test_warm_hit_bypasses_the_queue():
    c = FakeCluster(1)
    c.held["busy"] = BUSY
    c.warm.add("w")
    q = queue_for(c)

    async def go():
        waiting = asyncio.create_task(q.acquire(run_req("a"), c.acquirer("a")))
        await asyncio.sleep(0.03)
        assert await asyncio.wait_for(q.acquire(run_req("w"), c.acquirer("w")), 1) == "worker-w"
        waiting.cancel()
    asyncio.run(go())


def test_lost_race_requeues_with_original_arrival():
    c = FakeCluster(1)
    c.held["busy"] = BUSY
    q = queue_for(c)

    async def go():
        task = asyncio.create_task(q.acquire(run_req("a"), c.acquirer("a")))
        await asyncio.sleep(0.03)
        arrival = q.pending[0].req.first_arrival
        c.fail_next = 1                                          # another server grabs the device first
        c.finish("busy")
        q.notify()
        await asyncio.sleep(0.05)
        assert q.requeued >= 1
        assert q.pending == [] or q.pending[0].req.first_arrival == arrival
        assert await asyncio.wait_for(task, 2) == "worker-a"
    asyncio.run(go())


def test_selective_gate_declines_prefetch_while_runs_wait():
    c = FakeCluster(2)
    q = queue_for(c, "sjf", gate=make_gate("selective"))
    assert q.admit_prefetch("p", "up", "cell-1") is True         # free slots, no queue
    c.held["busy1"] = BUSY

    async def go():
        c.held["busy2"] = BUSY
        task = asyncio.create_task(q.acquire(run_req("r"), c.acquirer("r")))
        await asyncio.sleep(0.03)
        c.finish("busy2")
        c.held["idle"] = IDLE                                   # a slot reclaimable by eviction
        assert q.admit_prefetch("p", "up", "cell-1") is False    # a run is waiting
        task.cancel()
    asyncio.run(go())


def test_selective_gate_uses_prefetch_usefulness():
    c = FakeCluster(2)
    q = queue_for(c, "sjf", gate=make_gate("selective"))
    for _ in range(10):
        q.record_prefetch("spammer", "never-run")
    assert q.admit_prefetch("p", "spammer", "never-run") is False
    q.prefetch_stats["spammer"] = [9, 10]
    assert q.admit_prefetch("p", "spammer", "c") is True


def test_runs_count_toward_prefetch_usefulness():
    c = FakeCluster(2)
    q = queue_for(c)
    q.record_prefetch("u", "cell-7")

    async def go():
        await q.acquire(run_req("s", user="u", cell_id="cell-7"), c.acquirer("s"))
    asyncio.run(go())
    assert q.prefetch_stats["u"] == [1, 1]


def test_fair_share_charges_completed_gpu_time():
    c = FakeCluster(1)
    q = queue_for(c, "fair")
    r = run_req("s", user="alice")
    q.record_completion(r, admission.cell_from_run(r), True, 12.5)
    q.record_completion(r, admission.cell_from_run(r), False, 99.0)   # failed runs are not charged
    assert q.usage("alice") == 12.5


def test_state_from_real_pool_on_fakeredis():
    fakeredis = pytest.importorskip("fakeredis")
    from looseleaf_backend.gpu_pool import GpuPoolConfig, RedisGpuPool

    client = fakeredis.FakeRedis()
    pool = RedisGpuPool(redis_client=client, config=GpuPoolConfig(prefix="test:gpu", host_id="h0"))
    prefix, host = "test:gpu", "h0"
    client.rpush(pool._available_device_key(), "2", "3")        # two free devices
    for sid, cid, name, reserved in (("s-idle", "c1", "w1", False), ("s-res", "c2", "w2", True)):
        client.set(f"{prefix}:session:{sid}:gpu", cid)
        client.set(f"{prefix}:host:{host}:container:{cid}:name", name)
        pool.add_session_to_host(host, sid)
        pool.set_anchor(host, sid, 10)
        pool.set_loaded_sids(sid, [(1, 100)])
        pool.set_last_access(sid, ts=1.0)
        if reserved:
            pool.set_reserved(sid, "cell")

    class Registry:
        def all_hosts(self):
            return ["h0"]

        def for_host(self, h):
            return pool

        def all_pools(self):
            return [pool]

    view = RedisPoolView(Registry())
    q = AdmissionQueue(make_policy("fifo"), None, view)
    st = q.state()
    h = st.hosts["h0"]
    assert h.slots == 4 and h.free == 2
    assert st.sessions["s-idle"].status == IDLE and st.sessions["s-res"].status == RESERVED
    assert [s.sid for s in st.victims("h0")] == ["s-idle", "s-res"]   # keep-warm before reserved
    assert view.free("h0") == 2
