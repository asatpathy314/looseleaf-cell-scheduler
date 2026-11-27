"""Per-state residency and GPU sharing (processor sharing) in the engine."""
from __future__ import annotations

from conftest import RUN, ScriptedWorkload, cost_fast, runs

from looseleaf_sim.engine import SimConfig, Simulator
from looseleaf_sim.metrics import summarize
from looseleaf_sim.model import Cell
from looseleaf_sim.policies import make_policy
from looseleaf_sim.predictor import OraclePredictor


def kcell(cid, key, exec_s=1.0, restore_bytes=10**8):
    return Cell(cell_id=cid, code_hash=cid, cls="inference", exec_s=exec_s,
                restore_bytes=restore_bytes, state_key=key)


def _sim(items, slots=2, **kw):
    cfg = SimConfig(hosts=(("h0", slots),), cost=cost_fast(), duration_s=1000.0, warmup_s=0.0,
                    check_invariants=True, **kw)
    return Simulator(cfg, make_policy("fifo"), ScriptedWorkload(items), predictor=OraclePredictor())


def test_warm_worker_with_resident_state_restores_nothing():
    items = [(0.0, RUN, kcell("a", "k1"), "s1", "u1"),        # cold: 0.4 spawn + 0.1 restore
             (10.0, RUN, kcell("b", "k1"), "s1", "u1"),       # same state, warm → starts at once
             (20.0, RUN, kcell("c", "k2"), "s1", "u1")]       # new state → full restore (0.1 s)
    res = _sim(items).run()
    r1, r2, r3 = runs(res)
    assert abs(r1.start_latency - 0.5) < 1e-9
    assert r2.warm_hit and r2.start_latency == 0.0 and r2.restore_bytes == 0
    assert r3.warm_hit and abs(r3.start_latency - 0.1) < 1e-9 and r3.restore_bytes == 10**8
    assert res.sessions["s1"].resident == {"k1", "k2"}


def test_eviction_clears_residency():
    items = [(0.0, RUN, kcell("a", "k1"), "s1", "u1"),
             (5.0, RUN, kcell("x", "kx", exec_s=50.0), "s2", "u2"),   # 1 slot: evicts idle s1
             (6.0, RUN, kcell("b", "k1"), "s1", "u1")]               # waits, then cold again
    res = _sim(items, slots=1).run()
    rb = [r for r in runs(res) if r.cell.cell_id == "b"][0]
    assert not rb.warm_hit and rb.restore_bytes == 10**8


def test_processor_sharing_stretches_concurrent_cells():
    items = [(0.0, RUN, kcell("a", "", exec_s=10.0, restore_bytes=0), "s1", "u1"),
             (0.0, RUN, kcell("b", "", exec_s=10.0, restore_bytes=0), "s2", "u2")]
    # pure time slicing: two cells each at half speed
    res = _sim(items, slots_per_gpu=2, gpu_share_speedup=(1.0, 1.0)).run()
    for r in runs(res):
        assert abs(r.finished - (0.4 + 20.0)) < 1e-6
    # overlap gains 50% aggregate throughput: each at 0.75
    res = _sim(items, slots_per_gpu=2, gpu_share_speedup=(1.0, 1.5)).run()
    for r in runs(res):
        assert abs(r.finished - (0.4 + 10.0 / 0.75)) < 1e-6
    # one slot per GPU: the original model
    res = _sim(items).run()
    for r in runs(res):
        assert abs(r.finished - 10.4) < 1e-9


def test_processor_sharing_rescales_when_concurrency_changes():
    items = [(0.0, RUN, kcell("a", "", exec_s=10.0, restore_bytes=0), "s1", "u1"),
             (5.4, RUN, kcell("b", "", exec_s=10.0, restore_bytes=0), "s2", "u2")]
    res = _sim(items, slots_per_gpu=2, gpu_share_speedup=(1.0, 1.0)).run()
    ra, rb = runs(res)
    # a: 5 s alone (t 0.4–5.4... b starts at 5.8), then shares
    assert abs(rb.started - 5.8) < 1e-9
    # a has 10 - 5.4 = 4.6 s left at t=5.8, at half speed → done at 5.8 + 9.2 = 15.0
    assert abs(ra.finished - 15.0) < 1e-6
    # b ran 9.2 s at half speed (4.6 s of work), then alone for the remaining 5.4
    assert abs(rb.finished - (15.0 + 5.4)) < 1e-6
    s = summarize(res)
    assert 0.0 < s["gpu_util"] <= 1.0 and s["gpu_util"] < s["exec_util"] * 2


def test_gpu_count_and_util_metric():
    cfg = SimConfig(hosts=(("h0", 4), ("h1", 3)), slots_per_gpu=2)
    assert cfg.gpus == 2 + 2
    assert SimConfig(hosts=(("h0", 4),)).gpus == 4
