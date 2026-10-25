from __future__ import annotations

import json

from looseleaf_sim.engine import SimConfig, Simulator
from looseleaf_sim.metrics import jain, percentile, summarize, table
from looseleaf_sim.model import RUN
from looseleaf_sim.policies import make_policy
from looseleaf_sim.predictor import ClassPriorPredictor, EwmaCellPredictor, make_predictor
from looseleaf_sim.workload import SyntheticWorkload, TraceWorkload, make_profiles
from conftest import cell


def test_percentile_and_jain():
    assert percentile([], 50) is None
    assert percentile([1, 2, 3, 4, 5], 50) == 3
    assert percentile([1, 2, 3, 4, 5], 99) == 5
    assert jain([1, 1, 1]) == 1.0
    assert abs(jain([1, 0, 0]) - 1 / 3) < 1e-12
    assert jain([]) is None


def test_ewma_predictor_falls_back_then_learns():
    p = EwmaCellPredictor(alpha=0.5, prior_s=5.0)
    c = cell("c", exec_s=10.0)
    assert p.predict(c, "u", "s") == 5.0
    p.observe(c, "u", "s", 10.0)
    assert p.predict(c, "u", "s") == 10.0
    p.observe(c, "u", "s", 20.0)
    assert p.predict(c, "u", "s") == 15.0
    assert p.predict(cell("other"), "u", "s") == 15.0        # session mean fallback
    assert p.predict(cell("other"), "x", "y") == 15.0        # global mean fallback
    cp = ClassPriorPredictor()
    cp.observe(cell("t", cls="training"), "u", "s", 60.0)
    assert cp.predict(cell("t2", cls="training"), "v", "w") == 60.0
    assert make_predictor("oracle").predict(c, "u", "s") == 10.0


def test_trace_workload_replays_jsonl(tmp_path):
    recs = [
        {"t": 0.0, "user": "a", "kind": "prefetch", "cell_id": "c1", "exec_s": 1.0, "restore_bytes": 1e8},
        {"t": 3.0, "user": "a", "kind": "run", "cell_id": "c1", "exec_s": 1.0, "restore_bytes": 1e8},
        {"t": 4.0, "user": "b", "kind": "run", "cell_id": "c9", "exec_s": 2.0},
    ]
    path = tmp_path / "trace.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    wl = TraceWorkload.load(str(path))
    cfg = SimConfig(hosts=(("h0", 2),), duration_s=100.0, warmup_s=0.0, check_invariants=True)
    res = Simulator(cfg, make_policy("fifo"), wl).run()
    runs = [r for r in res.requests if r.kind == RUN]
    assert len(runs) == 2 and all(r.finished is not None for r in runs)
    assert runs[0].prefetch_hit and runs[0].started == 3.0
    s = summarize(res)
    assert s["runs_done"] == 2 and s["prefetch_hit_rate"] == 0.5


def test_synthetic_workload_closed_loop_and_speculation():
    profiles = make_profiles(3, think_mean_s=5.0, spec_users=1, spec_per_min=30.0)
    assert [p.priority for p in profiles[:3]] == [0, 1, 0]
    cfg = SimConfig(hosts=(("h0", 4),), duration_s=600.0, warmup_s=0.0, check_invariants=True)
    res = Simulator(cfg, make_policy("fifo"), SyntheticWorkload(profiles, seed=1)).run()
    s = summarize(res)
    assert s["runs_done"] > 50
    assert s["prefetch_speculative"] > 10
    assert set(s["per_user"]) == {"u0", "u1", "u2", "spec0"}
    assert "policy" in table([s]).splitlines()[0]


def test_prefetch_lowers_start_latency_at_low_load():
    def go(prefetch):
        cfg = SimConfig(hosts=(("h0", 8),), duration_s=1200.0, warmup_s=100.0, prefetch=prefetch, seed=2)
        wl = SyntheticWorkload(make_profiles(4, think_mean_s=30.0), seed=2, prefetch=prefetch)
        return summarize(Simulator(cfg, make_policy("fifo"), wl).run())
    on, off = go(True), go(False)
    assert on["start_p50"] < off["start_p50"]
    assert on["prefetch_hit_rate"] > 0.8


def test_queue_policies_do_not_fail_and_default_does():
    cfg = SimConfig(hosts=(("h0", 2),), duration_s=1200.0, warmup_s=100.0, seed=5)
    heavy = make_profiles(8, think_mean_s=5.0)
    d = summarize(Simulator(cfg, make_policy("default"), SyntheticWorkload(heavy, seed=5)).run())
    f = summarize(Simulator(cfg, make_policy("fifo"), SyntheticWorkload(heavy, seed=5)).run())
    assert d["retries"] > 0
    assert f["retries"] == 0 and f["runs_failed"] == 0


def test_fair_share_half_life_decays_usage():
    cfg = SimConfig(hosts=(("h0", 1),), duration_s=10.0, usage_half_life_s=10.0)
    sim = Simulator(cfg, make_policy("fair"), SyntheticWorkload([], seed=0))
    sim._usage_add("u", 8.0)
    sim.now = 10.0
    assert abs(sim._usage_get("u") - 4.0) < 1e-9
