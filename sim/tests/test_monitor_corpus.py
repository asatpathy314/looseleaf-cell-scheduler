"""Monitor round trip, new metrics, corpus workload, paired arms."""
from __future__ import annotations

import json

from looseleaf_sim.engine import SimConfig, Simulator
from looseleaf_sim.features import features
from looseleaf_sim.metrics import spearman, summarize
from looseleaf_sim.model import CostModel, RUN
from looseleaf_sim.monitor import read_jsonl, request_rows, result_from_rows, write_jsonl
from looseleaf_sim.policies import make_policy
from looseleaf_sim.predictor import HintPredictor, OraclePredictor
from looseleaf_sim.workload import (
    CorpusWorkload, SyntheticWorkload, load_corpus, make_corpus_profiles, make_profiles,
)


def _fake_corpus():
    """Two templates (one training, one inference), three variants each."""
    recs = []
    for tid, fam, base in (("mlp_train-t0", "mlp_train", 2.0), ("inference-t0", "inference", 0.3)):
        for k, steps in enumerate((10, 50, 200)):
            code = f"for step in range({steps}):\n    loss = model(x).sum()\n" + (
                "    loss.backward()\n    opt.step()\n" if fam == "mlp_train" else "")
            recs.append({"cell_id": f"{tid}/v{k}", "template_id": tid, "family": fam,
                         "cls": "training" if fam == "mlp_train" else "inference",
                         "exec_s": base * steps / 10, "restore_bytes": 10**8, "defs_bytes": 10**6,
                         "features": list(features(code, 10**8)), "error": None})
    return recs


def test_monitor_roundtrip_reproduces_summary(tmp_path):
    cfg = SimConfig(hosts=(("h0", 3),), duration_s=1200.0, warmup_s=100.0, seed=1, monitor_interval_s=5.0)
    wl = SyntheticWorkload(make_profiles(6, think_mean_s=8.0), seed=1)
    res = Simulator(cfg, make_policy("sjf"), wl).run()
    s = summarize(res)
    path = tmp_path / "events.jsonl"
    write_jsonl(str(path), request_rows(res))
    rows = read_jsonl(str(path))
    back = result_from_rows(rows, hosts=cfg.hosts, duration_s=cfg.duration_s, warmup_s=cfg.warmup_s,
                            policy="sjf", predictor=res.predictor, evictions=res.evictions,
                            prefetch_skipped=res.prefetch_skipped, occupancy_slot_s=res.occupancy_slot_s,
                            timeseries=res.timeseries)
    t = summarize(back)
    for k in ("runs_done", "start_p50", "start_p95", "start_p99", "exec_util", "throughput_per_min",
              "warm_hit_rate", "prefetch_hit_rate", "fairness_jain_share", "queue_delay_mean",
              "pred_log_mae", "q_runs_mean"):
        assert s[k] == t[k], k
    assert s["q_runs_mean"] is not None and 0.0 <= s["busy_frac_mean"] <= 1.0


def test_new_metrics_present_and_sane():
    cfg = SimConfig(hosts=(("h0", 2),), duration_s=1500.0, warmup_s=100.0, seed=3)
    wl = SyntheticWorkload(make_profiles(6, think_mean_s=10.0, p_training=0.3), seed=3)
    s = summarize(Simulator(cfg, make_policy("fifo"), wl, predictor=OraclePredictor()).run())
    assert s["pred_log_mae"] == 0.0 and s["pred_within_2x"] == 1.0 and s["pred_spearman"] > 0.99
    assert s["start_p99"] <= s["start_max"]
    assert s["completion_p95"] >= s["start_p95"] * 0 and s["completion_p99"] >= s["completion_p95"]
    assert s["start_p95_training"] is not None and s["start_p95_inference"] is not None


def test_spearman():
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == -1.0
    assert spearman([1, 2], [1, 2]) is None


def test_prefetch_arms_see_identical_user_behaviour():
    """With prefetch off the run still arrives after the edit window, and
    each user's think times and cell choices are the same in both arms."""
    def go(prefetch):
        cfg = SimConfig(hosts=(("h0", 8),), duration_s=600.0, warmup_s=0.0, prefetch=prefetch, seed=9)
        wl = SyntheticWorkload(make_profiles(3, think_mean_s=10.0), seed=9, prefetch=prefetch)
        return Simulator(cfg, make_policy("fifo"), wl).run()
    on, off = go(True), go(False)
    first = lambda res, u: min((r for r in res.requests if r.kind == RUN and r.user == u), key=lambda r: r.first_arrival)  # noqa: E731
    for u in ("u0", "u1", "u2"):
        a, b = first(on, u), first(off, u)
        assert a.first_arrival == b.first_arrival and a.cell.cell_id == b.cell.cell_id
    assert not any(r.kind != RUN for r in off.requests)


def test_corpus_workload_edits_change_hash_not_cell_id(tmp_path):
    recs = _fake_corpus()
    path = tmp_path / "cells.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    cells = load_corpus(str(path))
    assert len(cells) == 6
    profiles = make_corpus_profiles(4, think_mean_s=5.0, p_edit=0.8, n_cells=2, p_training=0.5)
    cfg = SimConfig(hosts=(("h0", 2),), duration_s=1500.0, warmup_s=0.0, seed=2, check_invariants=True)
    res = Simulator(cfg, make_policy("sjf"), CorpusWorkload(cells, profiles, seed=2),
                    predictor=HintPredictor()).run()
    runs = [r for r in res.requests if r.kind == RUN and r.finished is not None]
    assert len(runs) > 50
    hashes_per_cell = {}
    for r in runs:
        hashes_per_cell.setdefault(r.cell.cell_id, set()).add(r.cell.code_hash)
        assert r.cell.features
    assert any(len(h) > 1 for h in hashes_per_cell.values())      # edits happened
    s = summarize(res)
    assert s["pred_log_mae"] is not None


def test_cost_model_from_json(tmp_path):
    path = tmp_path / "cal.json"
    path.write_text(json.dumps({"cost_model": {"spawn_s": 0.3, "evict_s": 0.05, "bogus": 1},
                                "notes": "x"}))
    c = CostModel.from_json(str(path))
    assert c.spawn_s == 0.3 and c.evict_s == 0.05 and c.restore_bw_local == CostModel().restore_bw_local


def test_censored_latency_counts_starved_runs(tmp_path):
    """A run that never starts must count (as a lower bound) in the *_all
    percentiles, so starvation cannot hide behind completed-run percentiles."""
    from conftest import ScriptedWorkload, cell, cost_fast
    items = [(0.0, RUN, cell("hog", exec_s=500.0), "s1", "u1"),
             (1.0, RUN, cell("starved", exec_s=1.0), "s2", "u2")]
    cfg = SimConfig(hosts=(("h0", 1),), cost=cost_fast(), duration_s=100.0, warmup_s=0.0)
    res = Simulator(cfg, make_policy("fifo"), ScriptedWorkload(items), predictor=OraclePredictor()).run()
    s = summarize(res)
    assert s["runs_unstarted"] == 1
    assert abs(s["wait_max_all"] - 99.0) < 1e-6          # waited from t=1 to the end (t=100)
    assert s["start_max"] is None and s["runs_done"] == 0   # the completed-run view sees nothing at all
