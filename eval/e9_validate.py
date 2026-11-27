"""E9: does the simulator predict the testbed?

For every testbed run under results/raw/testbed/, simulate the same
configuration: the same testbed-filtered corpus and user profiles, the same
seed (so every user thinks, edits and picks cells identically), the
calibrated cost model, and K slots on one GPU modelled by processor sharing
with the measured throughput curve s(n). The comparison is closed loop with
identical user behaviour, not a replay of one trace: in a closed loop the
next arrival depends on when the previous cell finished, so a fixed trace
would break the feedback that defines the workload.

Compared: start p50 / p95, mean queueing delay, throughput, useful GPU work
utilization (sum of isolated cell runtimes / time, the same definition in
both), warm-hit and prefetch-hit rates, evictions per hour. The simulator
is run on the testbed's seed and on 5 seeds (mean, 95% CI).

    python eval/e9_validate.py  -> results/e9_validation.csv
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import sys
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "sim", "src"))
sys.path.insert(0, ROOT)

from looseleaf_sim.engine import SimConfig, Simulator          # noqa: E402
from looseleaf_sim.metrics import summarize                    # noqa: E402
from looseleaf_sim.model import RUN, CostModel                 # noqa: E402
from looseleaf_sim.policies import make_policy                 # noqa: E402
from looseleaf_sim.predictor import make_predictor             # noqa: E402
from looseleaf_sim.prefetch_gate import make_gate              # noqa: E402
from looseleaf_sim.workload import CorpusWorkload              # noqa: E402
from testbed.run import testbed_cells, testbed_profiles        # noqa: E402

METRICS = ("start_p50", "start_p95", "queue_delay_mean", "throughput_per_min", "work_util",
           "warm_hit_rate", "prefetch_hit_rate", "evictions_per_h")
T95 = {2: 4.303, 3: 3.182, 4: 2.776}


def work_util(requests, w0: float, w1: float, gpus: int, iso) -> float:
    w = 0.0
    for r in requests:
        if r.kind == RUN and r.started is not None and w0 <= r.started <= w1:
            w += iso(r)
    return w / (gpus * (w1 - w0))


def sim_run(cfg: dict, cal: dict, seed: int) -> dict:
    a = SimpleNamespace(**cfg)
    cells = testbed_cells(cfg["cells"])
    profiles = testbed_profiles(cfg["users"], a)
    wl = CorpusWorkload(cells, profiles, seed=seed, prefetch=cfg["gate"] != "off")
    sc = SimConfig(hosts=(("h0", cfg["slots"]),), cost=CostModel.from_dict(cal), duration_s=cfg["duration"],
                   warmup_s=cfg["warmup"], prefetch=cfg["gate"] != "off", seed=seed, monitor_interval_s=1.0,
                   slots_per_gpu=cfg["slots"], gpu_share_speedup=tuple(cal["gpu_share_speedup"]))
    sc.priorities = {u.name: u.priority for u in profiles}
    gate = None if cfg["gate"] in ("native", "off") else make_gate(cfg["gate"])
    res = Simulator(sc, make_policy(cfg["policy"], gate=gate), wl, predictor=make_predictor(cfg["predictor"])).run()
    s = summarize(res)
    s["work_util"] = work_util(res.requests, sc.warmup_s, sc.duration_s, 1, lambda r: r.cell.exec_s)
    s["evictions_per_h"] = res.evictions * 3600.0 / sc.duration_s
    return s


def testbed_metrics(run_dir: str, cfg: dict) -> dict:
    s = json.load(open(os.path.join(run_dir, "summary.json")))
    ev = [json.loads(ln) for ln in open(os.path.join(run_dir, "events.jsonl")) if ln.strip()]
    w = 0.0
    for r in ev:
        if r["kind"] == "run" and r.get("started") is not None and cfg["warmup"] <= r["started"] <= cfg["duration"]:
            w += r.get("exec_isolated_s") or 0.0
    s["work_util"] = w / (cfg["duration"] - cfg["warmup"])
    s["evictions_per_h"] = s["evictions"] * 3600.0 / cfg["duration"]
    return s


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--include-quick", action="store_true", help="also validate quick_* smoke runs")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "e9_validation.csv"))
    args = ap.parse_args(argv)
    rows = []
    for d in sorted(glob.glob(os.path.join(ROOT, "results", "raw", "testbed", "*"))):
        if not os.path.exists(os.path.join(d, "summary.json")):
            continue
        if os.path.basename(d).startswith("quick_") and not args.include_quick:
            continue
        cfg = json.load(open(os.path.join(d, "config.json")))
        cal = json.load(open(cfg["calibration"]))
        tb = testbed_metrics(d, cfg)
        same = sim_run(cfg, cal, cfg["seed"])
        many = [sim_run(cfg, cal, 1000 + i) for i in range(args.seeds)]
        for m in METRICS:
            vals = [x[m] for x in many if x.get(m) is not None]
            mean = sum(vals) / len(vals) if vals else None
            ci = None
            if len(vals) > 1:
                sd = math.sqrt(sum((v - mean) ** 2 for v in vals) / (len(vals) - 1))
                ci = T95.get(len(vals) - 1, 2.0) * sd / math.sqrt(len(vals))
            t = tb.get(m)
            rel = (same[m] - t) / t if (t not in (None, 0) and same.get(m) is not None) else None
            rows.append({"run": cfg["name"], "policy": cfg["policy"], "gate": cfg["gate"], "users": cfg["users"],
                         "slots": cfg["slots"], "metric": m, "testbed": t, "sim_same_seed": same.get(m),
                         "sim_mean": mean, "sim_ci": ci, "rel_err_same_seed": rel})
        print(f"{cfg['name']}: " + "  ".join(
            f"{m} tb={tb.get(m) if tb.get(m) is None else round(tb[m], 2)} sim={same.get(m) if same.get(m) is None else round(same[m], 2)}"
            for m in ("start_p50", "start_p95", "throughput_per_min", "work_util")), flush=True)
    out = args.out
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["run"])
        w.writeheader()
        w.writerows(rows)
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
