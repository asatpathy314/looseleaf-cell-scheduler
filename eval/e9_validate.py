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
from looseleaf_sim.workload import CorpusWorkload, JuneWorkload, load_june_runs   # noqa: E402
from testbed.run import testbed_cells, testbed_profiles        # noqa: E402

METRICS = ("start_p50", "start_mean", "start_p95", "queue_delay_mean", "throughput_per_min", "work_util",
           "warm_hit_rate", "prefetch_hit_rate", "evictions_per_h")
T95 = {2: 4.303, 3: 3.182, 4: 2.776}


def work_util(requests, w0: float, w1: float, gpus: int, iso) -> float:
    w = 0.0
    for r in requests:
        if r.kind == RUN and r.started is not None and w0 <= r.started <= w1:
            w += iso(r)
    return w / (gpus * (w1 - w0))


_JUNE = {}


def _here(path: str) -> str:
    """A config written on the GPU box names that box's paths; the data files are the repo's."""
    return path if os.path.exists(path) else os.path.join(ROOT, "data", os.path.basename(path.replace("\\", "/")))


def sim_run(cfg: dict, cal: dict, seed: int, exec_scale: float = None) -> dict:
    """``exec_scale``: the run was on other hardware than the corpus was timed on.

    The one hardware number taken from the testbed run is then its measured
    cell time over the corpus cell time (``exec_stretch_total``, which folds
    GPU speed and time-sharing together); slots are simulated independent.
    """
    a = SimpleNamespace(**cfg)
    cells = testbed_cells(_here(cfg["cells"]), cfg.get("max_peak_mb", 350.0), cfg.get("max_restore_mb", 150.0) * 2**20,
                          cfg.get("max_exec_s", 30.0))
    if exec_scale is not None:
        cells = [dict(r, exec_s=r["exec_s"] * exec_scale) for r in cells]
    if cfg.get("workload") == "june":
        jp = _here(cfg["june"])
        if jp not in _JUNE:
            _JUNE[jp] = load_june_runs(jp)
        wl = JuneWorkload(_JUNE[jp], cells, cfg["users"], seed=seed, prefetch=cfg["gate"] != "off",
                          p_gpu=cfg["p_gpu"], edit_frac=cfg["edit_frac"], client_rtt_s=cfg["client_rtt"],
                          p_training=cfg["p_training"], p_cold_import=cfg["p_cold_import"], import_s=cfg["import_s"],
                          n_cells=cfg["n_cells"])
        profiles = wl.profiles()
    else:
        profiles = testbed_profiles(cfg["users"], a)
        wl = CorpusWorkload(cells, profiles, seed=seed, prefetch=cfg["gate"] != "off")
    shared = exec_scale is None
    sc = SimConfig(hosts=(("h0", cfg["slots"]),), cost=CostModel.from_dict(cal), duration_s=cfg["duration"],
                   warmup_s=cfg["warmup"], prefetch=cfg["gate"] != "off", seed=seed, monitor_interval_s=1.0,
                   slots_per_gpu=cfg["slots"] if shared else 1,
                   gpu_share_speedup=tuple(cal["gpu_share_speedup"]) if shared else (1.0,),
                   hold_mode=cfg.get("hold_mode", "off"), hold_s=cfg.get("hold_s", 2.0),
                   runahead_warm=cfg.get("runahead_warm", False), victim_order=cfg.get("victim_order", "class"))
    sc.priorities = {u.name: u.priority for u in profiles}
    gate = None if cfg["gate"] in ("native", "off") else (
        make_gate("paperweight", min_idle_s=cfg.get("gate_idle_s", 30.0)) if cfg["gate"] == "paperweight" else make_gate(cfg["gate"]))
    res = Simulator(sc, make_policy(cfg["policy"], gate=gate), wl, predictor=make_predictor(cfg["predictor"])).run()
    s = summarize(res)
    k = exec_scale or 1.0                      # the testbed counts work in corpus (unscaled) cell times
    s["work_util"] = work_util(res.requests, sc.warmup_s, sc.duration_s, 1, lambda r: r.cell.exec_s / k)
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
    ap.add_argument("--prefix", default="", help="only runs whose name starts with this, e.g. june_")
    ap.add_argument("--rescale", action="store_true",
                    help="the runs are on other hardware than the corpus timings: scale simulated cell times by each "
                         "run's measured exec_stretch_total and simulate independent slots")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "e9_validation.csv"))
    args = ap.parse_args(argv)
    rows = []
    for d in sorted(glob.glob(os.path.join(ROOT, "results", "raw", "testbed", "*"))):
        if not os.path.exists(os.path.join(d, "summary.json")):
            continue
        base = os.path.basename(d)
        if not base.startswith(args.prefix) or base.startswith("dry_") and not args.prefix.startswith("dry_"):
            continue
        if base.startswith("quick_") and not args.include_quick:
            continue
        cfg = json.load(open(os.path.join(d, "config.json")))
        cal = json.load(open(_here(cfg["calibration"])))
        tb = testbed_metrics(d, cfg)
        scale = tb.get("exec_stretch_total") if args.rescale else None
        same = sim_run(cfg, cal, cfg["seed"], scale)
        many = [sim_run(cfg, cal, 1000 + i, scale) for i in range(args.seeds)]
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
