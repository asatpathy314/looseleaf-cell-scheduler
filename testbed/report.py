"""Dashboards for testbed runs, and a table across runs.

  python -m testbed.report results/raw/testbed/<run>   # one dashboard PNG
  python -m testbed.report --all                      # every run + results/testbed_runs.csv

A dashboard is four small multiples over wall-clock time: slot states
(busy / warming / idle / reserved / free, stacked), queued runs and
prefetches, NVML GPU utilization, and the start-latency CDF per static
cell class.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "eval"))

import plotstyle as ps  # noqa: E402


def _rows(path: str) -> list:
    with open(path) as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def dashboard(run_dir: str) -> str:
    import matplotlib.pyplot as plt
    ps.setup()
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    summ = json.load(open(os.path.join(run_dir, "summary.json")))
    ts = _rows(os.path.join(run_dir, "timeseries.jsonl"))
    ev = _rows(os.path.join(run_dir, "events.jsonl"))
    t = [r["t"] / 60 for r in ts]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    (a1, a2), (a3, a4) = axes

    states = [("busy", "executing"), ("warming", "starting / restoring"), ("idle", "idle (keep-warm)"),
              ("reserved", "reserved (prefetched)"), ("free", "free")]
    ys = [[r.get(k, 0) for r in ts] for k, _ in states]
    a1.stackplot(t, *ys, labels=[lab for _, lab in states], colors=ps.SLOTS[:5], linewidth=0.5,
                 edgecolor=ps.SURFACE)
    a1.set_ylim(0, cfg["slots"])
    a1.set_ylabel("slots")
    ps.title(a1, "Slot states")
    a1.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))

    ps.line(a2, t, [r["q_runs"] for r in ts], ps.SLOTS[0], label="queued runs", marker=None)
    ps.line(a2, t, [r.get("q_prefetch", 0) for r in ts], ps.SLOTS[1], label="queued prefetches", marker=None)
    a2.set_ylabel("requests")
    a2.set_ylim(0, max(1, max((r["q_runs"] for r in ts), default=0), max((r.get("q_prefetch", 0) for r in ts), default=0)) * 1.1)
    ps.title(a2, "Admission queue")
    a2.legend(loc="upper left")

    tu = [(r["t"] / 60, r["gpu_util"]) for r in ts if "gpu_util" in r]
    if tu:
        ps.line(a3, [x for x, _ in tu], [y for _, y in tu], ps.SLOTS[0], marker=None)
    a3.set_ylim(0, 100)
    a3.set_ylabel("GPU utilization (%)")
    a3.set_xlabel("minutes")
    ps.title(a3, "GPU utilization (NVML)")

    warm = cfg.get("warmup", 0)
    for i, cls in enumerate(("inference", "training", "other")):
        xs = sorted(r["started"] - r["arrival"] for r in ev if r["kind"] == "run" and r.get("started") is not None
                    and r["arrival"] >= warm and r["cls"] == cls)
        if xs:
            a4.plot(xs, [(k + 1) / len(xs) for k in range(len(xs))], color=ps.SLOTS[i], label=f"{cls} (n={len(xs)})",
                    drawstyle="steps-post")
    a4.set_xscale("symlog", linthresh=0.1)
    a4.set_xlabel("cell-start latency (s)")
    a4.set_ylabel("share of runs")
    ps.title(a4, "Start latency by cell class")
    a4.legend(loc="lower right")
    for a in (a1, a2):
        a.set_xlabel("minutes")
    fig.suptitle(f"Testbed {cfg['name']}: {cfg['policy']} / gate {cfg['gate']} / {cfg['users']} users / "
                 f"{cfg['slots']} slots on one GPU   —   p50 {summ['start_p50']:.2f}s  p95 {summ['start_p95']:.2f}s  "
                 f"GPU util {100 * (summ.get('nvml_gpu_util_mean') or 0):.0f}%",
                 x=0.01, ha="left", fontsize=11, color=ps.INK)
    fig.tight_layout()
    out = os.path.join(run_dir, "dashboard.png")
    ps.save(fig, out)
    return out


FIELDS = ("name", "policy", "gate", "users", "slots", "seed", "duration", "runs_done", "runs_failed", "errors",
          "start_p50", "start_p95", "start_p99", "queue_delay_mean", "completion_p95", "slot_busy_util", "gpu_util",
          "nvml_gpu_util_mean", "nvml_mem_peak_mb", "throughput_per_min", "warm_hit_rate", "prefetch_hit_rate",
          "evictions", "fairness_jain_share", "exec_stretch_median", "exec_stretch_total", "pred_log_mae")


def collect() -> str:
    rows = []
    for d in sorted(glob.glob(os.path.join(ROOT, "results", "raw", "testbed", "*"))):
        if not os.path.exists(os.path.join(d, "summary.json")):
            continue
        cfg = json.load(open(os.path.join(d, "config.json")))
        s = json.load(open(os.path.join(d, "summary.json")))
        rows.append({k: (cfg.get(k) if k in ("name", "policy", "gate", "users", "slots", "seed", "duration")
                         else s.get(k)) for k in FIELDS})
        dashboard(d)
    out = os.path.join(ROOT, "results", "testbed_runs.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(FIELDS))
        w.writeheader()
        w.writerows(rows)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", nargs="?")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args(argv)
    if args.all:
        print("wrote", collect())
    elif args.run_dir:
        print("wrote", dashboard(args.run_dir))
    else:
        ap.error("give a run directory or --all")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
