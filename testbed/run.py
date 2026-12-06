"""Run one testbed experiment on the local GPU.

  python -m testbed.run --policy sjf --users 6 --slots 3 --duration 900 --name sjf_u6
  python -m testbed.run --workload june --policy aware --gate paperweight --users 12 --slots 4 --name june_paperweight
  python -m testbed.run --workload june --policy aware --users 12 --slots 4 --duration 120 --warmup 20 --dry-run

Steps:
 1. build the corpus workload (cells small enough for a shared 4 GB GPU),
    exactly as the simulator would with the same seed;
 2. prepare: run every notebook's setup cells on the slot workers and
    checkpoint each template's state to ``data/store/<run>/`` (untimed);
 3. run the real-time scheduler for ``--duration`` seconds;
 4. write ``results/raw/testbed/<name>/``: config.json, events.jsonl (the
    simulator's row format), timeseries.jsonl (engine samples merged with
    NVML), nvml.jsonl, summary.json (``metrics.summarize``).
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import shutil
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from looseleaf_sim.engine import SimConfig                                      # noqa: E402
from looseleaf_sim.metrics import summarize                                     # noqa: E402
from looseleaf_sim.model import CostModel                                       # noqa: E402
from looseleaf_sim.monitor import request_rows, write_jsonl                     # noqa: E402
from looseleaf_sim.policies import make_policy                                  # noqa: E402
from looseleaf_sim.predictor import make_predictor                              # noqa: E402
from looseleaf_sim.prefetch_gate import make_gate                               # noqa: E402
from looseleaf_sim.runahead import HOLD_MODES                                   # noqa: E402
from looseleaf_sim.workload import (                                            # noqa: E402
    CorpusWorkload, JuneWorkload, load_corpus, load_june_runs, make_corpus_profiles,
)

# what the testbed's 4 GB GPU can hold with three slots resident at once
TESTBED_MAX_PEAK_MB = 350.0
TESTBED_MAX_RESTORE = 150 * 2**20
TESTBED_MAX_EXEC_S = 30.0


def testbed_cells(path: str, max_peak_mb: float = TESTBED_MAX_PEAK_MB, max_restore: float = TESTBED_MAX_RESTORE,
                  max_exec_s: float = TESTBED_MAX_EXEC_S) -> list:
    return [r for r in load_corpus(path, max_peak_mb=max_peak_mb)
            if (r.get("restore_bytes") or 0) <= max_restore and r["exec_s"] <= max_exec_s]


def testbed_profiles(users: int, args) -> list:
    return make_corpus_profiles(users, think_mean_s=args.think, lead_mean_s=args.lead, n_cells=args.n_cells,
                                p_training=args.p_training, p_edit=args.p_edit, spec_users=args.spec_users,
                                spec_per_min=args.spec_per_min, p_cold_import=args.p_cold_import,
                                import_s=args.import_s)


def load_setups(paths: list) -> dict:
    out = {}
    for p in paths:
        if os.path.exists(p):
            for ln in open(p):
                if ln.strip():
                    t = json.loads(ln)
                    out[t["template_id"]] = t["setup"]
    return out


def add_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--policy", default="sjf")
    ap.add_argument("--gate", default="native", choices=("native", "off", "always", "selective", "paperweight"))
    ap.add_argument("--gate-idle-s", type=float, default=30.0,
                    help="Paperweight gate: a prefetch may evict only a worker idle at least this long")
    ap.add_argument("--workload", default="corpus", choices=("corpus", "june"),
                    help="june: real notebook rhythm (data/june_runs.jsonl) over the measured cells")
    ap.add_argument("--june", default=os.path.join(ROOT, "data", "june_runs.jsonl"))
    ap.add_argument("--p-gpu", type=float, default=1.0, help="june: share of notebook cells that are GPU cells")
    ap.add_argument("--edit-frac", type=float, default=0.7, help="june: edit-prefetch lead as a share of the gap")
    ap.add_argument("--client-rtt", type=float, default=0.05, help="june: minimum gap between two runs (s)")
    ap.add_argument("--hold-mode", default="off", choices=HOLD_MODES, help="run-ahead hold after a cell ends")
    ap.add_argument("--hold-s", type=float, default=0.25)
    ap.add_argument("--runahead-warm", action="store_true", help="warm the next-cell hint on the idle worker")
    ap.add_argument("--victim-order", default="class", choices=("class", "recency"))
    ap.add_argument("--max-peak-mb", type=float, default=TESTBED_MAX_PEAK_MB,
                    help="drop cells above this peak GPU memory (350: three slots on a 4 GB GPU)")
    ap.add_argument("--max-restore-mb", type=float, default=TESTBED_MAX_RESTORE / 2**20)
    ap.add_argument("--max-exec-s", type=float, default=TESTBED_MAX_EXEC_S)
    ap.add_argument("--predictor", default="hybrid")
    ap.add_argument("--users", type=int, default=6)
    ap.add_argument("--spec-users", type=int, default=0)
    ap.add_argument("--spec-per-min", type=float, default=15.0)
    ap.add_argument("--slots", type=int, default=3)
    ap.add_argument("--duration", type=float, default=900.0)
    ap.add_argument("--warmup", type=float, default=120.0)
    ap.add_argument("--think", type=float, default=8.0)
    ap.add_argument("--lead", type=float, default=2.0)
    ap.add_argument("--n-cells", type=int, default=2)
    ap.add_argument("--p-training", type=float, default=0.4)
    ap.add_argument("--p-edit", type=float, default=0.3)
    ap.add_argument("--p-cold-import", type=float, default=0.1)
    ap.add_argument("--import-s", type=float, default=None, help="default: calibration import_s")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cells", default=os.path.join(ROOT, "data", "cells.jsonl"))
    ap.add_argument("--calibration", default=os.path.join(ROOT, "data", "calibration.json"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_args(ap)
    ap.add_argument("--name", default=None)
    ap.add_argument("--keep-store", action="store_true")
    ap.add_argument("--dry-run", action="store_true",
                    help="no GPU: a fake pool sleeps for the modelled durations (testbed/fake.py)")
    args = ap.parse_args(argv)

    cal = json.load(open(args.calibration))
    if args.import_s is None:
        args.import_s = float(cal.get("import_s", 2.7))
    cuda_init = float(cal["measured"]["cuda_init"]["median_s"])
    name = args.name or (("june_" if args.workload == "june" else "")
                         + f"{args.policy}_{args.gate}_u{args.users}_k{args.slots}_s{args.seed}")
    out_dir = os.path.join(ROOT, "results", "raw", "testbed", name)
    store = os.path.join(ROOT, "data", "store", name)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(store, exist_ok=True)

    cells = testbed_cells(args.cells, args.max_peak_mb, args.max_restore_mb * 2**20, args.max_exec_s)
    code = {r["cell_id"]: r["code"] for r in cells}
    setups = load_setups([os.path.join(ROOT, "data", "corpus.jsonl"), os.path.join(ROOT, "data", "corpus_long.jsonl")])
    if args.workload == "june":
        wl = JuneWorkload(load_june_runs(args.june), cells, args.users, seed=args.seed, prefetch=args.gate != "off",
                          p_gpu=args.p_gpu, edit_frac=args.edit_frac, client_rtt_s=args.client_rtt,
                          p_training=args.p_training, p_cold_import=args.p_cold_import, import_s=args.import_s,
                          n_cells=args.n_cells)
        profiles = wl.profiles()
        keys = wl.state_templates()
    else:
        profiles = testbed_profiles(args.users, args)
        wl = CorpusWorkload(cells, profiles, seed=args.seed, prefetch=args.gate != "off")
        keys = {}
        for u in profiles:
            for i, slot in enumerate(wl._templates[u.name]):
                keys[f"{u.name}:{i}:{slot['tid']}"] = slot["tid"]

    def store_path(key: str) -> str:
        return os.path.join(store, key.replace(":", "__") + ".pt")

    cfg = SimConfig(hosts=(("h0", args.slots),), cost=CostModel.from_dict(cal), duration_s=args.duration,
                    warmup_s=args.warmup, prefetch=args.gate != "off", seed=args.seed, monitor_interval_s=1.0,
                    hold_mode=args.hold_mode, hold_s=args.hold_s, runahead_warm=args.runahead_warm,
                    victim_order=args.victim_order)
    cfg.priorities = {u.name: u.priority for u in profiles}
    gate = None if args.gate in ("native", "off") else (
        make_gate("paperweight", min_idle_s=args.gate_idle_s) if args.gate == "paperweight" else make_gate(args.gate))
    policy = make_policy(args.policy, gate=gate)

    from testbed.realtime import RealTimeSimulator
    done_q: queue.Queue = queue.Queue()
    print(f"[{name}] starting {args.slots} slot workers ...", flush=True)
    if args.dry_run:
        from testbed.fake import FakePool
        bytes_of = {}
        for r in cells:
            bytes_of.setdefault(r["template_id"], int(r.get("restore_bytes") or 0))
        pool = FakePool(args.slots, done_q, {r["code"]: float(r["exec_s"]) for r in cells}, assign_s=0.05,
                        restore_s=lambda key: cfg.cost.restore_s(bytes_of.get(keys.get(key), 0), False),
                        evict_s=cfg.cost.evict_s)
    else:
        from testbed.realtime import WorkerPool
        pool = WorkerPool(args.slots, done_q)
    try:
        t = time.time()
        pending = []
        for j, (key, tid) in enumerate(sorted(keys.items())):
            pending.append((key, pool.call(j % args.slots, ("prepare", key, setups[tid], store_path(key)))))
            if len(pending) >= args.slots:
                for k, rq in pending:
                    rep = rq.get(timeout=600)
                    if not rep.get("ok"):
                        raise RuntimeError(f"prepare {k}: {rep.get('error')}")
                pending = []
        for k, rq in pending:
            rep = rq.get(timeout=600)
            if not rep.get("ok"):
                raise RuntimeError(f"prepare {k}: {rep.get('error')}")
        print(f"[{name}] prepared {len(keys)} notebook states in {time.time() - t:.0f}s; running {args.duration:.0f}s",
              flush=True)

        sim = RealTimeSimulator(cfg, policy, wl, make_predictor(args.predictor), pool=pool, done_q=done_q,
                                store_path=store_path, code_of=lambda h: code[h], spawn_extra_s=cuda_init)
        res = sim.run()
    finally:
        pool.close()
    rows = request_rows(res)
    for row, r in zip(rows, res.requests):
        row["exec_isolated_s"] = getattr(r, "exec_isolated_s", None)
        row["exec_error"] = getattr(r, "exec_error", None)
        row["spawn_measured_s"] = getattr(r, "spawn_measured_s", None)
    write_jsonl(os.path.join(out_dir, "events.jsonl"), rows)
    nv = sim.nvml.rows if sim.nvml else []
    write_jsonl(os.path.join(out_dir, "nvml.jsonl"), nv)
    # merge NVML into the engine's 1 s samples (mean over the preceding second)
    ts = []
    j = 0
    for row in res.timeseries:
        acc = []
        while j < len(nv) and nv[j]["t"] <= row["t"]:
            acc.append(nv[j])
            j += 1
        row = dict(row)
        if acc:
            row["gpu_util"] = sum(a["gpu_util"] for a in acc) / len(acc)
            row["mem_used_mb"] = max(a["mem_used_mb"] for a in acc)
        ts.append(row)
    write_jsonl(os.path.join(out_dir, "timeseries.jsonl"), ts)
    s = summarize(res)
    w = [r for r in ts if r["t"] >= args.warmup and "gpu_util" in r]
    s["nvml_gpu_util_mean"] = sum(r["gpu_util"] for r in w) / len(w) / 100.0 if w else None
    s["nvml_mem_peak_mb"] = max((r["mem_used_mb"] for r in w), default=None)
    s["errors"] = len(sim.errors)
    s["error_samples"] = sim.errors[:5]
    ran = [r for r in rows if r.get("exec_measured_s") and r.get("exec_isolated_s") and r["arrival"] >= args.warmup]
    ratios = sorted(r["exec_measured_s"] / r["exec_isolated_s"] for r in ran)
    s["exec_stretch_mean"] = sum(ratios) / len(ratios) if ratios else None
    s["exec_stretch_median"] = ratios[len(ratios) // 2] if ratios else None
    s["exec_stretch_total"] = (sum(r["exec_measured_s"] for r in ran) / sum(r["exec_isolated_s"] for r in ran)
                               if ran else None)
    # useful GPU work on the one GPU, from isolated runtimes: the simulator's gpu_util definition
    work = sum(r["exec_isolated_s"] for r in rows if r.get("exec_isolated_s") and r.get("started") is not None
               and args.warmup <= r["started"] <= args.duration)
    s["slot_busy_util"] = s.get("gpu_util")
    s["gpu_util"] = work / (args.duration - args.warmup)
    config = dict(vars(args), name=name, slots=args.slots, spawn_extra_s=cuda_init, cost_model=cfg.cost.to_dict(),
                  n_cells_in_corpus=len(cells), python=sys.version.split()[0])
    json.dump(config, open(os.path.join(out_dir, "config.json"), "w"), indent=2)
    json.dump(s, open(os.path.join(out_dir, "summary.json"), "w"), indent=2, default=str)
    if not args.keep_store:
        shutil.rmtree(store, ignore_errors=True)
    print(f"[{name}] done: {s['runs_done']} runs, p50 {s['start_p50']}, p95 {s['start_p95']}, "
          f"nvml util {s['nvml_gpu_util_mean']}, errors {s['errors']} -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
