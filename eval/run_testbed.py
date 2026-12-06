"""Run the testbed experiment matrix on the local GPU, one run at a time.

Each configuration runs as its own process (``python -m testbed.run``), so
GPU memory is clean between runs; finished runs (a summary.json exists)
are skipped, so the matrix can be resumed.

    python eval/run_testbed.py            # the default matrix (~2 h)
    python eval/run_testbed.py --quick    # a 3-minute smoke run

The JuNE matrix (E12 on a real GPU: real notebook rhythm, prefetch gates).
Four arms per seed (today's dispatcher and the aware policy, each with
prefetch always and with the Paperweight gate), the same sessions in all four:

    python eval/run_testbed.py --matrix june --quick --users 16       # 3-minute pilot: load, errors, GPU speed
    python eval/run_testbed.py --matrix june --users 16 --seeds 0,1 --duration 660 --warmup 60   # 8 runs x 11 min
    python eval/run_testbed.py --matrix june --users 16 --more-gates  # adds prefetch off and the selective gate
    python eval/run_testbed.py --matrix june --collect                # table + paired comparisons of finished runs
    python eval/run_testbed.py --matrix june --dry-run --duration 60 --warmup 10   # no GPU, checks the plumbing
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# (policy, gate, users) on 3 slots sharing the GPU; 15 min each, 2 min warm-up.
# 4 users: slots mostly suffice (the smoke run never queued); 8 users: more
# sessions than slots, so admission ordering and eviction matter.
MATRIX = [
    ("default", "native", 4), ("sjf", "native", 4), ("aware", "native", 4),
    ("default", "native", 8), ("fifo", "native", 8), ("sjf", "native", 8), ("aware", "native", 8),
]


# E12 on a real GPU: (policy, prefetch gate). Every seed is one block of the
# four core arms with identical sessions, so stopping early leaves whole
# blocks and each block gives paired comparisons.
JUNE_CORE = [("aware", "always"), ("aware", "paperweight"), ("default", "always"), ("default", "paperweight")]
JUNE_MORE = [("aware", "off"), ("aware", "selective")]

COLLECT = ("runs_done", "start_p50", "start_mean", "start_p95", "evictions", "warm_hit_rate", "prefetch_hit_rate",
           "burst_cold_rate", "burst_delay_mean", "other_start_mean", "occupancy", "nvml_gpu_util_mean",
           "exec_stretch_total", "errors")
PAIRS = (("aware", "paperweight", "aware", "always", "Paperweight gate, aware policy"),
         ("default", "paperweight", "default", "always", "Paperweight gate, today's dispatcher"),
         ("aware", "paperweight", "default", "always", "aware + paperweight vs today (default + always)"),
         ("aware", "always", "default", "always", "aware policy alone"))
PAIR_KEYS = ("start_p50", "start_mean", "start_p95", "evictions", "warm_hit_rate", "burst_cold_rate")


def collect(prefix: str) -> None:
    """Table of the finished runs, then each comparison paired by seed (same sessions)."""
    base = os.path.join(ROOT, "results", "raw", "testbed")
    runs = {}
    for n in sorted(os.listdir(base) if os.path.isdir(base) else []):
        d = os.path.join(base, n)
        if n.startswith(prefix) and os.path.exists(os.path.join(d, "summary.json")):
            runs[n] = (json.load(open(os.path.join(d, "config.json"))), json.load(open(os.path.join(d, "summary.json"))))
    print(f"{'run':40s}" + "".join(f"{c[:11]:>12s}" for c in COLLECT))
    for n, (_, sm) in runs.items():
        print(f"{n:40s}" + "".join(f"{sm[c]:12.3g}" if isinstance(sm.get(c), (int, float)) else f"{'-':>12s}"
                                   for c in COLLECT))
    by = {(c["policy"], c["gate"], c["users"], c["slots"], c["seed"]): sm for c, sm in runs.values()}
    for pa, ga, pb, gb, label in PAIRS:
        blocks = sorted({k[2:] for k in by if k[:2] == (pa, ga)} & {k[2:] for k in by if k[:2] == (pb, gb)})
        for users, slots in sorted({b[:2] for b in blocks}):
            seeds = [b[2] for b in blocks if b[:2] == (users, slots)]
            parts = []
            for k in PAIR_KEYS:
                ab = [(by[(pa, ga, users, slots, sd)].get(k), by[(pb, gb, users, slots, sd)].get(k)) for sd in seeds]
                ab = [(x, y) for x, y in ab if x is not None and y is not None]
                if not ab:
                    continue
                ma, mb = sum(x for x, _ in ab) / len(ab), sum(y for _, y in ab) / len(ab)
                line = f"{k:16s} {mb:8.3g} -> {ma:8.3g}"
                if all(y > 0.02 for _, y in ab):           # below 20 ms (or 2%) a relative change is noise
                    rs = [x / y - 1.0 for x, y in ab]
                    line += f"   {100 * sum(rs) / len(rs):+5.0f}%  per seed [" + " ".join(f"{100 * r:+.0f}" for r in rs) + "]"
                parts.append(line)
            print(f"\n{label}, {users} sessions on {slots} slots, seeds {seeds} (baseline -> arm, mean over seeds)\n  "
                  + "\n  ".join(parts))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--matrix", default="default", choices=("default", "june"))
    ap.add_argument("--duration", type=float, default=900.0)
    ap.add_argument("--warmup", type=float, default=120.0)
    ap.add_argument("--only", type=int, default=None, help="run just this index of the matrix")
    ap.add_argument("--slots", type=int, default=None, help="default: 3 (4 for the june matrix)")
    ap.add_argument("--users", type=int, default=12, help="june matrix: sessions (the default matrix fixes its own)")
    ap.add_argument("--n-cells", type=int, default=4, help="june matrix: GPU states per notebook")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", default=None, help="june matrix: comma list, one block of arms per seed (default: --seed)")
    ap.add_argument("--more-gates", action="store_true", help="june matrix: also prefetch off and the selective gate")
    ap.add_argument("--dry-run", action="store_true", help="no GPU: testbed/fake.py stands in for the workers")
    ap.add_argument("--collect", action="store_true", help="print a table of the finished runs and exit")
    ap.add_argument("--extra", default="", help="more testbed.run flags, e.g. '--max-peak-mb 2000 --max-restore-mb 1000'")
    args = ap.parse_args(argv)
    june = args.matrix == "june"
    slots = args.slots if args.slots is not None else (4 if june else 3)
    tag = ("dry_" if args.dry_run else "") + ("quick_" if args.quick else "")
    if args.collect:
        collect(tag + ("june_" if june else ""))
        return 0
    seeds = [int(x) for x in args.seeds.split(",")] if args.seeds else [args.seed]
    if june:
        arms = JUNE_CORE[:1] if args.quick else JUNE_CORE + (JUNE_MORE if args.more_gates else [])
        runs = [(p, g, args.users, sd) for sd in seeds for p, g in arms]
    else:
        runs = [(p, g, u, args.seed) for p, g, u in ([("sjf", "native", 4)] if args.quick else MATRIX)]
    if args.only is not None:
        runs = [runs[args.only]]
    dur, warm = (180.0, 30.0) if args.quick else (args.duration, args.warmup)
    for policy, gate, users, seed in runs:
        name = f"{tag}{'june_' if june else ''}{policy}_{gate}_u{users}_k{slots}_s{seed}"
        out = os.path.join(ROOT, "results", "raw", "testbed", name, "summary.json")
        if os.path.exists(out):
            print(f"skip {name} (done)", flush=True)
            continue
        cmd = [sys.executable, "-m", "testbed.run", "--policy", policy, "--gate", gate, "--users", str(users),
               "--slots", str(slots), "--duration", str(dur), "--warmup", str(warm), "--seed", str(seed),
               "--name", name]
        if june:
            cmd += ["--workload", "june", "--n-cells", str(args.n_cells)]
        if args.dry_run:
            cmd += ["--dry-run"]
        cmd += args.extra.split()
        t = time.time()
        print(f"=== {name}: {' '.join(cmd[2:])}", flush=True)
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [os.path.join(ROOT, "sim", "src"), env.get("PYTHONPATH")]))
        r = subprocess.run(cmd, cwd=ROOT, env=env)
        print(f"=== {name}: exit {r.returncode} after {(time.time() - t) / 60:.1f} min", flush=True)
    if june:
        collect(tag + "june_")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
