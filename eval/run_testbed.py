"""Run the testbed experiment matrix on the local GPU, one run at a time.

Each configuration runs as its own process (``python -m testbed.run``), so
GPU memory is clean between runs; finished runs (a summary.json exists)
are skipped, so the matrix can be resumed.

    python eval/run_testbed.py            # the default matrix (~2 h)
    python eval/run_testbed.py --quick    # a 3-minute smoke run
"""
from __future__ import annotations

import argparse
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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--duration", type=float, default=900.0)
    ap.add_argument("--warmup", type=float, default=120.0)
    ap.add_argument("--only", type=int, default=None, help="run just this index of the matrix")
    ap.add_argument("--slots", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    runs = [("sjf", "native", 4)] if args.quick else MATRIX
    if args.only is not None:
        runs = [runs[args.only]]
    dur, warm = (180.0, 30.0) if args.quick else (args.duration, args.warmup)
    for policy, gate, users in runs:
        name = f"{'quick_' if args.quick else ''}{policy}_{gate}_u{users}_k{args.slots}_s{args.seed}"
        out = os.path.join(ROOT, "results", "raw", "testbed", name, "summary.json")
        if os.path.exists(out):
            print(f"skip {name} (done)", flush=True)
            continue
        cmd = [sys.executable, "-m", "testbed.run", "--policy", policy, "--gate", gate, "--users", str(users),
               "--slots", str(args.slots), "--duration", str(dur), "--warmup", str(warm), "--seed", str(args.seed),
               "--name", name]
        t = time.time()
        print(f"=== {name}: {' '.join(cmd[2:])}", flush=True)
        r = subprocess.run(cmd, cwd=ROOT)
        print(f"=== {name}: exit {r.returncode} after {(time.time() - t) / 60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
