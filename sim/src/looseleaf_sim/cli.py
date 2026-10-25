"""Command line: run one configuration, sweep load × policies, or run
the prefetch / reserve ablations.

  python -m looseleaf_sim run --policy fifo --gpus 4 --users 12
  python -m looseleaf_sim sweep --policies default,fifo,sjf,fair,priority,aware --users 4,8,16 --seeds 3 --out sweep.csv
  python -m looseleaf_sim ablate --policies fifo,aware --users 12 --reserves 0,1,2
  python -m looseleaf_sim run --trace trace.jsonl --policy sjf
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import replace

from looseleaf_sim.engine import SimConfig, Simulator
from looseleaf_sim.metrics import COLUMNS, summarize, table
from looseleaf_sim.model import CostModel
from looseleaf_sim.policies import POLICY_NAMES, make_policy
from looseleaf_sim.predictor import PREDICTORS, make_predictor
from looseleaf_sim.workload import SyntheticWorkload, TraceWorkload, make_profiles


def _hosts(gpus: int, hosts: int) -> tuple:
    base, extra = divmod(gpus, hosts)
    return tuple((f"h{i}", base + (1 if i < extra else 0)) for i in range(hosts))


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--gpus", type=int, default=4)
    p.add_argument("--hosts", type=int, default=1)
    p.add_argument("--users", default="8", help="user count, or comma list for sweeps")
    p.add_argument("--spec-users", type=int, default=0, help="speculation-heavy users to add")
    p.add_argument("--spec-per-min", type=float, default=6.0)
    p.add_argument("--think", type=float, default=20.0, help="mean think/edit time (s)")
    p.add_argument("--p-training", type=float, default=0.2)
    p.add_argument("--lead", type=float, default=5.0, help="mean prefetch lead (s)")
    p.add_argument("--duration", type=float, default=3600.0)
    p.add_argument("--warmup", type=float, default=300.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--reserve", type=int, default=0)
    p.add_argument("--no-prefetch", action="store_true")
    p.add_argument("--predictor", default="ewma", choices=sorted(PREDICTORS))
    p.add_argument("--retry-delay", type=float, default=5.0)
    p.add_argument("--queue-timeout", type=float, default=None)
    p.add_argument("--half-life", type=float, default=None, help="fair-share usage decay (s)")
    p.add_argument("--spawn-s", type=float, default=None)
    p.add_argument("--restore-bw-gbps", type=float, default=None, help="local restore bandwidth, GB/s")
    p.add_argument("--trace", default=None, help="JSONL trace to replay instead of the synthetic load")
    p.add_argument("--check", action="store_true", help="assert engine invariants after every event")


def _cost(args) -> CostModel:
    c = CostModel()
    if args.spawn_s is not None:
        c = replace(c, spawn_s=args.spawn_s)
    if args.restore_bw_gbps is not None:
        c = replace(c, restore_bw_local=args.restore_bw_gbps * 1e9)
    return c


def run_one(args, *, policy: str, users: int, seed: int, reserve: int, prefetch: bool) -> dict:
    cfg = SimConfig(
        hosts=_hosts(args.gpus, args.hosts), cost=_cost(args), reserve=reserve,
        prefetch=prefetch, duration_s=args.duration, warmup_s=args.warmup,
        retry_delay_s=args.retry_delay, queue_timeout_s=args.queue_timeout,
        usage_half_life_s=args.half_life, check_invariants=args.check, seed=seed,
    )
    if args.trace:
        wl = TraceWorkload.load(args.trace)
    else:
        profiles = make_profiles(users, think_mean_s=args.think, p_training=args.p_training,
                                 spec_users=args.spec_users, spec_per_min=args.spec_per_min,
                                 lead_mean_s=args.lead)
        wl = SyntheticWorkload(profiles, seed=seed, prefetch=prefetch)
    cfg.priorities = {u.name: u.priority for u in wl.profiles()}
    sim = Simulator(cfg, make_policy(policy), wl, predictor=make_predictor(args.predictor))
    out = summarize(sim.run())
    out["seed"] = seed
    return out


def _avg(rows: list) -> dict:
    """Average numeric fields across seeds; keep the first row's labels."""
    if len(rows) == 1:
        return rows[0]
    out = dict(rows[0])
    for k, v in rows[0].items():
        if isinstance(v, (int, float)) and not isinstance(v, bool) and k != "seed":
            vals = [r[k] for r in rows if r.get(k) is not None]
            out[k] = sum(vals) / len(vals) if vals else None
    out["seed"] = f"{len(rows)}x"
    out.pop("per_user", None)
    return out


def _emit(rows: list, args) -> None:
    if getattr(args, "json", False):
        print(json.dumps(rows, indent=2, default=str))
    else:
        print(table(rows))
    if getattr(args, "out", None):
        keys = [k for _, k, _ in COLUMNS] + ["seed"]
        with open(args.out, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(keys)
            for r in rows:
                w.writerow([r.get(k) for k in keys])
        print(f"wrote {args.out}", file=sys.stderr)


def cmd_run(args) -> int:
    row = run_one(args, policy=args.policy, users=int(args.users.split(",")[0]), seed=args.seed,
                  reserve=args.reserve, prefetch=not args.no_prefetch)
    if args.json:
        print(json.dumps(row, indent=2, default=str))
    else:
        print(table([row]))
        print("\nper user:")
        for u, d in row["per_user"].items():
            print(f"  {u:>8}  runs={d['runs']:3d} done={d['done']:3d} failed={d['failed']:3d} "
                  f"share={d['share'] if d['share'] is None else round(d['share'], 2)} "
                  f"start_p50={d['start_p50'] if d['start_p50'] is None else round(d['start_p50'], 2)} "
                  f"slowdown={d['slowdown_mean'] if d['slowdown_mean'] is None else round(d['slowdown_mean'], 2)}")
    return 0


def cmd_sweep(args) -> int:
    rows = []
    for users in [int(x) for x in args.users.split(",")]:
        for policy in args.policies.split(","):
            per_seed = [run_one(args, policy=policy, users=users, seed=args.seed + i,
                                reserve=args.reserve, prefetch=not args.no_prefetch)
                        for i in range(args.seeds)]
            rows.append(_avg(per_seed))
    _emit(rows, args)
    return 0


def cmd_ablate(args) -> int:
    rows = []
    users = int(args.users.split(",")[0])
    for policy in args.policies.split(","):
        for prefetch in (True, False):
            for reserve in [int(x) for x in args.reserves.split(",")]:
                if not prefetch and reserve != 0:
                    continue
                per_seed = [run_one(args, policy=policy, users=users, seed=args.seed + i,
                                    reserve=reserve, prefetch=prefetch) for i in range(args.seeds)]
                rows.append(_avg(per_seed))
    _emit(rows, args)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="looseleaf-sim", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="one configuration")
    _add_common(p)
    p.add_argument("--policy", default="default", choices=POLICY_NAMES)
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("sweep", help="users × policies, averaged over seeds")
    _add_common(p)
    p.add_argument("--policies", default=",".join(POLICY_NAMES))
    p.add_argument("--seeds", type=int, default=1)
    p.add_argument("--out", default=None, help="CSV path")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_sweep)

    p = sub.add_parser("ablate", help="prefetch on/off × reserve sweep")
    _add_common(p)
    p.add_argument("--policies", default="default,fifo,aware")
    p.add_argument("--reserves", default="0,1,2")
    p.add_argument("--seeds", type=int, default=1)
    p.add_argument("--out", default=None)
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_ablate)

    args = ap.parse_args(argv)
    return args.fn(args)
