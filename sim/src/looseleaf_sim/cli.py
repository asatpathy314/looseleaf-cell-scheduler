"""Command line: run one configuration, sweep load × policies, run the
prefetch / reserve ablations, or compare prefetch-admission gates with
the ordering held fixed.

  python -m looseleaf_sim run --policy fifo --gpus 4 --users 12
  python -m looseleaf_sim sweep --policies default,fifo,sjf,fair,priority,aware --users 4,8,16 --seeds 3 --out sweep.csv
  python -m looseleaf_sim ablate --policies fifo,aware --users 12 --reserves 0,1,2
  python -m looseleaf_sim gates --policy sjf --predictor ewma --users 8,12,16,20 --seeds 3
  python -m looseleaf_sim run --workload corpus --corpus data/cells.jsonl --cost-model data/calibration.json \\
                              --policy aware --predictor hybrid --users 16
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
from looseleaf_sim.monitor import request_rows, write_jsonl
from looseleaf_sim.policies import POLICY_NAMES, make_policy
from looseleaf_sim.predictor import ALIASES, PREDICTORS, make_predictor
from looseleaf_sim.prefetch_gate import GATE_NAMES, make_gate
from looseleaf_sim.runahead import HOLD_MODES
from looseleaf_sim.workload import (
    CorpusWorkload, JuneWorkload, SyntheticWorkload, TraceWorkload, load_corpus,
    load_june_runs, make_corpus_profiles, make_profiles,
)

_CORPUS_CACHE: dict = {}
_JUNE_CACHE: dict = {}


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
    p.add_argument("--p-training", type=float, default=None,
                   help="share of training cells (default 0.2 synthetic, 0.3 corpus)")
    p.add_argument("--lead", type=float, default=5.0, help="mean prefetch lead (edit window, s)")
    p.add_argument("--duration", type=float, default=3600.0)
    p.add_argument("--warmup", type=float, default=300.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--reserve", type=int, default=0)
    p.add_argument("--prefetch-mode", default="native", choices=GATE_NAMES + ("native",),
                   help="cold-prefetch admission: off, always (LooseLeaf today), selective, or native "
                        "(each policy's own gate: always, except aware = selective)")
    p.add_argument("--no-prefetch", action="store_true", help="alias for --prefetch-mode off")
    p.add_argument("--gate-busy-frac", type=float, default=0.75, help="selective gate: max busy share")
    p.add_argument("--gate-usefulness", type=float, default=0.5, help="selective gate: min usefulness")
    p.add_argument("--gate-ignore-queue", action="store_true", help="selective gate: drop the empty-queue rule")
    p.add_argument("--gate-idle-s", type=float, default=30.0,
                   help="Paperweight gate: a prefetch may evict only a worker idle at least this long")
    p.add_argument("--gate-allow-reserved", action="store_true",
                   help="selective gate: allow evicting RESERVED workers")
    p.add_argument("--predictor", default="ewma", choices=sorted(set(PREDICTORS) | set(ALIASES)))
    p.add_argument("--policy-args", default=None, help='JSON kwargs for the policy, e.g. \'{"w_cost": 0}\'')
    p.add_argument("--retry-delay", type=float, default=5.0)
    p.add_argument("--queue-timeout", type=float, default=None)
    p.add_argument("--half-life", type=float, default=None, help="fair-share usage decay (s)")
    p.add_argument("--cost-model", default=None, help="calibration JSON (gpu/calibrate.py output)")
    p.add_argument("--spawn-s", type=float, default=None)
    p.add_argument("--restore-bw-gbps", type=float, default=None, help="local restore bandwidth, GB/s")
    p.add_argument("--workload", default="synthetic", choices=("synthetic", "corpus", "june"))
    p.add_argument("--june", default="data/june_runs.jsonl",
                   help="per-run JuNE records (eval/june_extract.py) for --workload june")
    p.add_argument("--p-gpu", type=float, default=1.0, help="june: share of notebook cells that are GPU cells")
    p.add_argument("--edit-frac", type=float, default=0.7, help="june: share of the gap before an edited run "
                   "that the prefetch leads it by")
    p.add_argument("--client-rtt", type=float, default=0.05, help="june: minimum gap between two runs (s)")
    p.add_argument("--gap-scale", type=float, default=1.0, help="june: multiply every recorded gap")
    p.add_argument("--hold-mode", default="off", choices=HOLD_MODES,
                   help="run-ahead: keep a worker non-evictable after its cell ends")
    p.add_argument("--hold-s", type=float, default=2.0, help="run-ahead hold length (s)")
    p.add_argument("--hold-gap-s", type=float, default=2.0, help="run-ahead: a run within this of the previous "
                   "cell's end counts as mid-burst")
    p.add_argument("--runahead-warm", action="store_true", help="run-ahead: also warm the next-cell hint")
    p.add_argument("--victim-order", default="class", choices=("class", "recency"),
                   help="eviction order: IDLE before RESERVED (LooseLeaf today), or least recently active first")
    p.add_argument("--hold-next-max-s", type=float, default=None,
                   help="run-ahead: hold only if the likely next cell is predicted to run at most this long")
    p.add_argument("--corpus", default="data/cells.jsonl", help="measured cells for --workload corpus")
    p.add_argument("--n-cells", type=int, default=None, help="cells per notebook")
    p.add_argument("--p-edit", type=float, default=0.3, help="corpus: chance a run follows an edit")
    p.add_argument("--max-peak-mb", type=float, default=None, help="corpus: drop cells above this peak")
    p.add_argument("--trace", default=None, help="JSONL trace to replay instead of a generated load")
    p.add_argument("--monitor-interval", type=float, default=None, help="time-series sample period (s)")
    p.add_argument("--slots-per-gpu", type=int, default=1, help=">1: slots time-share each GPU")
    p.add_argument("--gpu-share", default=None,
                   help="aggregate throughput curve s(1),s(2),... (default: from --cost-model, else 1.0)")
    p.add_argument("--interactive-reserve", type=int, default=0,
                   help="available slots that runs predicted long may not take")
    p.add_argument("--long-threshold", type=float, default=10.0, help="predicted seconds that count as long")
    p.add_argument("--heavy-users", type=int, default=0, help="corpus: users that train much more")
    p.add_argument("--check", action="store_true", help="assert engine invariants after every event")


def _cost(args) -> CostModel:
    c = CostModel.from_json(args.cost_model) if args.cost_model else CostModel()
    if args.spawn_s is not None:
        c = replace(c, spawn_s=args.spawn_s)
    if args.restore_bw_gbps is not None:
        c = replace(c, restore_bw_local=args.restore_bw_gbps * 1e9)
    return c


def _gpu_share(args) -> tuple:
    if args.gpu_share:
        return tuple(float(x) for x in args.gpu_share.split(","))
    if args.cost_model:
        with open(args.cost_model) as fh:
            cal = json.load(fh)
        if cal.get("gpu_share_speedup"):
            return tuple(float(x) for x in cal["gpu_share_speedup"])
    return (1.0,)


def _gate_mode(args, override: str | None = None) -> str:
    if override is not None:
        return override
    return "off" if args.no_prefetch else args.prefetch_mode


def build(args, *, policy: str, users: int, seed: int, reserve: int, gate_mode: str):
    """Simulator for one configuration (shared by the CLI and eval/)."""
    prefetch = gate_mode != "off"
    cfg = SimConfig(
        hosts=_hosts(args.gpus, args.hosts), cost=_cost(args), reserve=reserve,
        prefetch=prefetch, duration_s=args.duration, warmup_s=args.warmup,
        retry_delay_s=args.retry_delay, queue_timeout_s=args.queue_timeout,
        usage_half_life_s=args.half_life, check_invariants=args.check, seed=seed,
        monitor_interval_s=args.monitor_interval, slots_per_gpu=args.slots_per_gpu,
        gpu_share_speedup=_gpu_share(args), interactive_reserve=args.interactive_reserve,
        long_threshold_s=args.long_threshold,
        hold_mode=args.hold_mode, hold_s=args.hold_s, hold_gap_s=args.hold_gap_s,
        runahead_warm=args.runahead_warm, hold_next_max_s=args.hold_next_max_s,
        victim_order=args.victim_order,
    )
    if args.trace:
        wl = TraceWorkload.load(args.trace)
    elif args.workload == "corpus":
        key = (args.corpus, args.max_peak_mb)
        if key not in _CORPUS_CACHE:
            _CORPUS_CACHE[key] = load_corpus(args.corpus, max_peak_mb=args.max_peak_mb)
        kw = {} if args.n_cells is None else {"n_cells": args.n_cells}
        profiles = make_corpus_profiles(users, think_mean_s=args.think,
                                        p_training=0.3 if args.p_training is None else args.p_training,
                                        spec_users=args.spec_users, spec_per_min=args.spec_per_min,
                                        lead_mean_s=args.lead, p_edit=args.p_edit,
                                        heavy_users=args.heavy_users, **kw)
        wl = CorpusWorkload(_CORPUS_CACHE[key], profiles, seed=seed, prefetch=prefetch)
    elif args.workload == "june":
        key = (args.corpus, args.max_peak_mb)
        if key not in _CORPUS_CACHE:
            _CORPUS_CACHE[key] = load_corpus(args.corpus, max_peak_mb=args.max_peak_mb)
        if args.june not in _JUNE_CACHE:
            _JUNE_CACHE[args.june] = load_june_runs(args.june)
        wl = JuneWorkload(_JUNE_CACHE[args.june], _CORPUS_CACHE[key], users, seed=seed, prefetch=prefetch,
                          p_gpu=args.p_gpu, edit_frac=args.edit_frac, client_rtt_s=args.client_rtt,
                          gap_scale=args.gap_scale,
                          p_training=0.3 if args.p_training is None else args.p_training,
                          **({} if args.n_cells is None else {"n_cells": args.n_cells}))
    else:
        kw = {} if args.n_cells is None else {"n_cells": args.n_cells}
        profiles = make_profiles(users, think_mean_s=args.think,
                                 p_training=0.2 if args.p_training is None else args.p_training,
                                 spec_users=args.spec_users, spec_per_min=args.spec_per_min,
                                 lead_mean_s=args.lead, **kw)
        wl = SyntheticWorkload(profiles, seed=seed, prefetch=prefetch)
    cfg.priorities = {u.name: u.priority for u in wl.profiles()}
    pkw = json.loads(args.policy_args) if args.policy_args else {}
    gate = None                               # "native" / "off": keep the policy's own gate
    if gate_mode == "selective":
        gate = make_gate("selective", max_busy_frac=args.gate_busy_frac, min_usefulness=args.gate_usefulness,
                         require_empty_queue=not args.gate_ignore_queue,
                         protect_reserved=not args.gate_allow_reserved)
    elif gate_mode == "always":
        gate = make_gate("always")
    elif gate_mode == "paperweight":
        gate = make_gate("paperweight", min_idle_s=args.gate_idle_s)
    pol = make_policy(policy, gate=gate, **pkw)
    return Simulator(cfg, pol, wl, predictor=make_predictor(args.predictor))


def run_one(args, *, policy: str, users: int, seed: int, reserve: int, prefetch: bool = True,
            gate_mode: str | None = None, events: str | None = None) -> dict:
    mode = gate_mode if gate_mode is not None else (_gate_mode(args) if prefetch else "off")
    sim = build(args, policy=policy, users=users, seed=seed, reserve=reserve, gate_mode=mode)
    res = sim.run()
    if events:
        write_jsonl(events, request_rows(res))
    out = summarize(res)
    out["seed"] = seed
    out["gate"] = mode if mode != "native" else f"native:{sim.policy.gate.name}"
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
        keys = [k for _, k, _ in COLUMNS] + ["gate", "seed"]
        with open(args.out, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(keys)
            for r in rows:
                w.writerow([r.get(k) for k in keys])
        print(f"wrote {args.out}", file=sys.stderr)


def cmd_run(args) -> int:
    row = run_one(args, policy=args.policy, users=int(args.users.split(",")[0]), seed=args.seed,
                  reserve=args.reserve, events=args.events)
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
            per_seed = [run_one(args, policy=policy, users=users, seed=args.seed + i, reserve=args.reserve)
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


def cmd_gates(args) -> int:
    rows = []
    for users in [int(x) for x in args.users.split(",")]:
        for mode in args.gates.split(","):
            per_seed = [run_one(args, policy=args.policy, users=users, seed=args.seed + i,
                                reserve=args.reserve, gate_mode=mode) for i in range(args.seeds)]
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
    p.add_argument("--events", default=None, help="write the per-request event log (JSONL)")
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

    p = sub.add_parser("gates", help="prefetch-admission arms with the ordering held fixed")
    _add_common(p)
    p.add_argument("--policy", default="sjf", choices=POLICY_NAMES)
    p.add_argument("--gates", default="off,always,selective")
    p.add_argument("--seeds", type=int, default=1)
    p.add_argument("--out", default=None)
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_gates)

    args = ap.parse_args(argv)
    return args.fn(args)
