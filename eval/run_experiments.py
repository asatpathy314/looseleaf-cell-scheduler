"""Run the simulator experiments in parallel and write CSVs.

Every experiment is a list of jobs (configuration x seed). Jobs run in a
process pool; each returns the full ``metrics.summarize`` row. Two files
per experiment:

  results/raw/<exp>.csv   one row per (configuration, seed)
  results/<exp>.csv       mean and 95% CI half-width (t-distribution) per
                          configuration over seeds

Defaults (the "primary" setting): corpus workload from the GPU-measured
cells, calibrated cost model, 4 GPUs on one host, 4 h simulated with a
10 min warm-up, 5 seeds (0-4), the ``hybrid`` predictor for predictive
policies. Users draw from per-user random streams, so configurations
that differ only in policy see identical user behaviour (paired seeds).

    python eval/run_experiments.py                   # everything
    python eval/run_experiments.py e1_load e4_gates  # selected
    python eval/run_experiments.py --list
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "sim", "src"))

SEEDS = (0, 1, 2, 3, 4)
TUNE_SEEDS = (100, 101, 102)
POLICIES = ("default", "fifo", "sjf", "fair", "priority", "aware_v1", "aware")

BASE = {
    "workload": "corpus", "corpus": os.path.join(ROOT, "data", "cells.jsonl"),
    "cost_model": os.path.join(ROOT, "data", "calibration.json"),
    "duration": 14400.0, "warmup": 600.0, "gpus": 4, "hosts": 1, "predictor": "hybrid",
    "think": 20.0, "lead": 5.0,
}
SYNTH = {"workload": "synthetic", "cost_model": None, "predictor": "ewma", "duration": 14400.0, "warmup": 300.0}

T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
CI_KEYS = ("start_p50", "start_p95", "start_p99", "queue_delay_mean", "completion_p95", "exec_util", "gpu_util",
           "occupancy", "throughput_per_min", "fairness_jain_share", "fairness_jain_slowdown", "warm_hit_rate",
           "prefetch_hit_rate", "evictions", "start_p95_inference", "start_p95_training", "start_p50_inference",
           "pred_log_mae", "pred_spearman", "slowdown_mean", "runs_failed", "retries", "q_runs_mean",
           "restore_gb", "start_max", "start_p95_all", "start_p99_all", "wait_max_all", "runs_unstarted",
           "start_mean", "burst_start_mean", "burst_start_p95", "burst_cold_rate", "other_start_mean",
           "other_start_p95", "burst_delay_mean", "burst_delay_p95", "hold_slot_frac", "hold_hit_rate",
           "restore_s_mean")


def job(exp: str, policy: str, users: int, seed: int, *, gate: str = "native", reserve: int = 0,
        label: str = "", **over) -> dict:
    return {"exp": exp, "policy": policy, "users": users, "seed": seed, "gate": gate, "reserve": reserve,
            "label": label, "over": over}


# ----------------------------------------------------------------------
# experiment definitions
# ----------------------------------------------------------------------
def e1_load():
    out = []
    for gpus, hosts, loads in ((4, 1, (8, 16, 24, 32, 40, 48, 56, 64)), (8, 2, (16, 32, 48, 64, 80, 96, 112))):
        for pol in POLICIES:
            for u in loads:
                for s in SEEDS:
                    out.append(job("e1_load", pol, u, s, label=f"{gpus}gpu", gpus=gpus, hosts=hosts))
    return out


def e1s_load_synthetic():
    """The October deck's setting (synthetic cells, placeholder costs), with
    the corrected workload, for continuity."""
    out = []
    for pol in POLICIES:
        for u in (4, 8, 12, 16, 20, 24):
            for s in SEEDS:
                out.append(job("e1s_load_synthetic", pol, u, s, label="synthetic", **SYNTH))
    return out


def e2_mix():
    out = []
    for pt in (0.0, 0.15, 0.3, 0.5, 0.7):
        for pol in ("fifo", "sjf", "fair", "aware"):
            for s in SEEDS:
                out.append(job("e2_mix", pol, 40, s, label=f"ptrain={pt}", p_training=pt))
    return out


def e3_spec():
    out = []
    for su, spm in ((0, 6.0), (1, 6.0), (1, 15.0), (1, 30.0), (2, 15.0), (2, 30.0)):
        for pol in ("fifo", "sjf", "aware_v1", "aware"):
            for s in SEEDS:
                out.append(job("e3_spec", pol, 40, s, label=f"spec{su}x{spm:g}", spec_users=su, spec_per_min=spm))
        for s in SEEDS:
            out.append(job("e3_spec", "sjf", 40, s, gate="selective", label=f"spec{su}x{spm:g}",
                           spec_users=su, spec_per_min=spm))
    return out


def e4_gates():
    out = []
    for gate in ("off", "always", "selective"):
        for u in (8, 16, 24, 32, 40, 48, 56, 64):
            for s in SEEDS:
                out.append(job("e4_gates", "sjf", u, s, gate=gate, label="corpus"))
        for u in (16, 32, 48):
            for s in SEEDS:
                out.append(job("e4_gates", "sjf", u, s, gate=gate, label="corpus+spec", spec_users=1,
                               spec_per_min=15.0))
        for u in (4, 8, 12, 16, 20, 24):
            for s in SEEDS:
                out.append(job("e4_gates", "sjf", u, s, gate=gate, label="synthetic", **SYNTH))
    # sub-ablations of the selective gate at a contended load
    for label, kw in (("sel-no-queue-rule", {"gate_ignore_queue": True}),
                      ("sel-no-busy-rule", {"gate_busy_frac": 1.01}),
                      ("sel-no-usefulness", {"gate_usefulness": 0.0}),
                      ("sel-allow-reserved", {"gate_allow_reserved": True})):
        for u in (32, 48):
            for s in SEEDS:
                out.append(job("e4_gates", "sjf", u, s, gate="selective", label=label, spec_users=1,
                               spec_per_min=15.0, **kw))
    return out


def e5_reserve():
    out = []
    for k in (0, 1, 2):
        for pol in ("fifo", "sjf", "aware"):
            for u in (24, 40, 56):
                for s in SEEDS:
                    out.append(job("e5_reserve", pol, u, s, label=f"interactive={k}", interactive_reserve=k,
                                   long_threshold=10.0))
    for r in (1, 2):
        for pol in ("fifo", "sjf", "aware"):
            for u in (24, 40, 56):
                for s in SEEDS:
                    out.append(job("e5_reserve", pol, u, s, reserve=r, label=f"prefetch_reserve={r}"))
    return out


def e6_pred():
    out = []
    for pred in ("oracle", "ewma", "class", "session_mean", "hint", "learned", "hybrid", "constant"):
        for u in (32, 40, 48):
            for pe in (0.0, 0.3, 0.6):
                for s in SEEDS:
                    out.append(job("e6_pred", "sjf", u, s, label=f"p_edit={pe}", predictor=pred, p_edit=pe))
    for pred in ("ewma", "hybrid", "oracle"):
        for s in SEEDS:
            out.append(job("e6_pred", "aware", 40, s, label="p_edit=0.3", predictor=pred))
    # how much the learned model's training-set overlap matters
    for oof in ("family", "insample"):
        for pred in ("learned", "hybrid"):
            for s in SEEDS:
                out.append(job("e6_pred", "sjf", 40, s, label=f"p_edit=0.3,oof={oof}", predictor=pred, oof=oof))
    return out


def e7_sens():
    out = []
    pinned = os.path.join(ROOT, "data", "calibration_pinned.json")
    for name, cm in (("placeholder", None), ("calibrated", BASE["cost_model"]), ("pinned", pinned)):
        for pol in ("fifo", "sjf", "aware"):
            for s in SEEDS:
                out.append(job("e7_sens", pol, 40, s, label=f"cost={name}", cost_model=cm))
    for bw in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
        for pol in ("fifo", "sjf", "aware"):
            for s in SEEDS:
                out.append(job("e7_sens", pol, 40, s, label=f"bw={bw}", restore_bw_gbps=bw))
    for sp in (0.1, 0.3, 1.0, 3.0):
        for pol in ("fifo", "sjf", "aware"):
            for s in SEEDS:
                out.append(job("e7_sens", pol, 40, s, label=f"spawn={sp}", spawn_s=sp))
    return out


def e8_fair():
    out = []
    for u in (32, 48):
        for pol in ("fifo", "sjf", "fair", "priority", "aware"):
            for s in SEEDS:
                out.append(job("e8_fair", pol, u, s, label="heavy=1/4", heavy_users=u // 4))
        for hl in (60.0, 600.0, 3600.0):
            for s in SEEDS:
                out.append(job("e8_fair", "fair", u, s, label=f"heavy=1/4,hl={hl:g}", heavy_users=u // 4,
                               half_life=hl))
    return out


def e11_consol():
    out = []
    for k in (1, 2, 3, 4):
        for pol in ("fifo", "sjf", "aware"):
            for u in (32, 48, 64):
                for s in SEEDS:
                    out.append(job("e11_consol", pol, u, s, label=f"slots/gpu={k}", gpus=4 * k, hosts=1,
                                   slots_per_gpu=k))
    return out


def tune_aware():
    """Grid over aware-v2 parameters on validation seeds (not the 0-4 used
    for reporting), at three loads with one speculative user."""
    grid = []
    for w_cost in (0.0, 1.0):
        for fair in (True, False):
            grid.append({"age_mode": "hrrn", "w_cost": w_cost, "fair_tiebreak": fair})
            for base in (1.0, 2.0):
                for age in (2.0, 4.0, 8.0, None):
                    grid.append({"age_mode": "threshold", "w_cost": w_cost, "bucket_base": base,
                                 "age_factor": age, "fair_tiebreak": fair})
    out = []
    for g in grid:
        pa = json.dumps(g, sort_keys=True)
        for gate in ("always", "selective"):
            for u in (24, 32, 40):
                for s in TUNE_SEEDS:
                    out.append(job("tune_aware", "aware", u, s, gate=gate, label=pa, policy_args=pa,
                                   spec_users=1, spec_per_min=15.0))
    for u in (24, 32, 40):                      # references on the same seeds
        for s in TUNE_SEEDS:
            out.append(job("tune_aware", "sjf", u, s, label="ref", spec_users=1, spec_per_min=15.0))
            out.append(job("tune_aware", "fifo", u, s, label="ref", spec_users=1, spec_per_min=15.0))
    return out


def tune_cap():
    """Follow-up to tune_aware: exact cost-aware SJF with an absolute
    starvation cap (aged = waited longer than the cap) instead of
    proportional aging, on the same validation seeds and loads."""
    out = []
    for cap in (300.0, 600.0, 900.0, None):
        for gate in ("always", "selective"):
            g = {"age_mode": "threshold", "w_cost": 1.0, "bucket_base": 1.0, "fair_tiebreak": True,
                 "age_factor": 0.0 if cap is not None else None, "age_floor_s": cap if cap is not None else 30.0}
            pa = json.dumps(g, sort_keys=True)
            for u in (24, 32, 40):
                for s in TUNE_SEEDS:
                    out.append(job("tune_cap", "aware", u, s, gate=gate, label=pa, policy_args=pa,
                                   spec_users=1, spec_per_min=15.0))
    return out


def tune_fair():
    """Follow-up: exact SJF vs factor-2 buckets (fair-share tie-break inside
    a bucket) when a quarter of the users are training-heavy."""
    out = []
    for base in (1.0, 2.0):
        pa = json.dumps({"age_mode": "threshold", "w_cost": 1.0, "bucket_base": base, "fair_tiebreak": True,
                         "age_factor": 0.0, "age_floor_s": 900.0}, sort_keys=True)
        for u in (32, 48):
            for s in TUNE_SEEDS:
                out.append(job("tune_fair", "aware", u, s, gate="selective", label=pa, policy_args=pa,
                               heavy_users=u // 4))
    return out


def diag_aware_v1():
    """Which term of the October aware policy costs tail latency?"""
    out = []
    for setting, extra in (("synthetic+spec", dict(SYNTH, spec_users=1)),
                           ("corpus+spec", {"spec_users": 1, "spec_per_min": 15.0})):
        users = 16 if setting.startswith("synthetic") else 40
        for label, pol, pa in (("sjf", "sjf", None),
                               ("v1", "aware_v1", None),
                               ("v1 w_cost=0", "aware_v1", {"w_cost": 0.0}),
                               ("v1 w_fair=0", "aware_v1", {"w_fair": 0.0}),
                               ("v1 w_age=0", "aware_v1", {"w_age": 0.0}),
                               ("v1 cost=0,fair=0", "aware_v1", {"w_cost": 0.0, "w_fair": 0.0}),
                               ("v2", "aware", None)):
            for s in SEEDS:
                kw = dict(extra)
                if pa:
                    kw["policy_args"] = json.dumps(pa)
                out.append(job("diag_aware_v1", pol, users, s, label=f"{setting}|{label}", **kw))
    return out


# ----------------------------------------------------------------------
# E12: the JuNE-timed workload (real notebook rhythm, eval/june_extract.py)
# ----------------------------------------------------------------------
JUNE = {"workload": "june", "june": os.path.join(ROOT, "data", "june_runs.jsonl")}

# run-ahead arms: what happens to a session's worker when its cell ends
HOLD_ARMS = {
    "off": {},                                                       # evictable at once (today)
    "hold 0.25s": {"hold_mode": "always", "hold_s": 0.25},           # covers a client round trip
    "hold 1s": {"hold_mode": "always", "hold_s": 1.0},
    "hold 2s": {"hold_mode": "always", "hold_s": 2.0},
    "burst 2s": {"hold_mode": "burst", "hold_s": 2.0},               # only after a run that came within 2 s
    "burst|rerun 2s": {"hold_mode": "burst_or_rerun", "hold_s": 2.0},
    "hold 0.25s if next<=2s": {"hold_mode": "always", "hold_s": 0.25, "hold_next_max_s": 2.0},
    "oracle 2s": {"hold_mode": "oracle", "hold_s": 2.0},             # knows the next arrival
    "next-cell warm": {"runahead_warm": True},                       # no hold; restore the cell below
    "recency eviction": {"victim_order": "recency"},                 # no hold; one LRU list
}


# prefetch-gate arms: label -> (gate, extra args)
GATE_ARMS = {
    "off": ("off", {}),
    "always": ("always", {}),
    "selective": ("selective", {}),
    "paperweight 0s": ("paperweight", {"gate_idle_s": 0.0}),      # may evict any keep-warm worker, never a prepared one
    "paperweight 10s": ("paperweight", {"gate_idle_s": 10.0}),
    "paperweight 30s": ("paperweight", {"gate_idle_s": 30.0}),
    "paperweight 60s": ("paperweight", {"gate_idle_s": 60.0}),
    "paperweight 120s": ("paperweight", {"gate_idle_s": 120.0}),
}


def _gate_job(exp: str, pol: str, u: int, s: int, arm: str, prefix: str = "", **extra) -> dict:
    gate, kw = GATE_ARMS[arm]
    return job(exp, pol, u, s, gate=gate, label=prefix + arm, **JUNE, **kw, **extra)


def e12_june_load():
    """Policies under real notebook rhythm, 4 GPUs: each with its own
    prefetch gate ("native"), plus today's dispatcher and the aware policy
    with the Paperweight gate."""
    out = [job("e12_june_load", pol, u, s, label="native", **JUNE)
           for pol in ("default", "fifo", "sjf", "fair", "aware")
           for u in (8, 12, 16, 20, 24, 28, 32) for s in SEEDS]
    out += [_gate_job("e12_june_load", pol, u, s, "paperweight 30s")
            for pol in ("default", "sjf", "aware") for u in (8, 12, 16, 20, 24, 28, 32) for s in SEEDS]
    return out


def e12_june_gates():
    """Does edit-triggered prefetch pay on a contended pool, and when may it
    evict? Gate off / always / selective / paperweight (several thresholds)."""
    return [_gate_job("e12_june_gates", pol, u, s, arm)
            for pol in ("default", "fifo", "aware") for arm in GATE_ARMS
            for u in (4, 6, 8, 12, 16, 24, 32) for s in SEEDS]


def e12_june_gate_sens():
    """Is the Paperweight gate's gain an artifact of one modelling choice? Larger
    session state, fewer GPU cells per notebook, shorter or longer edit
    windows, an 8-GPU pool, a second host."""
    settings = (
        ("state x5", {"restore_bw_gbps": 0.33}, (8, 16, 24)),
        ("state x17", {"restore_bw_gbps": 0.1}, (8, 16, 24)),
        ("35% GPU cells", {"p_gpu": 0.35}, (16, 32, 48)),
        ("edit window x0.5", {"edit_frac": 0.35}, (8, 16, 24)),
        ("edit window = whole gap", {"edit_frac": 1.0}, (8, 16, 24)),
        ("8 GPUs", {"gpus": 8}, (16, 32, 48)),
        ("2 hosts x 4 GPUs", {"gpus": 8, "hosts": 2}, (16, 32, 48)),
    )
    return [_gate_job("e12_june_gate_sens", pol, u, s, arm, prefix=f"{name}|", **extra)
            for name, extra, users in settings for pol in ("fifo", "aware")
            for arm in ("off", "always", "selective", "paperweight 30s") for u in users for s in SEEDS]


def e12_june_hold():
    """Keep a session's worker across a run-through? Hold arms x policies x load."""
    arms = ("off", "hold 0.25s", "hold 1s", "hold 2s", "burst 2s", "burst|rerun 2s",
            "hold 0.25s if next<=2s", "oracle 2s")
    return [job("e12_june_hold", pol, u, s, label=arm, **JUNE, **HOLD_ARMS[arm])
            for pol in ("fifo", "sjf", "aware") for arm in arms for u in (12, 16, 24) for s in SEEDS]


def e12_june_sens():
    """Do the E12 conclusions survive larger session state, fewer GPU cells
    per notebook, a slower client, and the two no-hold variants?"""
    settings = (
        ("base", {}, (16, 24)),
        ("state x5", {"restore_bw_gbps": 0.33}, (16, 24)),           # calibrated 1.66 GB/s over 5
        ("state x17", {"restore_bw_gbps": 0.1}, (16, 24)),
        ("35% GPU cells", {"p_gpu": 0.35}, (32, 48)),
        ("client rtt 0.2s", {"client_rtt": 0.2}, (16, 24)),
    )
    arms = ("off", "hold 0.25s", "oracle 2s", "next-cell warm", "recency eviction")
    return [job("e12_june_sens", pol, u, s, label=f"{name}|{arm}", **JUNE, **extra, **HOLD_ARMS[arm])
            for name, extra, users in settings for pol in ("fifo", "aware") for arm in arms
            for u in users for s in SEEDS]


EXPERIMENTS = {f.__name__: f for f in (e1_load, e1s_load_synthetic, e2_mix, e3_spec, e4_gates, e5_reserve,
                                        e6_pred, e7_sens, e8_fair, e11_consol, tune_aware, tune_cap, tune_fair,
                                        diag_aware_v1, e12_june_load, e12_june_gates, e12_june_gate_sens,
                                        e12_june_hold, e12_june_sens)}


# ----------------------------------------------------------------------
# execution
# ----------------------------------------------------------------------
def _args(over: dict):
    from looseleaf_sim import cli as simcli
    p = argparse.ArgumentParser()
    simcli._add_common(p)
    a = p.parse_args([])
    for k, v in {**BASE, **over}.items():
        setattr(a, k, v)
    return a


OOF_TABLE = os.path.join(ROOT, "results", "predictor_oof.csv")


def run_job(j: dict) -> dict:
    from looseleaf_sim import cli as simcli
    from looseleaf_sim.metrics import summarize
    # the learned predictor scores corpus cells out of fold (never on its own
    # training data): default = a model that did not see the cell's template
    oof = j["over"].get("oof", "template")
    if oof in ("template", "family") and os.path.exists(OOF_TABLE):
        os.environ["LOOSELEAF_RUNTIME_OOF"] = f"{OOF_TABLE}:{oof}_mlp_s"
    else:
        os.environ.pop("LOOSELEAF_RUNTIME_OOF", None)
    over = {k: v for k, v in j["over"].items() if k not in ("policy_args", "oof")}
    a = _args(over)
    a.policy_args = j["over"].get("policy_args")
    t0 = time.time()
    sim = simcli.build(a, policy=j["policy"], users=j["users"], seed=j["seed"], reserve=j["reserve"],
                       gate_mode=j["gate"])
    s = summarize(sim.run())
    s.pop("per_user", None)
    row = {"exp": j["exp"], "label": j["label"], "policy": j["policy"], "users": j["users"], "seed": j["seed"],
           "oof": oof,
           "gate": j["gate"] if j["gate"] != "native" else f"native:{sim.policy.gate.name}",
           "reserve_cfg": j["reserve"], "predictor_cfg": a.predictor, "workload": a.workload,
           "gpus": a.gpus, "hosts": a.hosts, "sim_s": round(time.time() - t0, 2)}
    row.update({k: v for k, v in s.items() if k not in row})
    return row


def _key(row: dict) -> tuple:
    return (row["label"], row["policy"], row["users"], row["gate"], row["reserve_cfg"], row["predictor_cfg"],
            row["workload"], row["gpus"])


def aggregate(rows: list) -> list:
    groups: dict = {}
    for r in rows:
        groups.setdefault(_key(r), []).append(r)
    out = []
    for k, rs in groups.items():
        agg = {f: rs[0][f] for f in ("exp", "label", "policy", "users", "gate", "reserve_cfg", "predictor_cfg",
                                      "workload", "gpus", "hosts")}
        agg["n_seeds"] = len(rs)
        for f, v in rs[0].items():
            if f in agg or f in ("seed",) or isinstance(v, (str, bool)) and f != "prefetch":
                continue
            vals = [r[f] for r in rs if isinstance(r.get(f), (int, float)) and not isinstance(r.get(f), bool)]
            if not vals:
                continue
            m = sum(vals) / len(vals)
            agg[f] = m
            if f in CI_KEYS and len(vals) > 1:
                sd = math.sqrt(sum((x - m) ** 2 for x in vals) / (len(vals) - 1))
                agg[f + "_ci"] = T95.get(len(vals) - 1, 1.96) * sd / math.sqrt(len(vals))
        out.append(agg)
    return out


def write_csv(path: str, rows: list) -> None:
    keys: list = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiments", nargs="*")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--procs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--duration", type=float, default=None, help="override simulated seconds (quick runs)")
    ap.add_argument("--reaggregate", action="store_true",
                    help="rebuild results/<exp>.csv from results/raw/<exp>.csv without re-running")
    args = ap.parse_args(argv)
    if args.reaggregate:
        for name in args.experiments or list(EXPERIMENTS):
            raw = os.path.join(ROOT, "results", "raw", f"{name}.csv")
            if not os.path.exists(raw):
                continue
            with open(raw) as fh:
                rows = list(csv.DictReader(fh))
            for r in rows:
                for k, v in list(r.items()):
                    if k in ("label", "policy", "gate", "predictor_cfg", "workload", "exp", "oof", "policy_args"):
                        continue
                    try:
                        r[k] = float(v) if v not in ("", None) else None
                    except ValueError:
                        pass
                for k in ("users", "gpus", "hosts", "reserve_cfg", "seed"):
                    if isinstance(r.get(k), float):
                        r[k] = int(r[k])
            write_csv(os.path.join(ROOT, "results", f"{name}.csv"), aggregate(rows))
            print(f"re-aggregated {name} ({len(rows)} rows)")
        return 0
    if args.list:
        for name, fn in EXPERIMENTS.items():
            print(f"{name:20s} {len(fn()):5d} jobs  {(fn.__doc__ or '').strip().splitlines()[0] if fn.__doc__ else ''}")
        return 0
    names = args.experiments or [n for n in EXPERIMENTS if not n.startswith("tune_")]
    os.makedirs(os.path.join(ROOT, "results", "raw"), exist_ok=True)
    for name in names:
        jobs = EXPERIMENTS[name]()
        if args.duration:
            for j in jobs:
                j["over"]["duration"] = args.duration
        t0 = time.time()
        rows = []
        with mp.get_context("spawn").Pool(args.procs) as pool:
            for i, row in enumerate(pool.imap_unordered(run_job, jobs, chunksize=2), 1):
                rows.append(row)
                if i % 50 == 0 or i == len(jobs):
                    print(f"  {name}: {i}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
        rows.sort(key=lambda r: (_key(r), r["seed"]))
        write_csv(os.path.join(ROOT, "results", "raw", f"{name}.csv"), rows)
        agg = aggregate(rows)
        write_csv(os.path.join(ROOT, "results", f"{name}.csv"), agg)
        print(f"{name}: {len(jobs)} runs in {time.time() - t0:.0f}s -> results/{name}.csv", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
