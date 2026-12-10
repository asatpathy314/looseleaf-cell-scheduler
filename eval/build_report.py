"""Build report/REPORT.md from report/REPORT.template.md.

Every ``{{TABLE:name}}`` placeholder in the template is replaced by a
Markdown table computed from results/*.csv and data/*.json, so the tables
(the table twin of each figure) always match the data. Unknown or
unavailable tables render as a short italic note instead of failing.

    python eval/build_report.py
"""
from __future__ import annotations

import csv
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")


def read(name: str):
    path = os.path.join(RES, name)
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k, v in list(r.items()):
            try:
                r[k] = float(v) if v not in ("", None) else None
            except (TypeError, ValueError):
                pass
    return rows


def fmt(v, nd=2):
    if v is None:
        return "–"
    if isinstance(v, str):
        return v
    if abs(v) >= 100:
        return f"{v:,.0f}"
    if abs(v) >= 10:
        return f"{v:.1f}"
    return f"{v:.{nd}f}"


def pm(r, k, nd=2):
    if r is None or r.get(k) is None:
        return "–"
    ci = r.get(k + "_ci")
    return fmt(r[k], nd) + (f" ± {fmt(ci, nd)}" if ci else "")


def k95(r):
    """The p95 start-latency column: over all runs (censored) when present."""
    return "start_p95_all" if r is not None and r.get("start_p95_all") is not None else "start_p95"


def md(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] * len(head)) + "|"]
    for row in rows:
        out.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(out)


def one(rows, **kw):
    for r in rows:
        if all(r.get(k) == v for k, v in kw.items()):
            return r
    return None


POL = ["default", "fifo", "sjf", "fair", "priority", "aware_v1", "aware"]
PRED_NAME = {"oracle": "oracle (true runtime)", "hybrid": "hybrid", "hint": "hint (history + loop steps)",
             "ewma": "history only (EWMA)", "learned": "learned model only", "class": "static-class prior",
             "session_mean": "session mean", "constant": "constant"}
DIAG_NAME = {"sjf": "SJF", "v1": "v1", "v1 w_cost=0": "v1 without cost term", "v1 w_fair=0": "v1 without fairness term",
             "v1 w_age=0": "v1 without aging term", "v1 cost=0,fair=0": "v1 without cost and fairness terms",
             "v2": "v2"}
E9_METRIC = {"start_p50": "median start", "start_p95": "p95 start", "queue_delay_mean": "mean queueing delay",
             "throughput_per_min": "throughput", "work_util": "useful GPU utilization", "warm_hit_rate": "warm-hit rate",
             "evictions_per_h": "evictions per hour"}
PNAME = {"default": "today", "fifo": "FIFO", "sjf": "SJF", "fair": "fair", "priority": "priority",
         "aware_v1": "aware v1", "aware": "aware v2"}


# ----------------------------------------------------------------------
def t_calibration():
    c = json.load(open(os.path.join(ROOT, "data", "calibration.json")))
    m = c["measured"]
    r = m["restore"]
    rows = [
        ["cold `import torch` (fresh interpreter)", f"{m['import']['median_s']:.2f} s",
         "import-cache miss on a cold start (testbed; the simulations use 3.9 s, §5.2)"],
        ["CUDA context creation", f"{m['cuda_init']['median_s'] * 1e3:.0f} ms, {m['cuda_init']['context_with_cublas_mb']:.0f} MB",
         "worker spawn = this + 0.05 s fork and app init (assumed)"],
        ["restore, pinned host → GPU", f"{r['pinned']['bw_Bps'] / 1e9:.1f} GB/s", "restore from LooseLeaf's pinned arena (E7)"],
        ["restore, pageable host → GPU", f"{r['pageable']['bw_Bps'] / 1e9:.1f} GB/s", "–"],
        ["restore, `torch.load` from page cache → GPU", f"{r['file']['bw_Bps'] / 1e9:.2f} GB/s", "local restore bandwidth (default)"],
        ["checkpoint, `torch.save` GPU → page cache", f"{r['save']['bw_Bps'] / 1e9:.2f} GB/s", "not modelled"],
        ["evict (drop state, free cached memory)", f"{m['evict']['median_s'] * 1e3:.0f} ms", "eviction = this + 10 ms RPC (assumed)"],
        ["slot reset for a new session", f"{m['reset']['median_s'] * 1e3:.0f} ms", "testbed worker assignment"],
        ["GPU time-sharing throughput s(2), s(3), s(4)", ", ".join(f"{x:.2f}" for x in c["gpu_share_speedup"][1:]),
         "processor sharing when slots share a GPU"],
    ]
    return md(["measurement", "value", "used for"], rows)


def t_predictor():
    ev = read("predictor_eval.csv")
    if not ev:
        return None
    names = {"mlp": "MLP + iteration offset (deployed)", "mlp_plain": "MLP, plain", "gbm": "gradient boosting (CPU)",
             "loglinear": "log-linear (iters, batch, bytes)", "class": "static-class mean", "global": "global mean"}
    rows = []
    for m in ("mlp", "mlp_plain", "gbm", "loglinear", "class", "global"):
        row = [names[m]]
        for p in ("random", "template", "family"):
            r = one(ev, protocol=p, model=m, fold="all")
            row.append(f"{r['log_mae']:.2f} / {r['within_2x']:.2f} / {r['spearman']:.2f}" if r else "–")
        rows.append(row)
    return md(["model", "random 5-fold", "unseen template", "unseen family"], rows)


def t_hint():
    h = read("predictor_hint.csv")
    if not h:
        return None
    rule_name = {"default(1,0.5)": "default (exponents 1, 0.5)", "fitted": "least-squares fit",
                 "no_rescale": "no rescaling (last runtime)"}
    rows = [[rule_name.get(r["rule"], r["rule"]), fmt(r["iter_exp"]), fmt(r["batch_exp"]), f"{r['log_mae']:.2f}", f"{r['within_2x']:.2f}",
             f"{r['spearman']:.2f}", int(r["n"])] for r in h]
    return md(["rule", "iteration exponent", "batch exponent", "log-MAE", "within 2×", "Spearman", "pairs"], rows)


def t_load(label, users, metric="start_p95"):
    rows = read("e1_load.csv") if label != "synthetic" else read("e1s_load_synthetic.csv")
    if not rows:
        return None
    out = []
    for u in users:
        out.append([int(u)] + [pm(one(rows, label=label, policy=p, users=float(u)), metric) for p in POL])
    return md(["users"] + [PNAME[p] for p in POL], out)


def t_e1_starve(label="4gpu", users=(32, 48, 64)):
    rows = read("e1_load.csv")
    if not rows:
        return None
    out = []
    for u in users:
        for p in POL:
            r = one(rows, label=label, policy=p, users=float(u))
            if r is None:
                continue
            out.append([int(u), PNAME[p], pm(r, "start_p95"), pm(r, "start_p95_all"), fmt(r.get("wait_max_all"), 0),
                        fmt(r.get("runs_unstarted"), 1), fmt(r.get("runs_failed"), 0),
                        f"{r['fairness_jain_share']:.3f}", f"{r['throughput_per_min']:.1f}"])
    return md(["users", "policy", "p95, completed runs (s)", "p95, all runs (s)", "longest wait (s)",
               "never started", "abandoned", "Jain", "cells/min"], out)


PAIRED_LOADS = (("4gpu", (8, 16, 24, 32, 40, 48)), ("8gpu", (16, 32, 48, 64, 80)))
PAIRED_REFS = ("default", "fifo", "sjf", "aware_v1")


def _paired_rows():
    """Per-seed paired differences (%) of aware v2's p95 (all runs) against
    each baseline, as {(label, users, ref): (mean, ci95)}.

    Computed from results/raw/e1_load.csv when present and cached in the
    committed results/e1_paired.csv, which is read when raw/ is absent
    (raw/ is git-ignored)."""
    import math
    raw = os.path.join(RES, "raw", "e1_load.csv")
    cache = os.path.join(RES, "e1_paired.csv")
    out = {}
    if os.path.exists(raw):
        rows = list(csv.DictReader(open(raw)))
        t95 = {2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}

        def get(label, pol, u):
            return {int(float(r["seed"])): float(r["start_p95_all"]) for r in rows
                    if r["label"] == label and r["policy"] == pol and int(float(r["users"])) == u}
        for label, loads in PAIRED_LOADS:
            for u in loads:
                a = get(label, "aware", u)
                for ref in PAIRED_REFS:
                    b = get(label, ref, u)
                    d = [100 * (a[k] - b[k]) / b[k] for k in a if k in b and b[k] > 0]
                    if len(d) < 2:
                        continue
                    m = sum(d) / len(d)
                    sd = math.sqrt(sum((x - m) ** 2 for x in d) / (len(d) - 1))
                    out[(label, u, ref)] = (m, t95.get(len(d) - 1, 2.0) * sd / math.sqrt(len(d)))
        # cache only a complete table, so a raw file still being written (or
        # a partial rerun) cannot overwrite the committed copy
        if len(out) == sum(len(loads) for _, loads in PAIRED_LOADS) * len(PAIRED_REFS):
            with open(cache, "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["label", "users", "baseline", "pct_change_mean", "pct_change_ci95"])
                for (label, u, ref), (m, ci) in out.items():
                    w.writerow([label, u, ref, f"{m:.6g}", f"{ci:.6g}"])
    if not out and os.path.exists(cache):
        for r in csv.DictReader(open(cache)):
            out[(r["label"], int(r["users"]), r["baseline"])] = (float(r["pct_change_mean"]),
                                                                 float(r["pct_change_ci95"]))
    return out


def t_paired():
    """Per-seed paired differences of aware v2's p95 (all runs) against
    baselines: every configuration shares its seeds (identical users)."""
    res = _paired_rows()
    if not res:
        return None
    out = []
    for label, loads in PAIRED_LOADS:
        for u in loads:
            line = [label.replace("gpu", " GPUs"), u]
            for ref in PAIRED_REFS:
                if (label, u, ref) not in res:
                    line.append("–")
                    continue
                m, ci = res[(label, u, ref)]
                sig = "**" if abs(m) > ci else ""
                line.append(f"{sig}{m:+.0f}% ± {ci:.0f}{sig}")
            out.append(line)
    return md(["pool", "users", "vs today", "vs FIFO", "vs SJF", "vs aware v1"], out)


def t_e1_util():
    rows = read("e1_load.csv")
    if not rows:
        return None
    out = []
    for u in (16, 32, 48, 64):
        line = [int(u)]
        for p in POL:
            r = one(rows, label="4gpu", policy=p, users=float(u))
            line.append("–" if r is None else f"{r['gpu_util']:.2f} / {r['warm_hit_rate']:.2f} / {fmt(r['evictions'] / 4, 0)}")
        out.append(line)
    return md(["users"] + [PNAME[p] for p in POL], out)


def t_gates():
    rows = read("e4_gates.csv")
    if not rows:
        return None
    out = []
    for label, users in (("corpus", (8, 16, 24, 32, 40, 48, 56, 64)), ("corpus+spec", (16, 32, 48)),
                         ("synthetic", (4, 8, 12, 16, 20, 24))):
        for u in users:
            line = [label, int(u)]
            for g in ("off", "always", "selective"):
                r = one(rows, label=label, gate=g, users=float(u))
                line.append(pm(r, k95(r)))
            r_a, r_s = one(rows, label=label, gate="always", users=float(u)), one(rows, label=label, gate="selective",
                                                                                   users=float(u))
            line.append("–" if not (r_a and r_s) else f"{r_a['prefetch_hit_rate']:.2f} → {r_s['prefetch_hit_rate']:.2f}")
            out.append(line)
    return md(["workload", "users", "off", "always", "selective", "prefetch-hit always → selective"], out)


def t_gate_ablation():
    rows = read("e4_gates.csv")
    if not rows:
        return None
    out = []
    for u in (32.0, 48.0):
        for lab, gate, name in (("corpus+spec", "always", "always"), ("corpus+spec", "selective", "selective (all rules)"),
                                ("sel-no-queue-rule", "selective", "− empty-queue rule"),
                                ("sel-no-busy-rule", "selective", "− busy-share rule"),
                                ("sel-no-usefulness", "selective", "− usefulness rule"),
                                ("sel-allow-reserved", "selective", "− protect-reserved rule"),
                                ("corpus+spec", "off", "off")):
            r = one(rows, label=lab, gate=gate, users=u)
            if r:
                out.append([int(u), name, pm(r, k95(r)), pm(r, "start_p50"), fmt(r["evictions"], 0),
                            f"{r['prefetch_hit_rate']:.2f}"])
    return md(["users", "gate", "p95 start (s)", "p50 start (s)", "evictions", "prefetch-hit"], out)


def t_pred_sim():
    rows = read("e6_pred.csv")
    if not rows:
        return None
    out = []
    order = ("oracle", "hybrid", "hint", "ewma", "learned", "class", "session_mean", "constant")
    for pred in order:
        line = [PRED_NAME[pred]]
        for pe in (0.0, 0.3, 0.6):
            r = one(rows, policy="sjf", users=40.0, label=f"p_edit={pe}", predictor_cfg=pred)
            line.append(pm(r, k95(r)))
        r = one(rows, policy="sjf", users=40.0, label="p_edit=0.3", predictor_cfg=pred)
        line.append("–" if r is None or r.get("pred_log_mae") is None else
                    f"{r['pred_log_mae']:.2f} / {fmt(r.get('pred_spearman'))}")
        out.append(line)
    return md(["predictor", "p95, no edits", "p95, 30% edited", "p95, 60% edited", "log-MAE / Spearman (30%)"], out)


def t_pred_oof():
    rows = read("e6_pred.csv")
    if not rows:
        return None
    out = []
    for pred in ("learned", "hybrid"):
        line = [PRED_NAME[pred]]
        for lab in ("p_edit=0.3,oof=insample", "p_edit=0.3", "p_edit=0.3,oof=family"):
            r = one(rows, policy="sjf", users=40.0, label=lab, predictor_cfg=pred)
            line.append(pm(r, k95(r)) + ("" if r is None or r.get("pred_log_mae") is None
                                              else f" (err {r['pred_log_mae']:.2f})"))
        out.append(line)
    return md(["predictor", "in-sample model", "unseen template (default)", "unseen family"], out)


def t_reserve():
    rows = read("e5_reserve.csv")
    if not rows:
        return None
    out = []
    for p in ("fifo", "sjf", "aware"):
        for k in (0, 1, 2):
            r = one(rows, policy=p, users=40.0, label=f"interactive={k}")
            if r:
                out.append([PNAME[p], k, pm(r, "start_p95_inference"), pm(r, "start_p95_training"), pm(r, "start_p95"),
                            f"{r['gpu_util']:.3f}", f"{r['throughput_per_min']:.1f}"])
    return md(["policy", "reserve k", "p95 inference (s)", "p95 training (s)", "p95 all (s)", "GPU util", "cells/min"], out)


def t_prefetch_reserve():
    rows = read("e5_reserve.csv")
    if not rows:
        return None
    out = []
    for p in ("fifo", "sjf", "aware"):
        line = [PNAME[p]]
        for lab in ("interactive=0", "prefetch_reserve=1", "prefetch_reserve=2"):
            r = one(rows, policy=p, users=24.0, label=lab)
            line.append(pm(r, k95(r)))
        out.append(line)
    return md(["policy (24 users)", "no reserve", "prefetch reserve 1", "prefetch reserve 2"], out)


def t_consol(user_loads=(32.0, 48.0)):
    rows = read("e11_consol.csv")
    if not rows:
        return None
    out = []
    for users in user_loads:
        for p in ("fifo", "sjf", "aware"):
            for k in (1, 2, 3, 4):
                r = one(rows, policy=p, users=users, label=f"slots/gpu={k}")
                if r:
                    out.append([int(users), PNAME[p], k, pm(r, k95(r)), pm(r, "start_p50"), f"{r['warm_hit_rate']:.2f}",
                                f"{r['gpu_util']:.2f}", fmt(r["evictions"], 0)])
    return md(["users", "policy", "slots / GPU", "p95 start (s)", "p50 start (s)", "warm-hit", "GPU util",
               "evictions"], out)


def t_fair():
    rows = read("e8_fair.csv")
    if not rows:
        return None
    out = []
    for u in (32.0, 48.0):
        for r in rows:
            if r["users"] == u:
                name = PNAME.get(r["policy"], r["policy"]) + ("" if "hl=" not in r["label"] else
                                                               f", half-life {r['label'].split('hl=')[1]} s")
                out.append([int(u), name, f"{r['fairness_jain_share']:.3f}", f"{r['fairness_jain_slowdown']:.3f}",
                            pm(r, k95(r)), pm(r, "start_p95_training")])
    return md(["users", "policy", "Jain (service/demand)", "Jain (1/slowdown)", "p95 start (s)",
               "p95 training (s)"], out)


def t_spec():
    rows = read("e3_spec.csv")
    if not rows:
        return None
    labels = [("spec0x6", "none"), ("spec1x6", "1 × 6/min"), ("spec1x15", "1 × 15/min"), ("spec1x30", "1 × 30/min"),
              ("spec2x15", "2 × 15/min"), ("spec2x30", "2 × 30/min")]
    out = []
    for lab, name in labels:
        line = [name]
        for p in ("fifo", "sjf", "aware_v1", "aware"):
            r = [x for x in rows if x["label"] == lab and x["policy"] == p and str(x["gate"]).startswith("native")]
            line.append("–" if not r else f"{fmt(r[0][k95(r[0])])} ({fmt(r[0]['evictions'], 0)})")
        r = one(rows, label=lab, policy="sjf", gate="selective")
        line.append("–" if not r else f"{fmt(r[k95(r)])} ({fmt(r['evictions'], 0)})")
        out.append(line)
    return md(["speculation", "FIFO", "SJF", "aware v1", "aware v2", "SJF + selective"], out)


def t_mix():
    rows = read("e2_mix.csv")
    if not rows:
        return None
    out = []
    for pt in (0.0, 0.15, 0.3, 0.5, 0.7):
        out.append([pt] + [pm(one(rows, policy=p, label=f"ptrain={pt}"), k95(one(rows, policy=p, label=f"ptrain={pt}"))) for p in ("fifo", "sjf", "fair", "aware")])
    return md(["training share", "FIFO", "SJF", "fair", "aware v2"], out)


def t_sens():
    rows = read("e7_sens.csv")
    if not rows:
        return None
    out = []
    for lab in ("cost=placeholder", "cost=calibrated", "cost=pinned", "bw=0.25", "bw=1.0", "bw=4.0", "bw=8.0",
                "spawn=0.1", "spawn=1.0", "spawn=3.0"):
        k, v = lab.split("=")
        name = {"cost": f"{v} costs", "bw": f"restore {v} GB/s", "spawn": f"spawn {v} s"}[k]
        out.append([name] + [pm(one(rows, policy=p, label=lab), k95(one(rows, policy=p, label=lab))) for p in ("fifo", "sjf", "aware")])
    return md(["setting (40 users)", "FIFO", "SJF", "aware v2"], out)


def t_diag():
    rows = read("diag_aware_v1.csv")
    if not rows:
        return None
    out = []
    for setting in ("synthetic+spec", "corpus+spec"):
        rs = sorted((r for r in rows if r["label"].startswith(setting + "|")), key=lambda r: r[k95(r)])
        for r in rs:
            out.append([setting, DIAG_NAME.get(r["label"].split("|", 1)[1], r["label"].split("|", 1)[1]),
                        pm(r, k95(r)), fmt(r["start_p99"]),
                        fmt(r["start_max"], 0), fmt(r["evictions"], 0)])
    return md(["setting", "variant", "p95 start (s)", "p99 (s)", "longest wait (s)", "evictions"], out)


def _tune_rows(name):
    """Mean of each tuning configuration over all its loads and seeds.

    Reads the per-seed rows in results/raw/ when present (git-ignored);
    otherwise the committed per-load means in results/<name>.csv, weighted
    by their seed count, which gives the same mean."""
    path = os.path.join(RES, "raw", f"{name}.csv")
    if os.path.exists(path):
        rows = list(csv.DictReader(open(path)))
        weight = lambda r: 1.0  # noqa: E731
    else:
        path = os.path.join(RES, f"{name}.csv")
        if not os.path.exists(path):
            return None
        rows = list(csv.DictReader(open(path)))
        weight = lambda r: float(r["n_seeds"])  # noqa: E731
    agg = {}
    for r in rows:
        agg.setdefault((r["policy"], r["label"], r["gate"]), []).append(r)
    res = []
    for (pol, lab, gate), rs in agg.items():
        total = sum(weight(x) for x in rs)
        m = lambda k: sum(weight(x) * float(x[k]) for x in rs if x.get(k) not in (None, "")) / total  # noqa: E731
        res.append({"p95": m("start_p95_all"), "p99": m("start_p99_all"), "max": m("wait_max_all"),
                    "inf": m("start_p95_inference"), "jain": m("fairness_jain_share"), "pol": pol, "gate": gate,
                    "lab": lab})
    return res


def _cfg_text(lab):
    if lab == "ref":
        return "–"
    g = json.loads(lab)
    if g.get("age_mode") == "hrrn":
        guard = "HRRN"
    elif g.get("age_factor") is None:
        guard = "no aging"
    elif g.get("age_factor") == 0.0:
        guard = f"cap {g.get('age_floor_s', 30):.0f} s"
    else:
        guard = f"aging x{g['age_factor']:g}"
    size = "exact SJF" if g.get("bucket_base", 2.0) <= 1.0 else "x2 buckets"
    return f"{guard}; {size}; cost {'on' if g.get('w_cost') else 'off'}; fair {'on' if g.get('fair_tiebreak') else 'off'}"


def t_tune():
    res = _tune_rows("tune_aware")
    if not res:
        return None
    res.sort(key=lambda d: d["p95"])
    front, best = [], float("inf")
    for d in res:
        if d["max"] < best:
            front.append(d)
            best = d["max"]
    default = None
    for d in res:
        if d["pol"] == "aware" and d["gate"] == "selective" and d["lab"] != "ref":
            g = json.loads(d["lab"])
            if (g.get("age_mode") == "threshold" and g.get("age_factor") == 8.0 and g.get("bucket_base") == 2.0
                    and g.get("fair_tiebreak") and g.get("w_cost") == 1.0):
                default = d
    if default is not None and default not in front:
        front.append(default)
    for d in res:
        if d["pol"] != "aware" and d not in front:
            front.append(d)
    out = [[PNAME.get(d["pol"], d["pol"]) + (" **(default)**" if d is default else ""),
            d["gate"].replace("native:", ""), _cfg_text(d["lab"]), fmt(d["p95"]), fmt(d["p99"]), fmt(d["max"], 0),
            fmt(d["inf"])] for d in front]
    return md(["policy", "gate", "configuration", "p95, all runs (s)", "p99 (s)", "longest wait (s)",
               "p95 inference (s)"], out)


def t_cap():
    res = _tune_rows("tune_cap")
    if not res:
        return None
    res.sort(key=lambda d: (_cfg_text(d["lab"]), d["gate"]))
    # HRRN ran in tune_aware on the same validation seeds and loads; show its
    # cost-aware variant (the fair tie-break does not change HRRN's order).
    for d in sorted(_tune_rows("tune_aware") or [], key=lambda d: d["gate"]):
        if d["lab"] != "ref":
            g = json.loads(d["lab"])
            if g.get("age_mode") == "hrrn" and g.get("w_cost") and g.get("fair_tiebreak"):
                res.append(d)
    out = [[_cfg_text(d["lab"]).split(";")[0], d["gate"], fmt(d["p95"]), fmt(d["p99"]), fmt(d["max"], 0),
            fmt(d["inf"])] for d in res]
    return md(["starvation guard", "gate", "p95, all runs (s)", "p99 (s)", "longest wait (s)", "p95 inference (s)"],
              out)


def t_fairtune():
    res = _tune_rows("tune_fair")
    if not res:
        return None
    out = [[_cfg_text(d["lab"]), fmt(d["p95"]), fmt(d["p99"]), fmt(d["inf"]), f"{d['jain']:.3f}"] for d in res]
    return md(["configuration (a quarter of users training-heavy)", "p95, all runs (s)", "p99 (s)",
               "p95 inference (s)", "Jain"], out)


def t_e9():
    rows = read("e9_validation.csv")
    if not rows:
        return None
    runs = sorted({r["run"] for r in rows})
    out = []
    # prefetch_hit_rate equals warm_hit_rate in every testbed and simulator run
    # here, so only warm_hit_rate is listed (the report says so).
    for m in ("start_p50", "start_p95", "queue_delay_mean", "throughput_per_min", "work_util", "warm_hit_rate",
              "evictions_per_h"):
        for u in runs:
            r = one(rows, run=u, metric=m)
            if r is None:
                continue
            sim = fmt(r["sim_mean"]) + (f" ± {fmt(r['sim_ci'])}" if r.get("sim_ci") else "")
            rel = r.get("rel_err_same_seed")
            pol, users = u.replace("_native", "").replace("_k3_s0", "").split("_u")
            out.append([E9_METRIC[m], f"{PNAME.get(pol, pol)}, {users} users", fmt(r["testbed"]),
                        fmt(r["sim_same_seed"]), sim,
                        "–" if rel is None else f"{100 * rel:+.0f}%"])
    return md(["metric", "run", "testbed", "sim (same seed)", "sim (5 seeds)", "sim vs testbed"], out)


def t_testbed():
    rows = read("testbed_runs.csv")
    if not rows:
        return None
    out = []
    for r in rows:
        if str(r["name"]).startswith("quick_"):
            continue
        out.append([PNAME.get(r["policy"], r["policy"]), int(r["users"]), int(r["runs_done"]), fmt(r["start_p50"]),
                    fmt(r["start_p95"]),
                    fmt(r["start_p99"]), f"{r['warm_hit_rate']:.2f}", fmt(r["evictions"], 0),
                    f"{100 * (r['nvml_gpu_util_mean'] or 0):.0f}%", f"{r['gpu_util']:.2f}",
                    fmt(r["exec_stretch_total"]), int(r["errors"] or 0)])
    return md(["policy", "users", "cells", "p50 (s)", "p95 (s)", "p99 (s)", "warm-hit", "evictions", "NVML util",
               "useful util", "cell slowdown", "errors"], out)


def t_e10():
    rows = read("e10_backend.csv")
    if not rows:
        return None
    out = []
    for p in ("default", "fifo", "sjf"):
        rs = [r for r in rows if r["policy"] == p]
        mean = lambda k: sum(r[k] for r in rs if r[k] is not None) / max(1, sum(1 for r in rs if r[k] is not None))  # noqa: E731
        out.append([PNAME[p], fmt(mean("dispatch_errors_seen"), 0), int(sum(r["gave_up"] for r in rs)),
                    fmt(mean("wait_mean_s")), fmt(mean("wait_p95_s")), fmt(mean("short_wait_mean_s")),
                    int(max(r["max_devices_held"] for r in rs))])
    return md(["policy", "dispatch errors per burst", "runs abandoned (3 bursts)", "mean wait (s)", "p95 wait (s)",
               "short-cell wait (s)", "max devices held (cap 2)"], out)


FAMILY_NAME = {"mlp_train": "MLP training", "cnn_train": "CNN training", "transformer_train": "transformer training",
               "rnn_train": "RNN training", "helper_train": "training via helper functions", "inference": "inference",
               "lm_generate": "language-model generation", "eval_metrics": "evaluation metrics", "kmeans": "k-means",
               "matmul": "matrix multiplication", "linalg": "linear algebra", "preprocess": "preprocessing"}


def t_corpus():
    path = os.path.join(ROOT, "data", "cells.jsonl")
    recs = [json.loads(ln) for ln in open(path) if ln.strip()]
    fams = {}
    for r in recs:
        fams.setdefault(r["family"], []).append(r)
    out = []
    for f, rs in fams.items():
        ex = sorted(x["exec_s"] for x in rs)
        out.append([FAMILY_NAME.get(f, f), len(rs), rs[0]["cls"], f"{ex[0]:.3f}–{ex[-1]:.1f}", f"{ex[len(ex) // 2]:.2f}",
                    f"{max(x['peak_mb'] for x in rs):.0f}"])
    return md(["family", "cells", "static class", "runtime range (s)", "median (s)", "peak memory (MB)"], out)


# ----------------------------------------------------------------------
# E12: JuNE-timed workload (real notebook rhythm), the Paperweight gate,
# and the A100 check. Paired ratios come from results/e12_paired.csv
# (eval/e12_report.py); each is the mean over seeds of arm / baseline on
# the same seed, with a 95% CI half-width.
E12_POL = {"default": "today", "fifo": "FIFO", "aware": "aware v2"}


def _rel(r):
    """A paired ratio as a percent change; bold when the 95% CI excludes 0."""
    if r is None or r.get("ratio_mean") is None:
        return "–"
    m = (r["ratio_mean"] - 1) * 100
    ci = r.get("ratio_ci95")
    s = f"{m:+.0f}%" + (f" ± {ci * 100:.0f}" if ci is not None else "")
    return f"**{s}**" if ci is not None and abs(m) > ci * 100 else s


def _pct(new, old):
    return "–" if new is None or not old else f"{100 * (new - old) / old:+.0f}%"


def t_june_stats():
    path = os.path.join(RES, "june_stats.json")
    if not os.path.exists(path):
        return None
    d = json.load(open(path))
    p = d["p_runs_again_within"]
    out = []
    for k in ("idle_0s", "idle_2s", "idle_10s", "idle_30s", "idle_60s"):
        if k in p:
            # eval/june_analyze.py conditions on gaps strictly longer than t
            out.append([f"> {k.split('_')[1].replace('s', ' s')}", f"{100 * p[k]['10s']:.0f}%",
                        f"{100 * p[k]['60s']:.0f}%", f"{100 * p[k]['share_idle_longer']:.0f}%"])
    pre = d.get("p_prefetched_run_within", {})
    if pre:
        out.append(["*a prefetched cell's run arrives*", f"{100 * pre['10s']:.0f}%", f"{100 * pre['60s']:.0f}%", "–"])
    return md(["session idle for", "runs again within 10 s", "within 60 s", "share of idle gaps this long"], out)


def t_e12_gates():
    rows = read("e12_paired.csv")
    if not rows:
        return None
    out = []
    for pol in ("default", "fifo", "aware"):
        for u in (6, 8, 12, 16, 24, 32):
            line = [E12_POL[pol], u]
            for metric in ("start_mean", "evictions"):
                for arm in ("off", "selective", "paperweight 30s"):
                    line.append(_rel(one(rows, exp="e12_june_gates", setting="base", policy=pol, users=float(u),
                                         arm=arm, baseline="always", metric=metric)))
            out.append(line)
    return md(["queue", "sessions", "mean start: off", "selective", "Paperweight", "evictions: off", "selective",
               "Paperweight"], out)


def t_e12_threshold():
    rows = read("e12_paired.csv")
    if not rows:
        return None
    cols = [(p, u) for p in ("default", "fifo", "aware") for u in (12, 24)]
    out = []
    for arm in ("paperweight 0s", "paperweight 10s", "paperweight 30s", "paperweight 60s", "paperweight 120s"):
        out.append([arm.replace("paperweight ", "")] + [
            _rel(one(rows, exp="e12_june_gates", setting="base", policy=p, users=float(u), arm=arm,
                     baseline="always", metric="start_mean")) for p, u in cols])
    return md(["idle threshold"] + [f"{E12_POL[p]}, {u}" for p, u in cols], out)


def t_e12_load(metric="start_mean"):
    rows, absr = read("e12_paired.csv"), read("e12_june_load.csv")
    if not rows or not absr:
        return None
    arms = (("fifo", "native", "FIFO"), ("sjf", "native", "SJF"), ("fair", "native", "fair"),
            ("aware", "native", "aware v2"), ("default+paperweight", "paperweight 30s", "today + PW"),
            ("sjf+paperweight", "paperweight 30s", "SJF + PW"), ("aware+paperweight", "paperweight 30s", "aware v2 + PW"))
    out = []
    for u in (8, 12, 16, 20, 24, 28, 32):
        base = one(absr, policy="default", label="native", users=float(u))
        line = [u, fmt(base[metric]) if base else "–"]
        for pol, arm, _ in arms:
            line.append(_rel(one(rows, exp="e12_june_load", setting="base", policy=pol, users=float(u), arm=arm,
                                 baseline="default", metric=metric)))
        out.append(line)
    unit = "mean" if metric == "start_mean" else "p95"
    return md(["sessions", f"today, {unit} (s)"] + [a[2] for a in arms], out)


def t_e12_vs():
    rows = read("e12_paired.csv")
    if not rows:
        return None
    out = []
    for u in (8, 12, 16, 20, 24, 28, 32):
        line = [u]
        for b in ("fifo", "sjf", "aware"):
            for metric in ("start_mean", "start_p95"):
                line.append(_rel(one(rows, exp="e12_june_load", setting="base", policy="aware+paperweight",
                                     users=float(u), arm="paperweight 30s", baseline=b, metric=metric)))
        out.append(line)
    return md(["sessions", "vs FIFO: mean", "p95", "vs SJF: mean", "p95", "vs aware v2 (selective): mean", "p95"], out)


def t_e12_gate_sens():
    rows = read("e12_paired.csv")
    if not rows:
        return None
    sel = [r for r in rows if r["exp"] == "e12_june_gate_sens" and r["metric"] == "start_mean"]
    settings = []
    for r in sel:
        if r["setting"] not in settings:
            settings.append(r["setting"])
    out = []
    for st in settings:
        for pol in ("fifo", "aware"):
            for u in sorted({r["users"] for r in sel if r["setting"] == st}):
                out.append([st, E12_POL[pol], int(u)] + [
                    _rel(one(sel, setting=st, policy=pol, users=u, arm=a, baseline="always"))
                    for a in ("off", "selective", "paperweight 30s")])
    return md(["setting", "queue", "sessions", "off", "selective", "Paperweight"], out)


def t_e12_hold():
    rows = read("e12_paired.csv")
    if not rows:
        return None
    out = []
    for u in (12, 16, 24):
        for arm in ("hold 0.25s", "hold 1s", "hold 2s", "oracle 2s"):
            out.append([u, arm] + [_rel(one(rows, exp="e12_june_hold", setting="base", policy="aware",
                                            users=float(u), arm=arm, baseline="off", metric=m))
                                   for m in ("burst_delay_mean", "other_start_mean", "start_mean")])
    return md(["sessions", "hold", "run-through delay", "everyone else's mean start", "mean start, all runs"], out)


A100_NAME = {"always": "always", "paperweight": "Paperweight"}


def t_a100():
    rows = read("e12_gpu_a100.csv")
    if not rows:
        return None
    out = []
    for seed in (0.0, 1.0):
        for pol in ("default", "aware"):
            for gate in ("always", "paperweight"):
                r = one(rows, policy=pol, gate=gate, seed=seed)
                if r is None:
                    continue
                out.append([int(seed), E12_POL[pol], A100_NAME[gate], int(r["runs_done"]),
                            f"{r['throughput_per_min']:.1f}", fmt(r["start_mean"]), fmt(r["start_p95"]),
                            fmt(r["evictions"], 0), f"{r['warm_hit_rate']:.2f}",
                            f"{100 * (r['nvml_gpu_util_mean'] or 0):.0f}%", fmt(r["exec_stretch_total"]),
                            int(r["retries"] or 0), int(r["errors"] or 0)])
    return md(["seed", "queue", "prefetch", "cells", "cells/min", "mean start (s)", "p95 start (s)", "evictions",
               "warm-hit", "NVML util", "speed factor", "retries", "errors"], out)


def t_a100_effect():
    rows = read("e12_gpu_a100.csv")
    if not rows:
        return None
    out = []

    def add(label, seed, a, b):
        if a is None or b is None:
            return
        out.append([label, int(seed), _pct(a["evictions"], b["evictions"]),
                    _pct(a["sim_evictions_per_h"], b["sim_evictions_per_h"]),
                    _pct(a["start_mean"], b["start_mean"]), _pct(a["sim_start_mean"], b["sim_start_mean"])])
    for seed in (0.0, 1.0):
        for pol in ("default", "aware"):
            add(f"Paperweight vs always, {E12_POL[pol]}", seed, one(rows, policy=pol, gate="paperweight", seed=seed),
                one(rows, policy=pol, gate="always", seed=seed))
        add("aware v2 vs today, both always", seed, one(rows, policy="aware", gate="always", seed=seed),
            one(rows, policy="default", gate="always", seed=seed))
        add("aware v2 + Paperweight vs today + always", seed, one(rows, policy="aware", gate="paperweight", seed=seed),
            one(rows, policy="default", gate="always", seed=seed))
    return md(["comparison", "seed", "evictions, A100", "evictions, simulator", "mean start, A100",
               "mean start, simulator"], out)


def t_a100_val():
    rows = read("e9_june_validation.csv")
    if not rows:
        return None
    out = []
    for seed in ("s0", "s1"):
        for pol in ("default", "aware"):
            for gate in ("always", "paperweight"):
                run = f"june_{pol}_{gate}_u24_k4_{seed}"
                line = [seed[1], E12_POL[pol], A100_NAME[gate]]
                for m in ("start_mean", "queue_delay_mean", "throughput_per_min", "evictions_per_h"):
                    r = one(rows, run=run, metric=m)
                    if r is None:
                        line.append("–")
                        continue
                    rel = r.get("rel_err_same_seed")
                    err = "–" if rel is None else f"{100 * rel:+.0f}%"
                    line.append(f"{fmt(r['testbed'])} / {fmt(r['sim_same_seed'])} ({err})" if m == "start_mean"
                                else err)
                out.append(line)
    return md(["seed", "queue", "prefetch", "mean start (s): A100 / sim (error)", "mean queueing delay error",
               "throughput error", "evictions error"], out)


TABLES = {
    "calibration": t_calibration, "predictor": t_predictor, "hint": t_hint, "corpus": t_corpus,
    "e1_4gpu_p95": lambda: t_load("4gpu", (8, 16, 24, 32, 40, 48, 56, 64), "start_p95_all"),
    "e1_4gpu_p95done": lambda: t_load("4gpu", (8, 16, 24, 32, 40, 48, 56, 64)),
    "e1_starve": t_e1_starve,
    "e1_8gpu_starve": lambda: t_e1_starve("8gpu", (48, 80, 112)),
    "e1_4gpu_p95inf": lambda: t_load("4gpu", (8, 16, 24, 32, 40, 48, 56, 64), "start_p95_inference"),
    "e1_4gpu_p50": lambda: t_load("4gpu", (8, 16, 24, 32, 40, 48, 56, 64), "start_p50"),
    "e1_4gpu_util": t_e1_util,
    "paired": t_paired,
    "e1_8gpu_p95": lambda: t_load("8gpu", (16, 32, 48, 64, 80, 96, 112), "start_p95_all"),
    "e1s_p95": lambda: t_load("synthetic", (4, 8, 12, 16, 20, 24), "start_p95_all"),
    "gates": t_gates, "gate_ablation": t_gate_ablation, "pred_sim": t_pred_sim, "pred_oof": t_pred_oof,
    "reserve": t_reserve, "prefetch_reserve": t_prefetch_reserve, "consol": t_consol, "fair": t_fair,
    "spec": t_spec, "mix": t_mix, "sens": t_sens, "diag": t_diag, "tune": t_tune, "cap": t_cap,
    "fairtune": t_fairtune, "e9": t_e9,
    "testbed": t_testbed, "e10": t_e10,
    "consol_32": lambda: t_consol((32.0,)),
    "june_stats": t_june_stats, "e12_gates": t_e12_gates, "e12_threshold": t_e12_threshold,
    "e12_load_mean": t_e12_load, "e12_load_p95": lambda: t_e12_load("start_p95"), "e12_vs": t_e12_vs,
    "e12_gate_sens": t_e12_gate_sens, "e12_hold": t_e12_hold,
    "a100": t_a100, "a100_effect": t_a100_effect, "a100_val": t_a100_val,
}


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(ROOT, "report", "REPORT.md"),
                    help="where to write the report (default: report/REPORT.md)")
    args = ap.parse_args()
    tpl_path = os.path.join(ROOT, "report", "REPORT.template.md")
    out_path = args.out
    tpl = open(tpl_path, encoding="utf-8").read()

    def sub(m):
        name = m.group(1)
        fn = TABLES.get(name)
        try:
            t = fn() if fn else None
        except Exception as exc:                       # noqa: BLE001
            print(f"  table {name}: {exc!r}", file=sys.stderr)
            t = None
        return t if t else f"*(table `{name}` unavailable: run the experiment that produces it)*"
    out = re.sub(r"\{\{TABLE:([a-z0-9_]+)\}\}", sub, tpl)
    open(out_path, "w", encoding="utf-8").write(out)
    left = re.findall(r"\{\{[^}]*\}\}", out)
    print(f"wrote {out_path} ({len(out.splitlines())} lines); unresolved placeholders: {left or 'none'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
