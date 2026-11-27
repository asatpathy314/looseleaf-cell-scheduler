"""Regenerate every report figure from results/*.csv.

    python eval/make_figures.py      -> report/figures/*.png

Figures whose input CSV is missing are skipped with a note. Style:
eval/plotstyle.py (fixed palette order, one color per entity, one axis per
chart, legends for >= 2 series, CI bands = 95% over seeds).
"""
from __future__ import annotations

import csv
import glob
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "eval"))
import plotstyle as ps  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "report", "figures")


def read(name: str):
    path = os.path.join(RES, name)
    if not os.path.exists(path):
        print(f"  (skip: {name} missing)")
        return None
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k, v in list(r.items()):
            try:
                r[k] = float(v) if v not in ("", None) else None
            except ValueError:
                pass
    return rows


def sel(rows, **kw):
    out = []
    for r in rows:
        if all((r.get(k) == v) or (isinstance(v, (list, tuple)) and r.get(k) in v) for k, v in kw.items()):
            out.append(r)
    return out


def K95(rows):
    """Overall p95 column: censored (all runs) when the CSV has it."""
    return "start_p95_all" if rows and any(r.get("start_p95_all") is not None for r in rows) else "start_p95"


def series(rows, x, y):
    rows = sorted((r for r in rows if r.get(y) is not None), key=lambda r: r[x])
    return [r[x] for r in rows], [r[y] for r in rows], [r.get(y + "_ci") or 0.0 for r in rows]


def policy_lines(ax, rows, x, y, policies, logy=False, label_ends=False, band=True):
    for p in policies:
        xs, ys, es = series(sel(rows, policy=p), x, y)
        if xs:
            ps.line(ax, xs, ys, ps.POLICY_COLOR[p], label=ps.POLICY_LABEL[p], err=es if band else None)
    if logy:
        ax.set_yscale("log")


def fig_legend(fig, ax, ncol=4):
    h, lab = ax.get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=ncol, bbox_to_anchor=(0.5, -0.06), frameon=False,
               labelcolor=ps.INK2)


POL7 = ["default", "fifo", "sjf", "fair", "priority", "aware_v1", "aware"]


def f_load(rows, label, fname, ttl):
    rs = sel(rows, label=label)
    if not rs:
        return
    p95 = "start_p95_all" if any(r.get("start_p95_all") is not None for r in rs) else "start_p95"
    wmax = "wait_max_all" if any(r.get("wait_max_all") is not None for r in rs) else "start_max"
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2))
    policy_lines(axes[0], rs, "users", p95, POL7, logy=True)
    ps.title(axes[0], "p95 cell-start latency (s)", "all runs; never-started ones count their wait (log)")
    policy_lines(axes[1], rs, "users", "start_p50", POL7)
    ps.title(axes[1], "median cell-start latency (s)")
    policy_lines(axes[2], rs, "users", wmax, POL7, logy=True, band=False)
    ps.title(axes[2], "longest wait for a GPU (s)", "starvation; log scale")
    policy_lines(axes[3], rs, "users", "gpu_util", POL7)
    ps.title(axes[3], "GPU utilization (useful work)")
    axes[3].set_ylim(0, 1.0)
    for a in axes:
        a.set_xlabel("notebook users")
    fig.suptitle(ttl, x=0.01, ha="left", fontsize=12, color=ps.INK)
    fig.tight_layout()
    fig_legend(fig, axes[0], ncol=7)
    ps.save(fig, os.path.join(FIG, fname))


def f_e1():
    rows = read("e1_load.csv")
    if rows:
        f_load(rows, "4gpu", "e1_load_4gpu.png", "E1. Load sweep, 4 GPUs (corpus workload, calibrated costs)")
        f_load(rows, "8gpu", "e1_load_8gpu.png", "E1. Load sweep, 8 GPUs on 2 hosts")
    rows = read("e1s_load_synthetic.csv")
    if rows:
        f_load(rows, "synthetic", "e1s_load_synthetic.png",
               "E1s. Load sweep in the October deck's setting (synthetic cells, placeholder costs)")


def paired_change(raw, label, gate, ref="off", metric="start_p95_all", min_ref=0.5):
    """Mean per-seed % change of ``gate`` vs ``ref`` (same seeds), with a 95% CI."""
    import math
    t95 = {2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}
    by = {}
    for r in raw:
        if r["label"] == label and r.get(metric) is not None:
            by.setdefault((r["gate"], r["users"]), {})[r["seed"]] = r[metric]
    xs, ys, es = [], [], []
    for (g, u), vals in sorted(by.items(), key=lambda kv: kv[0][1]):
        if g != gate:
            continue
        base = by.get((ref, u), {})
        d = [100 * (vals[k] - base[k]) / base[k] for k in vals if k in base and base[k] >= min_ref]
        if len(d) >= 2:
            m = sum(d) / len(d)
            sd = math.sqrt(sum((x - m) ** 2 for x in d) / (len(d) - 1))
            xs.append(u)
            ys.append(m)
            es.append(t95.get(len(d) - 1, 2.0) * sd / math.sqrt(len(d)))
    return xs, ys, es


def f_e4():
    rows = read("e4_gates.csv")
    if not rows:
        return
    raw = read(os.path.join("raw", "e4_gates.csv")) or []
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    for g in ("off", "always", "selective"):
        xs, ys, es = series(sel(rows, label="corpus", gate=g), "users", K95(rows))
        if xs:
            ps.line(axes[0], xs, ys, ps.GATE_COLOR[g], label=f"prefetch {g}", err=es)
    ps.title(axes[0], "Corpus workload: p95 cell-start latency (s)", "SJF + hybrid predictor, all runs")
    for ax, label, ttl in ((axes[1], "corpus", "Corpus workload: change vs prefetch off"),
                           (axes[2], "synthetic", "Synthetic (deck setting): change vs prefetch off")):
        for g in ("always", "selective"):
            xs, ys, es = paired_change(raw, label, g)
            if xs:
                ps.line(ax, xs, ys, ps.GATE_COLOR[g], label=f"prefetch {g}", err=es)
        ax.axhline(0, color=ps.AXIS, linewidth=1, zorder=1)
        ps.title(ax, ttl, "paired per-seed change in p95 (%), 95% CI")
    for ax in axes:
        ax.set_xlabel("notebook users")
    fig.suptitle("E4. Prefetch admission with the ordering held fixed", x=0.01, ha="left", fontsize=12, color=ps.INK)
    fig.tight_layout()
    fig_legend(fig, axes[0], ncol=3)
    ps.save(fig, os.path.join(FIG, "e4_gates.png"))
    # sub-ablations at 48 users
    abl = [r for r in rows if r["users"] == 48 and (r["label"].startswith("sel-") or r["label"] == "corpus+spec")]
    if abl:
        order = sorted(abl, key=lambda r: r[K95(rows)])
        fig, ax = plt.subplots(figsize=(8, 3.6))
        names = [f"{r['label']} / {r['gate']}" if r["label"] == "corpus+spec" else r["label"] for r in order]
        ax.barh(range(len(order)), [r[K95(rows)] for r in order], xerr=[r.get("start_p95_ci") or 0 for r in order],
                color=ps.SLOTS[0], height=0.6, edgecolor=ps.SURFACE, linewidth=2, error_kw={"ecolor": ps.INK2})
        ax.set_yticks(range(len(order)), names)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ps.title(ax, "Selective-gate ablations, 48 users + 1 speculative user", "p95 cell-start latency (s)")
        fig.tight_layout()
        ps.save(fig, os.path.join(FIG, "e4_gate_ablation.png"))


def f_e6():
    rows = read("e6_pred.csv")
    if not rows:
        return
    rs = sel(rows, policy="sjf", users=40.0, label="p_edit=0.3")
    if not rs:
        return
    order = sorted(rs, key=lambda r: r[K95(rows)])
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    names = [r["predictor_cfg"] for r in order]
    axes[0].barh(range(len(order)), [r[K95(rows)] for r in order],
                 xerr=[r.get("start_p95_ci") or 0 for r in order], color=ps.SLOTS[0], height=0.6,
                 edgecolor=ps.SURFACE, linewidth=2, error_kw={"ecolor": ps.INK2})
    axes[0].set_yticks(range(len(order)), names)
    axes[0].invert_yaxis()
    axes[0].grid(axis="y", visible=False)
    ps.title(axes[0], "SJF p95 start latency by predictor (s)", "40 users, 30% of runs follow an edit")
    acc = [r for r in order if r.get("pred_log_mae") is not None]
    axes[1].barh(range(len(acc)), [r["pred_log_mae"] for r in acc], color=ps.SLOTS[0], height=0.6,
                 edgecolor=ps.SURFACE, linewidth=2)
    axes[1].set_yticks(range(len(acc)), [r["predictor_cfg"] for r in acc])
    axes[1].invert_yaxis()
    axes[1].grid(axis="y", visible=False)
    ps.title(axes[1], "Prediction error at submission", "mean |log(pred / actual)|; 0.69 = off by 2x")
    fig.tight_layout()
    ps.save(fig, os.path.join(FIG, "e6_predictors.png"))
    # edit rate effect for the history-based predictors
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for i, pred in enumerate(("ewma", "hint", "hybrid", "learned")):
        xs, ys, es = [], [], []
        for pe in (0.0, 0.3, 0.6):
            r = sel(rows, policy="sjf", users=40.0, label=f"p_edit={pe}", predictor_cfg=pred)
            if r:
                xs.append(pe)
                ys.append(r[0][K95(rows)])
                es.append(r[0].get("start_p95_ci") or 0)
        if xs:
            ps.line(ax, xs, ys, ps.SLOTS[i], label=pred, err=es)
    ax.set_xlabel("share of runs that follow an edit of the cell's loop constants")
    ps.title(ax, "SJF p95 start latency vs edit rate (s)", "40 users")
    ax.legend()
    fig.tight_layout()
    ps.save(fig, os.path.join(FIG, "e6_edit_rate.png"))


def f_predictor_training():
    ev = read("predictor_eval.csv")
    oof = read("predictor_oof.csv")
    if not ev:
        return
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    models = ["mlp", "mlp_plain", "gbm", "loglinear", "class", "global"]
    names = ["MLP+offset\n(deployed)", "MLP\nplain", "gradient\nboosting", "log-linear", "class\nmean",
             "global\nmean"]
    protos = [("random", "random 5-fold"), ("template", "unseen template"), ("family", "unseen family")]
    for ax, metric, ttl, sub in zip(axes[0], ("log_mae", "spearman"),
                                    ("Prediction error", "Rank correlation"),
                                    ("mean |log(pred/actual)|, lower is better; 0.69 = off by 2x",
                                     "Spearman, higher is better (what SJF ordering needs)")):
        width = 0.26
        for j, (pr, plab) in enumerate(protos):
            vals = []
            for m in models:
                r = sel(ev, protocol=pr, model=m, fold="all")
                vals.append(r[0][metric] if r and r[0][metric] is not None else 0)
            ax.bar([i + (j - 1) * width for i in range(len(models))], vals, width=width, color=ps.SLOTS[j],
                   label=plab, edgecolor=ps.SURFACE, linewidth=1.5)
        ax.set_xticks(range(len(models)), names, fontsize=8.5)
        ax.grid(axis="x", visible=False)
        ps.title(ax, ttl, sub)
    axes[0][0].legend()
    if oof:
        for ax, col, ttl in ((axes[1][0], "template_mlp_s", "Unseen template (used in the simulations)"),
                             (axes[1][1], "family_mlp_s", "Unseen family (code unlike anything in training)")):
            xs = [r["exec_s"] for r in oof]
            ys = [r[col] for r in oof]
            ax.scatter(xs, ys, s=14, color=ps.SLOTS[0], edgecolor=ps.SURFACE, linewidth=0.5, alpha=0.85, zorder=3)
            lo, hi = min(xs + ys), max(xs + ys)
            ax.plot([lo, hi], [lo, hi], color=ps.AXIS, linewidth=1, zorder=2)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel("measured runtime (s)")
            ax.set_ylabel("predicted (s)")
            ps.title(ax, ttl, "deployed MLP; each point predicted by a model that never saw it")
    fig.suptitle("Learned runtime predictor, trained on the GTX 1650 SUPER (419 measured cells)", x=0.01, ha="left",
                 fontsize=12, color=ps.INK)
    fig.tight_layout()
    ps.save(fig, os.path.join(FIG, "predictor_training.png"))


def f_e5():
    rows = read("e5_reserve.csv")
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for p in ("fifo", "sjf", "aware"):
        pts = []
        for k in (0, 1, 2):
            r = sel(rows, policy=p, users=40.0, label=f"interactive={k}")
            if r:
                pts.append((k, r[0]))
        if not pts:
            continue
        axes[0].plot([r["gpu_util"] for _, r in pts], [r["start_p95_inference"] for _, r in pts],
                     color=ps.POLICY_COLOR[p], marker="o", markeredgecolor=ps.SURFACE, label=ps.POLICY_LABEL[p])
        for k, r in pts:
            axes[0].annotate(f"k={k}", (r["gpu_util"], r["start_p95_inference"]), xytext=(4, 4),
                             textcoords="offset points", fontsize=8, color=ps.INK2)
        axes[1].plot([k for k, _ in pts], [r["start_p95_training"] for _, r in pts], color=ps.POLICY_COLOR[p],
                     marker="o", markeredgecolor=ps.SURFACE, label=ps.POLICY_LABEL[p])
    axes[0].set_xlabel("GPU utilization (useful work)")
    ps.title(axes[0], "Interactive latency vs utilization", "p95 start, inference cells (s); 40 users")
    axes[1].set_xlabel("interactive reserve k (slots long runs may not take)")
    axes[1].set_xticks([0, 1, 2])
    ps.title(axes[1], "What long cells pay", "p95 start, training cells (s)")
    axes[0].legend()
    fig.suptitle("E5. Reserving idle capacity for interactive cells", x=0.01, ha="left", fontsize=12, color=ps.INK)
    fig.tight_layout()
    ps.save(fig, os.path.join(FIG, "e5_reserve.png"))


def f_e11():
    rows = read("e11_consol.csv")
    if not rows:
        return
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.6))
    for row_axes, users in zip(axes, (32.0, 48.0)):
        for p in ("fifo", "sjf", "aware"):
            for ax, y in zip(row_axes, (K95(rows), "warm_hit_rate", "gpu_util")):
                xs, ys, es = [], [], []
                for k in (1, 2, 3, 4):
                    r = sel(rows, policy=p, users=users, label=f"slots/gpu={k}")
                    if r and r[0].get(y) is not None:
                        xs.append(k)
                        ys.append(r[0][y])
                        es.append(r[0].get(y + "_ci") or 0)
                if xs:
                    ps.line(ax, xs, ys, ps.POLICY_COLOR[p], label=ps.POLICY_LABEL[p], err=es)
        for ax, ttl in zip(row_axes, ("p95 cell-start latency (s)", "warm-hit rate", "GPU utilization (useful work)")):
            ax.set_xticks([1, 2, 3, 4])
            ps.title(ax, ttl, f"{int(users)} users" + (" (moderate load)" if users == 32.0 else " (overload)"))
    for ax in axes[1]:
        ax.set_xlabel("worker slots per GPU (time-shared)")
    axes[0][0].legend()
    fig.suptitle("E11. Consolidation: more warm workers per GPU, at the measured time-sharing cost s(n)", x=0.01,
                 ha="left", fontsize=12, color=ps.INK)
    fig.tight_layout()
    ps.save(fig, os.path.join(FIG, "e11_consolidation.png"))


def f_e8():
    rows = read("e8_fair.csv")
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, u in zip(axes, (32.0, 48.0)):
        rs = sel(rows, users=u)
        for r in rs:
            name = r["policy"] if "hl=" not in r["label"] else f"fair, half-life {r['label'].split('hl=')[1]}s"
            col = ps.POLICY_COLOR.get(r["policy"], ps.SLOTS[0])
            ax.scatter(r["fairness_jain_share"], r[K95(rows)], s=60, color=col, edgecolor=ps.SURFACE, linewidth=2,
                       zorder=3)
            ax.annotate(name, (r["fairness_jain_share"], r[K95(rows)]), xytext=(6, 2), textcoords="offset points",
                        fontsize=8.5, color=ps.INK2)
        ax.set_xlabel("Jain's index over per-user service / demand (1 = fair)")
        ps.title(ax, f"{int(u)} users, a quarter of them training-heavy", "p95 cell-start latency (s)")
    fig.suptitle("E8. Fairness vs tail latency", x=0.01, ha="left", fontsize=12, color=ps.INK)
    fig.tight_layout()
    ps.save(fig, os.path.join(FIG, "e8_fairness.png"))


def f_e3_e2_e7():
    rows = read("e3_spec.csv")
    if rows:
        labels = ["spec0x6", "spec1x6", "spec1x15", "spec1x30", "spec2x15", "spec2x30"]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.0))
        for p in ("fifo", "sjf", "aware_v1", "aware"):
            for ax, y in zip(axes, (K95(rows), "evictions")):
                xs, ys, es = [], [], []
                for i, lab in enumerate(labels):
                    r = [x for x in sel(rows, policy=p, label=lab) if x["gate"].startswith("native")]
                    if r:
                        xs.append(i)
                        ys.append(r[0][y])
                        es.append(r[0].get(y + "_ci") or 0)
                if xs:
                    ps.line(ax, xs, ys, ps.POLICY_COLOR[p], label=ps.POLICY_LABEL[p], err=es)
        for ax, ttl in zip(axes, ("p95 cell-start latency (s)", "evictions per run (4 h)")):
            ax.set_xticks(range(len(labels)), ["none", "1 x 6/min", "1 x 15/min", "1 x 30/min", "2 x 15/min",
                                               "2 x 30/min"])
            ax.set_xlabel("speculative users x prefetches per minute (never run)")
            ps.title(ax, ttl, "40 users")
        axes[0].legend()
        fig.suptitle("E3. Speculative contention", x=0.01, ha="left", fontsize=12, color=ps.INK)
        fig.tight_layout()
        ps.save(fig, os.path.join(FIG, "e3_speculation.png"))
    rows = read("e2_mix.csv")
    if rows:
        fig, ax = plt.subplots(figsize=(7, 4.0))
        for p in ("fifo", "sjf", "fair", "aware"):
            xs, ys, es = [], [], []
            for pt in (0.0, 0.15, 0.3, 0.5, 0.7):
                r = sel(rows, policy=p, label=f"ptrain={pt}")
                if r:
                    xs.append(pt)
                    ys.append(r[0][K95(rows)])
                    es.append(r[0].get("start_p95_ci") or 0)
            if xs:
                ps.line(ax, xs, ys, ps.POLICY_COLOR[p], label=ps.POLICY_LABEL[p], err=es)
        ax.set_xlabel("share of notebook cells drawn from training templates")
        ps.title(ax, "E2. Mixing short inference with long training", "p95 cell-start latency (s), 40 users")
        ax.legend()
        fig.tight_layout()
        ps.save(fig, os.path.join(FIG, "e2_mix.png"))
    rows = read("e7_sens.csv")
    if rows:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.0))
        for p in ("fifo", "sjf", "aware"):
            for ax, (prefix, vals) in zip(axes, (("bw=", (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)),
                                                 ("spawn=", (0.1, 0.3, 1.0, 3.0)))):
                xs, ys, es = [], [], []
                for v in vals:
                    r = sel(rows, policy=p, label=f"{prefix}{v}")
                    if r:
                        xs.append(v)
                        ys.append(r[0][K95(rows)])
                        es.append(r[0].get("start_p95_ci") or 0)
                if xs:
                    ps.line(ax, xs, ys, ps.POLICY_COLOR[p], label=ps.POLICY_LABEL[p], err=es)
        axes[0].set_xscale("log", base=2)
        axes[0].set_xlabel("local restore bandwidth (GB/s); calibrated: 1.66 file, 13.4 pinned")
        axes[1].set_xscale("log")
        axes[1].set_xlabel("cold-start (spawn) cost (s); calibrated: 0.21")
        ps.title(axes[0], "Sensitivity to restore bandwidth", "p95 cell-start latency (s), 40 users")
        ps.title(axes[1], "Sensitivity to cold-start cost", "p95 cell-start latency (s), 40 users")
        axes[0].legend()
        fig.tight_layout()
        ps.save(fig, os.path.join(FIG, "e7_sensitivity.png"))


def f_diag():
    rows = read("diag_aware_v1.csv")
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
    for ax, setting in zip(axes, ("synthetic+spec", "corpus+spec")):
        rs = [r for r in rows if r["label"].startswith(setting + "|")]
        rs.sort(key=lambda r: r[K95(rows)])
        names = [r["label"].split("|", 1)[1] for r in rs]
        cols = [ps.POLICY_COLOR.get(r["policy"], ps.SLOTS[0]) for r in rs]
        ax.barh(range(len(rs)), [r[K95(rows)] for r in rs], xerr=[r.get("start_p95_ci") or 0 for r in rs],
                color=cols, height=0.6, edgecolor=ps.SURFACE, linewidth=2, error_kw={"ecolor": ps.INK2})
        ax.set_yticks(range(len(rs)), names)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ps.title(ax, setting, "p95 cell-start latency (s)")
    fig.suptitle("Term ablation of the October aware policy (v1), against SJF and aware v2", x=0.01, ha="left", fontsize=12,
                 color=ps.INK)
    fig.tight_layout()
    ps.save(fig, os.path.join(FIG, "diag_aware_v1.png"))


def f_e9():
    rows = read("e9_validation.csv")
    if not rows:
        return
    runs = sorted({r["run"] for r in rows})
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, m, ttl in zip(axes, ("start_p50", "start_p95", "throughput_per_min"),
                          ("p50 cell-start latency (s)", "p95 cell-start latency (s)", "completed cells per minute")):
        tb = [next((r["testbed"] for r in rows if r["run"] == u and r["metric"] == m), 0) or 0 for u in runs]
        sm = [next((r["sim_same_seed"] for r in rows if r["run"] == u and r["metric"] == m), 0) or 0 for u in runs]
        ci = [next((r["sim_ci"] for r in rows if r["run"] == u and r["metric"] == m), 0) or 0 for u in runs]
        mean = [next((r["sim_mean"] for r in rows if r["run"] == u and r["metric"] == m), 0) or 0 for u in runs]
        x = range(len(runs))
        ax.bar([i - 0.2 for i in x], tb, width=0.38, color=ps.PAIR_COLOR["testbed"], label="testbed (real GPU)",
               edgecolor=ps.SURFACE, linewidth=1.5)
        lo_err = [min(mv, cv) for mv, cv in zip(mean, ci)]          # bars never cross zero
        ax.bar([i + 0.2 for i in x], mean, width=0.38, color=ps.PAIR_COLOR["simulator"], yerr=[lo_err, ci],
               label="simulator (5 seeds, 95% CI)", edgecolor=ps.SURFACE, linewidth=1.5,
               error_kw={"ecolor": ps.INK2})
        ax.scatter([i + 0.2 for i in x], sm, color=ps.INK, s=14, zorder=4, label="simulator, testbed's seed")
        ax.set_xticks(list(x), [u.replace("_native", "").replace("_k3_s0", "") for u in runs], rotation=30,
                      ha="right")
        ax.grid(axis="x", visible=False)
        ps.title(ax, ttl)
    fig.suptitle("E9. Simulator vs real-GPU testbed (3 slots time-sharing one GTX 1650 SUPER)", x=0.01, ha="left",
                 fontsize=12, color=ps.INK)
    fig.tight_layout()
    fig_legend(fig, axes[0], ncol=3)
    ps.save(fig, os.path.join(FIG, "e9_validation.png"))


def f_e10():
    rows = read("e10_backend.csv")
    if not rows:
        return
    pols = ["default", "fifo", "sjf"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, m, ttl in zip(axes, ("dispatch_errors_seen", "short_wait_mean_s"),
                          ("DispatchErrors shown to users", "mean wait of short cells (s, unscaled)")):
        vals = []
        for p in pols:
            rs = [r[m] for r in rows if r["policy"] == p and r[m] is not None]
            vals.append(sum(rs) / len(rs) if rs else 0)
        ax.bar(range(3), vals, color=[ps.POLICY_COLOR[p] for p in pols], width=0.55, edgecolor=ps.SURFACE,
               linewidth=2)
        ax.set_xticks(range(3), [ps.POLICY_LABEL[p] for p in pols])
        ax.grid(axis="x", visible=False)
        ps.title(ax, ttl, "mean over 3 scripted bursts, 24 runs on 2 GPUs")
    fig.suptitle("E10. The backend admission queue, end to end", x=0.01, ha="left", fontsize=12, color=ps.INK)
    fig.tight_layout()
    ps.save(fig, os.path.join(FIG, "e10_backend.png"))


def f_testbed():
    for d in sorted(glob.glob(os.path.join(RES, "raw", "testbed", "*"))):
        png = os.path.join(d, "dashboard.png")
        if os.path.exists(png) and not os.path.basename(d).startswith("quick_"):
            shutil.copy(png, os.path.join(FIG, f"testbed_{os.path.basename(d)}.png"))


def main() -> int:
    os.makedirs(FIG, exist_ok=True)
    ps.setup()
    for f in (f_e1, f_e4, f_e6, f_predictor_training, f_e5, f_e11, f_e8, f_e3_e2_e7, f_diag, f_e9, f_e10, f_testbed):
        print(f.__name__)
        f()
    print("figures in", FIG)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
