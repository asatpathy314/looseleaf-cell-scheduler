"""E12 (JuNE-timed workload): paired comparisons and figures.

The seeds of an E12 configuration replay different JuNE sessions, so the
spread across seeds is wide; but every arm of a comparison sees the same
users doing the same things (paired seeds). This script therefore reports
each arm *relative to a baseline on the same seed*: the mean of the
per-seed ratios and its 95% confidence half-width (t, n = 5).

    python eval/run_experiments.py e12_june_load e12_june_gates e12_june_gate_sens e12_june_hold e12_june_sens
    python eval/e12_report.py            # tables -> stdout and results/e12_paired.csv
    python eval/e12_report.py --figures  # also report/figures/e12_*.png (needs matplotlib)
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def load(exp: str) -> list:
    path = os.path.join(ROOT, "results", "raw", f"{exp}.csv")
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k, v in list(r.items()):
            if k in ("label", "policy", "gate", "exp", "predictor_cfg", "workload", "oof", "hold"):
                continue
            try:
                r[k] = float(v) if v not in ("", None) else None
            except ValueError:
                pass
    return rows


def mean_ci(xs: list) -> tuple:
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None
    m = sum(xs) / len(xs)
    if len(xs) < 2:
        return m, None
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))
    return m, T95.get(len(xs) - 1, 1.96) * sd / math.sqrt(len(xs))


def paired(rows: list, arm, base, metric: str) -> tuple:
    """Mean and CI of per-seed ``arm / base`` for ``metric``. ``arm`` and
    ``base`` are predicates over rows; rows are matched on seed."""
    a = {r["seed"]: r[metric] for r in rows if arm(r)}
    b = {r["seed"]: r[metric] for r in rows if base(r)}
    ratios = [a[s] / b[s] for s in sorted(a) if s in b and a[s] is not None and b[s]]
    return mean_ci(ratios)


def absolute(rows: list, arm, metric: str) -> tuple:
    return mean_ci([r[metric] for r in rows if arm(r)])


def pct(m, ci) -> str:
    if m is None:
        return f"{'-':>12s}"
    return f"{(m - 1) * 100:+6.0f}%" + (f" ±{ci * 100:<3.0f}" if ci is not None else "     ")


def num(m, ci=None, w: int = 7) -> str:
    return f"{'-':>{w}s}" if m is None else f"{m:{w}.3g}"


OUT: list = []


def record(exp: str, setting: str, policy: str, users, arm: str, base: str, metric: str, m, ci) -> None:
    OUT.append({"exp": exp, "setting": setting, "policy": policy, "users": users, "arm": arm, "baseline": base,
                "metric": metric, "ratio_mean": m, "ratio_ci95": ci})


# ----------------------------------------------------------------------
def gates() -> None:
    rows = load("e12_june_gates")
    arms = ("off", "selective", "paperweight 0s", "paperweight 10s", "paperweight 30s", "paperweight 60s", "paperweight 120s")
    for metric in ("start_mean", "start_p95", "evictions"):
        print(f"\n== E12 gates: {metric} relative to 'always' (same seed); <0 is better ==")
        print(f"{'policy':8s}{'users':>5s} {'always (abs)':>12s}" + "".join(f"{a:>17s}" for a in arms))
        for pol in ("default", "fifo", "aware"):
            for u in sorted({r["users"] for r in rows}):
                sel = [r for r in rows if r["policy"] == pol and r["users"] == u]
                line = f"{pol:8s}{int(u):5d} {num(*absolute(sel, lambda r: r['label'] == 'always', metric), w=12)}"
                for a in arms:
                    m, ci = paired(sel, lambda r, a=a: r["label"] == a, lambda r: r["label"] == "always", metric)
                    record("e12_june_gates", "base", pol, u, a, "always", metric, m, ci)
                    line += pct(m, ci).rjust(17)
                print(line)
            print()
    print("== E12 gates: median start latency (s), absolute ==")
    print(f"{'policy':8s}{'users':>5s}" + "".join(f"{a:>17s}" for a in ("off", "always", "selective", "paperweight 30s")))
    for pol in ("default", "fifo", "aware"):
        for u in sorted({r["users"] for r in rows}):
            sel = [r for r in rows if r["policy"] == pol and r["users"] == u]
            print(f"{pol:8s}{int(u):5d}" + "".join(
                num(*absolute(sel, lambda r, a=a: r["label"] == a, "start_p50"), w=17)
                for a in ("off", "always", "selective", "paperweight 30s")))


def gate_sens() -> None:
    rows = load("e12_june_gate_sens")
    print("\n== E12 gate sensitivity: mean start latency relative to 'always' (same seed) ==")
    print(f"{'setting':26s}{'policy':7s}{'users':>5s} {'always (abs)':>12s}" + "".join(
        f"{a:>17s}" for a in ("off", "selective", "paperweight 30s")))
    settings = []
    for r in rows:
        st = r["label"].split("|")[0]
        if st not in settings:
            settings.append(st)
    for st in settings:
        for pol in ("fifo", "aware"):
            for u in sorted({r["users"] for r in rows if r["label"].startswith(st + "|")}):
                sel = [r for r in rows if r["policy"] == pol and r["users"] == u and r["label"].startswith(st + "|")]
                arm_of = lambda r: r["label"].split("|")[1]  # noqa: E731
                line = f"{st:26s}{pol:7s}{int(u):5d} {num(*absolute(sel, lambda r: arm_of(r) == 'always', 'start_mean'), w=12)}"
                for a in ("off", "selective", "paperweight 30s"):
                    m, ci = paired(sel, lambda r, a=a: arm_of(r) == a, lambda r: arm_of(r) == "always", "start_mean")
                    record("e12_june_gate_sens", st, pol, u, a, "always", "start_mean", m, ci)
                    line += pct(m, ci).rjust(17)
                print(line)
        print()


def load_exp() -> None:
    rows = load("e12_june_load")
    is_ = lambda pol, lab: (lambda r: r["policy"] == pol and r["label"] == lab)  # noqa: E731
    arms = (("fifo", "native"), ("sjf", "native"), ("fair", "native"), ("aware", "native"),
            ("default", "paperweight 30s"), ("sjf", "paperweight 30s"), ("aware", "paperweight 30s"))
    for metric in ("start_mean", "start_p95"):
        print(f"\n== E12 load: {metric} relative to today's dispatcher (default, prefetch always), same seed ==")
        print(f"{'users':>5s} {'default (abs)':>13s}" + "".join(f"{p + ('+paperweight' if g != 'native' else ''):>19s}" for p, g in arms))
        for u in sorted({r["users"] for r in rows}):
            sel = [r for r in rows if r["users"] == u]
            line = f"{int(u):5d} {num(*absolute(sel, is_('default', 'native'), metric), w=13)}"
            for p, g in arms:
                m, ci = paired(sel, is_(p, g), is_("default", "native"), metric)
                record("e12_june_load", "base", p + ("+paperweight" if g != "native" else ""), u, g, "default", metric, m, ci)
                line += pct(m, ci).rjust(19)
            print(line)
    print("\n== E12 load: aware + Paperweight gate relative to each queueing baseline (mean / p95 start latency) ==")
    print(f"{'users':>5s}" + "".join(f"{'vs ' + b:>26s}" for b in ("fifo", "sjf", "aware (selective)")))
    for u in sorted({r["users"] for r in rows}):
        sel = [r for r in rows if r["users"] == u]
        line = f"{int(u):5d}"
        for b in ("fifo", "sjf", "aware"):
            for metric in ("start_mean", "start_p95"):
                m, ci = paired(sel, is_("aware", "paperweight 30s"), is_(b, "native"), metric)
                record("e12_june_load", "base", "aware+paperweight", u, "paperweight 30s", b, metric, m, ci)
                line += " " + pct(m, ci)
        print(line)


def hold(exp: str = "e12_june_hold") -> None:
    rows = load(exp)
    sens = exp.endswith("sens")
    metrics = ("burst_cold_rate", "burst_delay_mean", "other_start_mean", "start_mean", "start_p95", "evictions")
    print(f"\n== {exp}: each arm relative to 'off' on the same seed (burst_cold_rate is absolute) ==")
    print(f"{'setting':18s}{'policy':7s}{'users':>5s} {'arm':24s}" + "".join(f"{m[:16]:>17s}" for m in metrics))
    groups = []
    for r in rows:
        st, arm = (r["label"].split("|") if sens else ("base", r["label"]))
        r["_st"], r["_arm"] = st, arm
        k = (st, r["policy"], r["users"])
        if k not in groups:
            groups.append(k)
    for st, pol, u in groups:
        sel = [r for r in rows if r["_st"] == st and r["policy"] == pol and r["users"] == u]
        arms = []
        for r in sel:
            if r["_arm"] not in arms:
                arms.append(r["_arm"])
        for a in arms:
            line = f"{st:18s}{pol:7s}{int(u):5d} {a:24s}"
            for metric in metrics:
                if metric == "burst_cold_rate":
                    m, _ = absolute(sel, lambda r, a=a: r["_arm"] == a, metric)
                    line += f"{'-' if m is None else format(m, '.2f'):>17s}"
                    continue
                if a == "off":
                    m, _ = absolute(sel, lambda r: r["_arm"] == "off", metric)
                    line += f"{num(m, w=10)} (abs) "
                    continue
                m, ci = paired(sel, lambda r, a=a: r["_arm"] == a, lambda r: r["_arm"] == "off", metric)
                record(exp, st, pol, u, a, "off", metric, m, ci)
                line += "     " + pct(m, ci)
            print(line)
        print()


# ----------------------------------------------------------------------
def _rel_series(ax, xs, rows_of, arm, base, metric, color, label, marker="o"):
    """Percent change of ``arm`` against ``base`` (paired by seed) with a CI band."""
    ys, es = [], []
    for x in xs:
        m, ci = paired(rows_of(x), arm, base, metric)
        ys.append((m - 1) * 100)
        es.append((ci or 0) * 100)
    ax.plot(xs, ys, color=color, label=label, marker=marker, markersize=6, markeredgecolor="#ffffff",
            markeredgewidth=1.5, zorder=3)
    ax.fill_between(xs, [y - e for y, e in zip(ys, es)], [y + e for y, e in zip(ys, es)], color=color,
                    alpha=0.08, linewidth=0, zorder=2)


def figures() -> None:
    sys.path.insert(0, os.path.join(ROOT, "eval"))
    import plotstyle as ps
    import matplotlib.pyplot as plt
    ps.setup()
    out_dir = os.path.join(ROOT, "report", "figures")
    os.makedirs(out_dir, exist_ok=True)
    gate_color = dict(ps.GATE_COLOR, **{"paperweight 30s": ps.SLOTS[3]})
    is_label = lambda a: (lambda r: r["label"] == a)  # noqa: E731

    # (1) prefetch gates: mean start latency and evictions relative to "always"
    rows = load("e12_june_gates")
    users = [u for u in sorted({r["users"] for r in rows}) if u >= 6]
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 5.6), sharex=True, sharey="row")
    for col, pol in enumerate(("default", "fifo", "aware")):
        rows_of = lambda u, pol=pol: [r for r in rows if r["policy"] == pol and r["users"] == u]  # noqa: E731
        for row, metric in enumerate(("start_mean", "evictions")):
            ax = axes[row][col]
            for arm, marker in (("off", "s"), ("selective", "^"), ("paperweight 30s", "o")):
                _rel_series(ax, users, rows_of, is_label(arm), is_label("always"), metric, gate_color[arm],
                            {"off": "prefetch off", "selective": "selective gate", "paperweight 30s": "Paperweight (30 s)"}[arm],
                            marker)
            ax.axhline(0, color=ps.INK2, lw=1.0, zorder=1)
            ax.set_xticks(users)
            if row == 0:
                ps.title(ax, {"default": "today's dispatcher (no queue)", "fifo": "FIFO queue",
                              "aware": "aware v2"}[pol])
            else:
                ax.set_xlabel("sessions on 4 GPUs")
    axes[0][0].set_ylabel("mean start latency\nvs. prefetch always (%)")
    axes[1][0].set_ylabel("evictions\nvs. prefetch always (%)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    handles.append(Line2D([0], [0], color=ps.INK2, lw=1.0))
    labels.append("prefetch always (today) = 0")
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.04))
    ps.save(fig, os.path.join(out_dir, "e12_gates.png"))

    # (2) the hold is a transfer: run-through delay against everyone else's wait
    rows = load("e12_june_hold")
    arms = ("hold 0.25s", "hold 1s", "hold 2s", "oracle 2s")
    series = (("burst_delay_mean", ps.SLOTS[0], "run-through delay (summed over its cells)"),
              ("other_start_mean", ps.SLOTS[1], "start latency of all other runs"),
              ("start_mean", ps.INK2, "start latency, all runs"))
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6), sharey=True)
    for ax, u in zip(axes, (12, 16, 24)):
        sel = [r for r in rows if r["policy"] == "aware" and r["users"] == u]
        for off, (metric, color, label) in zip((-0.27, 0.0, 0.27), series):
            ys, es = [], []
            for a in arms:
                m, ci = paired(sel, is_label(a), is_label("off"), metric)
                ys.append((m - 1) * 100)
                es.append((ci or 0) * 100)
            ax.bar([x + off for x in range(len(arms))], ys, width=0.25, yerr=es, color=color, label=label,
                   error_kw={"ecolor": ps.INK2, "elinewidth": 0.8, "capsize": 2}, zorder=3)
        ax.axhline(0, color=ps.INK2, lw=1.0, zorder=4)
        ax.set_xticks(range(len(arms)))
        ax.set_xticklabels(arms)
        ps.title(ax, f"{u} sessions on 4 GPUs")
    axes[0].set_ylabel("change vs. no hold (%)")
    axes[0].legend(loc="upper left")
    ps.save(fig, os.path.join(out_dir, "e12_hold.png"))

    # (3) policies under real rhythm, absolute
    rows = load("e12_june_load")
    users = sorted({r["users"] for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    series = (("default", "native", ps.POLICY_COLOR["default"], "v", "today (no queue)"),
              ("fifo", "native", ps.POLICY_COLOR["fifo"], "s", "FIFO"),
              ("sjf", "native", ps.POLICY_COLOR["sjf"], "^", "SJF"),
              ("aware", "native", ps.POLICY_COLOR["aware"], "d", "aware v2 (selective gate)"),
              ("aware", "paperweight 30s", ps.SLOTS[7], "o", "aware v2 + Paperweight"))
    for ax, metric, name in zip(axes, ("start_mean", "start_p95"), ("Mean start latency", "p95 start latency")):
        for pol, lab, color, marker, label in series:
            ys, es = [], []
            for u in users:
                m, ci = absolute([r for r in rows if r["users"] == u],
                                 lambda r, pol=pol, lab=lab: r["policy"] == pol and r["label"] == lab, metric)
                ys.append(m)
                es.append(ci or 0)
            ps.line(ax, users, ys, color, label=label, marker=marker)
        ax.set_yscale("log")
        ax.set_xticks(users)
        ax.set_xlabel("sessions on 4 GPUs")
        ax.set_ylabel("seconds (log)")
        ps.title(ax, name, "JuNE-timed workload, mean of 5 seeds")
    axes[0].legend(loc="lower right")
    ps.save(fig, os.path.join(out_dir, "e12_load.png"))
    print(f"figures -> {out_dir}/e12_gates.png, e12_hold.png, e12_load.png")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--figures", action="store_true")
    ap.add_argument("only", nargs="*", help="gates, gate_sens, load, hold, sens (default: all)")
    args = ap.parse_args(argv)
    todo = args.only or ["gates", "gate_sens", "load", "hold", "sens"]
    for name in todo:
        {"gates": gates, "gate_sens": gate_sens, "load": load_exp, "hold": hold,
         "sens": lambda: hold("e12_june_sens")}[name]()
    path = os.path.join(ROOT, "results", "e12_paired.csv")
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(OUT[0].keys()))
        w.writeheader()
        w.writerows(OUT)
    print(f"\n{len(OUT)} paired comparisons -> {path}")
    if args.figures:
        figures()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
