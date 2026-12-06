"""What real notebook rhythm says about prefetch and eviction.

Reads the per-run records of ``eval/june_extract.py`` (JuNE: 19 people,
31 sessions, 9,055 code-cell runs) and reports the numbers the E12
experiments and the ``paperweight`` prefetch gate rest on:

  * how runs split into edited / new / unchanged re-runs, i.e. how many an
    edit-triggered prefetch can see at all;
  * the gap between a session's previous cell finishing and its next run;
  * run-through bursts: how often, how long, which cell comes next;
  * the eviction trade: for a worker idle t seconds, the chance its session
    runs again within W seconds, against the chance a prefetched run does.

    python eval/june_analyze.py             # table -> stdout, results/june_stats.json
    python eval/june_analyze.py --figure    # also report/figures/june_rhythm.png
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EDIT_FRAC = 0.7          # share of the gap before an edited run that the edit prefetch leads it by (JuneWorkload)
HORIZONS = (5, 10, 20, 60)
IDLE_T = (0, 2, 5, 10, 20, 30, 60, 120, 300)


def quantiles(xs: list, ps=(0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)) -> dict:
    xs = sorted(xs)
    return {f"p{int(p * 100)}": round(xs[min(len(xs) - 1, int(p * len(xs)))], 3) for p in ps} if xs else {}


def analyze(rows: list) -> dict:
    by_s = defaultdict(list)
    for r in rows:
        by_s[r["session"]].append(r)
    tr = [r for r in rows if r["idle_s"] is not None]
    n = len(tr)
    gaps = [r["idle_s"] for r in tr]
    unedited = ("rerun", "first_old")
    out: dict = {
        "runs": len(rows), "sessions": len(by_s), "users": len({r["user"] for r in rows}),
        "kinds": {k: round(c / len(rows), 4) for k, c in Counter(r["kind"] for r in rows).most_common()},
        "gap_s": quantiles(gaps),
        "gap_s_by_kind": {k: quantiles([r["idle_s"] for r in tr if r["kind"] == k])
                          for k in ("edited", "new", "rerun", "first_old")},
        "p_gap_zero": round(sum(g == 0 for g in gaps) / n, 4),
        "p_gap_0_to_2s": round(sum(0 < g <= 2 for g in gaps) / n, 4),
        "unedited_share": round(sum(r["kind"] in unedited for r in tr) / n, 4),
        "unedited_share_gap_le_2s": round(sum(r["kind"] in unedited for r in tr if r["idle_s"] <= 2)
                                          / max(1, sum(r["idle_s"] <= 2 for r in tr)), 4),
        "unedited_share_gap_gt_15s": round(sum(r["kind"] in unedited for r in tr if r["idle_s"] > 15)
                                           / max(1, sum(r["idle_s"] > 15 for r in tr)), 4),
    }
    # burst persistence, burst length, next cell
    cont = base = den = 0
    lens = []
    for v in by_s.values():
        vv = [x for x in v if x["idle_s"] is not None]
        for a, b in zip(vv, vv[1:]):
            if a["idle_s"] <= 2:
                den += 1
                cont += b["idle_s"] <= 2
        k = 1
        for x in v[1:]:
            if x["idle_s"] is not None and x["idle_s"] <= 2:
                k += 1
            else:
                lens.append(k)
                k = 1
        lens.append(k)
    multi = [k for k in lens if k >= 2]
    out["burst"] = {
        "p_gap_le_2s": round(sum(g <= 2 for g in gaps) / n, 4),
        "p_next_gap_le_2s_given_this": round(cont / max(1, den), 4),
        "run_throughs": len(multi), "length": quantiles(multi, (0.5, 0.75, 0.9, 0.95)),
        "share_of_runs_in_run_throughs": round(sum(multi) / sum(lens), 4),
    }

    def rel(r) -> str:
        if r["same_as_prev"]:
            return "same cell"
        d = r["d_pos"]
        return "unknown" if d is None else "cell below" if d == 1 else "further down" if d > 1 else "above / other"

    out["next_cell"] = {k: round(c / n, 4) for k, c in Counter(rel(r) for r in tr).most_common()}
    short = [r for r in tr if 0 < r["idle_s"] <= 2]
    out["next_cell_gap_0_to_2s"] = {k: round(c / len(short), 4) for k, c in Counter(rel(r) for r in short).most_common()}
    ed = [r for r in tr if r["kind"] == "edited"]
    out["edited_run_is_same_cell_as_previous"] = round(sum(r["same_as_prev"] for r in ed) / max(1, len(ed)), 4)
    # the eviction trade
    out["p_runs_again_within"] = {
        f"idle_{t}s": dict({f"{w}s": round(sum(1 for g in gaps if t < g <= t + w) / max(1, sum(1 for g in gaps if g > t)), 3)
                            for w in HORIZONS}, share_idle_longer=round(sum(1 for g in gaps if g > t) / n, 3))
        for t in IDLE_T}
    lead = [EDIT_FRAC * r["idle_s"] for r in tr if r["kind"] in ("edited", "new")]
    out["edit_lead_s"] = quantiles(lead, (0.25, 0.5, 0.75, 0.9))
    out["p_prefetched_run_within"] = {f"{w}s": round(sum(1 for x in lead if x <= w) / len(lead), 3) for w in HORIZONS}
    return out


def show(s: dict) -> None:
    print(f"{s['runs']} runs, {s['sessions']} sessions, {s['users']} users")
    print("kinds:", "  ".join(f"{k} {v:.0%}" for k, v in s["kinds"].items()),
          f"  -> no edit to see before {s['unedited_share']:.0%} of runs")
    print("gap before a run (s):", s["gap_s"])
    for k, q in s["gap_s_by_kind"].items():
        print(f"   {k:9s}", q)
    print(f"requested while the previous cell still ran: {s['p_gap_zero']:.0%}; within 2 s of it ending: "
          f"{s['p_gap_0_to_2s']:.0%}")
    print(f"unedited share: {s['unedited_share_gap_le_2s']:.0%} of runs within 2 s, "
          f"{s['unedited_share_gap_gt_15s']:.0%} of runs after more than 15 s")
    b = s["burst"]
    print(f"bursts persist: P(next gap <= 2 s | this gap <= 2 s) = {b['p_next_gap_le_2s_given_this']:.2f} "
          f"(base rate {b['p_gap_le_2s']:.2f}); {b['run_throughs']} run-throughs, length {b['length']}, "
          f"{b['share_of_runs_in_run_throughs']:.0%} of runs")
    print("next cell:", s["next_cell"], "| after a gap of 0-2 s:", s["next_cell_gap_0_to_2s"])
    print(f"an edited run re-runs the cell that ran just before it {s['edited_run_is_same_cell_as_previous']:.0%} of the time")
    print("\nP(session runs again within W | its worker has been idle t)")
    print("   idle t " + "".join(f"{'W=' + str(w) + 's':>8s}" for w in HORIZONS) + "   share of gaps > t")
    for t in IDLE_T:
        row = s["p_runs_again_within"][f"idle_{t}s"]
        print(f"   {t:5d}s " + "".join(f"{row[f'{w}s']:8.2f}" for w in HORIZONS) + f"   {row['share_idle_longer']:.2f}")
    print("P(a prefetched run arrives within W of its prefetch):",
          "  ".join(f"W={k} {v:.2f}" for k, v in s["p_prefetched_run_within"].items()),
          f"(edit lead = {EDIT_FRAC} x gap: {s['edit_lead_s']})")


def figure(rows: list, s: dict, path: str) -> None:
    sys.path.insert(0, os.path.join(ROOT, "eval"))
    import plotstyle as ps
    import matplotlib.pyplot as plt
    ps.setup()
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.8))
    # (a) CDF of the gap before a run, edited/new against unchanged
    for kinds, color, label in ((("edited", "new"), ps.SLOTS[0], "edited or new cell (prefetch can see it)"),
                                (("rerun", "first_old"), ps.SLOTS[1], "unchanged cell (no edit, no prefetch)")):
        xs = sorted(max(r["idle_s"], 0.05) for r in rows if r["idle_s"] is not None and r["kind"] in kinds)
        a.plot(xs, [(i + 1) / len(xs) for i in range(len(xs))], color=color, label=label)
    a.set_xscale("log")
    a.set_xlim(0.05, 1000)
    a.set_xticks([0.1, 1, 10, 100, 1000])
    a.set_xticklabels(["0.1", "1", "10", "100", "1000"])
    a.set_xlabel("seconds from the session's previous cell ending to this run (log)")
    a.set_ylabel("share of runs")
    a.legend(loc="lower right")
    ps.title(a, "Unchanged cells are re-run in bursts", "gaps of 0 (requested while the previous cell ran) drawn at 0.05 s")
    # (b) the eviction trade at a 10 s horizon
    ts = [t for t in IDLE_T]
    ys = [s["p_runs_again_within"][f"idle_{t}s"]["10s"] for t in ts]
    xs = [max(t, 1) for t in ts]
    ps.line(b, xs, ys, ps.SLOTS[1], label="idle session runs again within 10 s")
    b.axhline(s["p_prefetched_run_within"]["10s"], color=ps.SLOTS[0], lw=2.0,
              label="a prefetched run arrives within 10 s")
    b.set_xscale("log")
    b.set_xticks(xs)
    b.set_xticklabels(["0"] + [str(t) for t in ts[1:]])
    b.set_ylim(0, 0.6)
    b.set_xlabel("seconds the worker has been idle")
    b.set_ylabel("probability")
    b.legend(loc="upper right")
    ps.title(b, "Whose worker is worth more?", "evicting a just-idle worker for a prefetch is a coin flip")
    ps.save(fig, path)
    print(f"figure -> {path}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=os.path.join(ROOT, "data", "june_runs.jsonl"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "june_stats.json"))
    ap.add_argument("--figure", action="store_true")
    args = ap.parse_args(argv)
    with open(args.runs) as fh:
        rows = [json.loads(ln) for ln in fh if ln.strip()]
    s = analyze(rows)
    show(s)
    with open(args.out, "w") as fh:
        json.dump(s, fh, indent=2)
    print(f"\nstats -> {args.out}")
    if args.figure:
        figure(rows, s, os.path.join(ROOT, "report", "figures", "june_rhythm.png"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
