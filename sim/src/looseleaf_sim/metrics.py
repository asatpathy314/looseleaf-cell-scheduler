"""Summaries over a SimResult: latency percentiles, utilization,
throughput, demand-normalized fairness, cache hit rates, predictor
accuracy, and monitor time-series averages.

The testbed builds a SimResult-compatible object from its event log
(``monitor.result_from_rows``), so every number here means the same
thing for simulated and measured runs."""
from __future__ import annotations

import math
from typing import Optional

from looseleaf_sim.model import PREFETCH, RUN


def percentile(xs: list, p: float) -> Optional[float]:
    if not xs:
        return None
    ys = sorted(xs)
    k = max(0, min(len(ys) - 1, int(round(p / 100.0 * (len(ys) - 1)))))
    return ys[k]


def mean(xs: list) -> Optional[float]:
    return sum(xs) / len(xs) if xs else None


def spearman(xs: list, ys: list) -> Optional[float]:
    """Rank correlation (average ranks for ties); what SJF ordering needs."""
    n = len(xs)
    if n < 3:
        return None

    def ranks(v):
        order = sorted(range(n), key=lambda i: v[i])
        r = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2.0
            i = j + 1
        return r

    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / n, sum(ry) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = sum((a - mx) ** 2 for a in rx)
    vy = sum((b - my) ** 2 for b in ry)
    return cov / math.sqrt(vx * vy) if vx > 0 and vy > 0 else None


def timeseries_summary(ts: list, slots: int, w0: float, w1: float) -> dict:
    """Time averages of the monitor's samples inside the stats window."""
    rows = [r for r in ts if w0 <= r["t"] <= w1]
    if not rows:
        return {}
    n = len(rows)
    return {
        "q_runs_mean": sum(r["q_runs"] for r in rows) / n,
        "q_runs_max": max(r["q_runs"] for r in rows),
        "q_prefetch_mean": sum(r.get("q_prefetch", 0) for r in rows) / n,
        "busy_frac_mean": sum(r["busy"] for r in rows) / (n * slots) if slots else None,
        "held_idle_frac_mean": sum(r.get("idle", 0) + r.get("reserved", 0) for r in rows) / (n * slots) if slots else None,
        "reserved_frac_mean": sum(r.get("reserved", 0) for r in rows) / (n * slots) if slots else None,
        "free_frac_mean": sum(r.get("free", 0) for r in rows) / (n * slots) if slots else None,
    }


def jain(xs: list) -> Optional[float]:
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    s, s2 = sum(xs), sum(x * x for x in xs)
    return (s * s) / (len(xs) * s2) if s2 > 0 else 1.0


BURST_GAP_S = 2.0      # a run this soon after the session's previous cell ended is "mid-burst"


def burst_summary(done: list, slots: int, span_s: float, result) -> dict:
    """Run-through bursts and the run-ahead hold.

    A *burst run* arrived within ``BURST_GAP_S`` of its session's previous
    cell finishing (0: it was already requested while that cell ran). A
    *burst* is a maximal chain of such runs plus the run that leads it;
    its ``delay`` is the start latency summed over its cells, i.e. how
    much later the run-through finished than it would have on a dedicated
    warm worker. Only chains of two or more cells count.
    """
    def in_burst(r) -> bool:
        g = getattr(r, "gap_before", None)
        return g is not None and g <= BURST_GAP_S

    burst = [r for r in done if in_burst(r)]
    other = [r for r in done if not in_burst(r)]
    by_s: dict = {}
    for r in sorted(done, key=lambda r: r.first_arrival):
        by_s.setdefault(r.session, []).append(r)
    delays, lens = [], []
    for rs in by_s.values():
        chain: list = []
        for r in rs:
            g = getattr(r, "gap_before", None)
            if chain and g is not None and g <= BURST_GAP_S:
                chain.append(r)
                continue
            if len(chain) >= 2:
                delays.append(sum(x.start_latency for x in chain))
                lens.append(len(chain))
            chain = [r]
        if len(chain) >= 2:
            delays.append(sum(x.start_latency for x in chain))
            lens.append(len(chain))
    holds = getattr(result, "holds", 0) or 0
    hits = getattr(result, "hold_hits", 0) or 0
    return {
        "burst_run_frac": (len(burst) / len(done)) if done else None,
        "burst_start_mean": mean([r.start_latency for r in burst]),
        "burst_start_p95": percentile([r.start_latency for r in burst], 95),
        "burst_cold_rate": (sum(1 for r in burst if not r.warm_hit) / len(burst)) if burst else None,
        "other_start_mean": mean([r.start_latency for r in other]),
        "other_start_p95": percentile([r.start_latency for r in other], 95),
        "bursts": len(delays),
        "burst_len_mean": mean(lens),
        "burst_delay_mean": mean(delays),
        "burst_delay_p95": percentile(delays, 95),
        "restore_s_mean": mean([r.restore_s for r in done]),
        "restore_s_p95": percentile([r.restore_s for r in done], 95),
        "runahead_warms": getattr(result, "runahead_warms", 0) or 0,
        "runahead_hit_rate": (sum(1 for r in done if r.prefetch_hit and getattr(r, "june_kind", None)
                                  in ("rerun", "first_old")) / len(done)) if done else None,
        "holds": holds,
        "hold_hits": hits,
        "hold_hit_rate": (hits / holds) if holds else None,
        "hold_slot_frac": (getattr(result, "hold_slot_s", 0.0) or 0.0) / (slots * span_s) if slots and span_s > 0 else None,
    }


def summarize(result) -> dict:
    cfg = result.config
    w0, w1 = cfg.warmup_s, cfg.duration_s
    window = max(1e-9, w1 - w0)
    slots = cfg.total_slots

    runs = [r for r in result.requests if r.kind == RUN and w0 <= r.first_arrival <= w1]
    done = [r for r in runs if r.finished is not None and not r.failed]
    failed = [r for r in runs if r.failed]
    unfinished = [r for r in runs if r.finished is None]
    pf = [r for r in result.requests if r.kind == PREFETCH and w0 <= r.first_arrival <= w1]

    qd = [r.queueing_delay for r in done]
    sl = [r.start_latency for r in done]
    # Censored start latency over *every* run submitted in the window: a run
    # that never started counts its wait so far (a lower bound), an abandoned
    # one its wait until the user gave up. Percentiles over completed runs
    # alone hide starvation (a starved user stops submitting in a closed loop).
    end = result.end_time if getattr(result, "end_time", None) else w1
    cens = []
    for r in runs:
        if r.started is not None:
            cens.append(r.started - r.first_arrival)
        elif r.failed and r.finished is not None:
            cens.append(r.finished - r.first_arrival)
        else:
            cens.append(max(0.0, end - r.first_arrival))
    comp = [r.completion for r in done]
    slow = [r.completion / r.cell.exec_s for r in done if r.cell.exec_s > 0]

    # execution utilization: busy slot-seconds inside the window / capacity
    busy = 0.0
    work = 0.0          # GPU work (solo-speed seconds) inside the window, pro-rated
    for r in result.requests:
        if r.kind == RUN and r.started is not None:
            a = max(r.started, w0)
            end = r.finished if r.finished is not None else w1
            b = min(end, w1)
            busy += max(0.0, b - a)
            span = end - r.started
            if span > 0 and b > a:
                work += r.cell.exec_s * (b - a) / span
    gpus = getattr(cfg, "gpus", slots) or slots

    # fairness: per-user service received / service demanded in the window
    users = sorted({r.user for r in runs})
    per_user = {}
    shares, inv_slow = [], []
    for u in users:
        ur = [r for r in runs if r.user == u]
        ud = [r for r in done if r.user == u]
        demand = sum(r.cell.exec_s for r in ur)
        service = sum(r.cell.exec_s for r in ud)
        us = [r.completion / r.cell.exec_s for r in ud if r.cell.exec_s > 0]
        m_slow = mean(us)
        per_user[u] = {
            "runs": len(ur), "done": len(ud), "failed": sum(1 for r in ur if r.failed),
            "demand_s": demand, "service_s": service,
            "share": (service / demand) if demand > 0 else None,
            "start_p50": percentile([r.start_latency for r in ud], 50),
            "start_p95": percentile([r.start_latency for r in ud], 95),
            "slowdown_mean": m_slow,
        }
        if demand > 0:
            shares.append(service / demand)
        if m_slow:
            inv_slow.append(1.0 / m_slow)

    pf_real = [p for p in pf if not p.speculative]
    pf_hit = sum(1 for r in done if r.prefetch_hit)
    retries = sum(r.attempts for r in runs)

    by_cls = {}
    for r in done:
        by_cls.setdefault(r.cell.cls, []).append(r.start_latency)

    # predictor accuracy, measured on the runs the scheduler actually saw
    pairs = [(r.pred_s, r.cell.exec_s) for r in done
             if getattr(r, "pred_s", None) is not None and r.pred_s > 0 and r.cell.exec_s > 0]
    log_err = [abs(math.log(pp) - math.log(a)) for pp, a in pairs]

    return {
        "policy": result.policy,
        "predictor": result.predictor,
        "users": len(users),
        "users_starved": len(result.users) - len(users),   # submitted nothing in the window
        "slots": slots,
        "reserve": cfg.reserve,
        "prefetch": cfg.prefetch,
        "window_s": window,
        "runs_submitted": len(runs),
        "runs_done": len(done),
        "runs_failed": len(failed),
        "runs_unfinished": len(unfinished),
        "retries": retries,
        "queue_delay_mean": mean(qd),
        "queue_delay_p95": percentile(qd, 95),
        "start_p50": percentile(sl, 50),
        "start_mean": mean(sl),
        "start_p95": percentile(sl, 95),
        "start_p99": percentile(sl, 99),
        "start_max": max(sl) if sl else None,
        "start_p95_all": percentile(cens, 95),
        "start_p99_all": percentile(cens, 99),
        "wait_max_all": max(cens) if cens else None,
        "runs_unstarted": sum(1 for r in runs if r.started is None and not r.failed),
        "queue_delay_p99": percentile(qd, 99),
        "completion_mean": mean(comp),
        "completion_p95": percentile(comp, 95),
        "completion_p99": percentile(comp, 99),
        "start_p95_training": percentile(by_cls.get("training", []), 95),
        "start_p95_inference": percentile(by_cls.get("inference", []), 95),
        "start_p95_other": percentile(by_cls.get("other", []), 95),
        "start_p50_inference": percentile(by_cls.get("inference", []), 50),
        "pred_log_mae": mean(log_err),
        "pred_within_2x": (sum(1 for e in log_err if e <= math.log(2.0)) / len(log_err)) if log_err else None,
        "pred_spearman": spearman([pp for pp, _ in pairs], [a for _, a in pairs]),
        "slowdown_mean": mean(slow),
        "slowdown_p95": percentile(slow, 95),
        "exec_util": busy / (slots * window),
        "gpu_util": work / (gpus * window),
        "occupancy": result.occupancy_slot_s / (slots * window),
        "throughput_per_min": 60.0 * len(done) / window,
        "warm_hit_rate": (sum(1 for r in done if r.warm_hit) / len(done)) if done else None,
        "prefetch_hit_rate": (pf_hit / len(done)) if done else None,
        "prefetch_issued": len(pf),
        "prefetch_speculative": len(pf) - len(pf_real),
        "prefetch_dropped": sum(1 for p in pf if p.dropped),
        "prefetch_skipped": result.prefetch_skipped,
        "cross_host_rate": (sum(1 for r in done if r.cross_host) / len(done)) if done else None,
        "evictions": result.evictions,
        "restore_gb": sum(r.restore_bytes for r in done) / (1 << 30),
        "fairness_jain_share": jain(shares),
        "fairness_jain_slowdown": jain(inv_slow),
        "hold": getattr(cfg, "hold_mode", "off") if getattr(cfg, "hold_mode", "off") == "off"
                else f"{cfg.hold_mode}:{cfg.hold_s:g}",
        **burst_summary(done, slots, max(1e-9, (getattr(result, "end_time", None) or w1)), result),
        **timeseries_summary(getattr(result, "timeseries", None) or [], slots, w0, w1),
        "per_user": per_user,
    }


COLUMNS = [
    ("policy", "policy", "s"), ("users", "users", "d"), ("starv", "users_starved", "d"), ("slots", "slots", "d"),
    ("rsv", "reserve", "d"), ("pf", "prefetch", "b"), ("gate", "gate", "s"), ("pred", "predictor", "s"),
    ("done", "runs_done", "d"), ("fail", "runs_failed", "d"), ("retry", "retries", "d"),
    ("qdelay", "queue_delay_mean", ".2f"), ("p50", "start_p50", ".2f"),
    ("p95", "start_p95", ".2f"), ("p99", "start_p99", ".2f"),
    ("slow", "slowdown_mean", ".2f"), ("util", "exec_util", ".2f"),
    ("occ", "occupancy", ".2f"), ("thr/min", "throughput_per_min", ".1f"),
    ("warm", "warm_hit_rate", ".2f"), ("pfhit", "prefetch_hit_rate", ".2f"),
    ("evict", "evictions", "d"), ("jain", "fairness_jain_share", ".3f"),
    ("jainSD", "fairness_jain_slowdown", ".3f"),
]


def fmt_value(v, spec: str) -> str:
    if v is None:
        return "-"
    if spec == "s":
        return str(v)
    if spec == "b":
        return "on" if v else "off"
    if spec == "d":
        return str(int(v))
    return format(v, spec)


def table(rows: list, columns=COLUMNS) -> str:
    cells = [[fmt_value(r.get(key), spec) for _, key, spec in columns] for r in rows]
    heads = [h for h, _, _ in columns]
    widths = [max(len(h), *(len(c[i]) for c in cells)) if cells else len(h) for i, h in enumerate(heads)]
    line = lambda vals: "  ".join(v.rjust(w) for v, w in zip(vals, widths))  # noqa: E731
    return "\n".join([line(heads)] + [line(c) for c in cells])
