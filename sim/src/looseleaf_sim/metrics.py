"""Summaries over a SimResult: latency percentiles, utilization,
throughput, demand-normalized fairness, cache hit rates."""
from __future__ import annotations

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


def jain(xs: list) -> Optional[float]:
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    s, s2 = sum(xs), sum(x * x for x in xs)
    return (s * s) / (len(xs) * s2) if s2 > 0 else 1.0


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
    comp = [r.completion for r in done]
    slow = [r.completion / r.cell.exec_s for r in done if r.cell.exec_s > 0]

    # execution utilization: busy slot-seconds inside the window / capacity
    busy = 0.0
    for r in result.requests:
        if r.kind == RUN and r.started is not None:
            a = max(r.started, w0)
            b = min(r.finished if r.finished is not None else w1, w1)
            busy += max(0.0, b - a)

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
        "start_p95": percentile(sl, 95),
        "start_p99": percentile(sl, 99),
        "completion_mean": mean(comp),
        "slowdown_mean": mean(slow),
        "slowdown_p95": percentile(slow, 95),
        "exec_util": busy / (slots * window),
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
        "per_user": per_user,
    }


COLUMNS = [
    ("policy", "policy", "s"), ("users", "users", "d"), ("starv", "users_starved", "d"), ("slots", "slots", "d"),
    ("rsv", "reserve", "d"), ("pf", "prefetch", "b"),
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
