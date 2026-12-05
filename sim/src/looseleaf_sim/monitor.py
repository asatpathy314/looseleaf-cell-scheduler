"""Monitoring: one event-log format for the simulator and the testbed.

* ``request_rows(result)``: one JSON-able row per request (timestamps,
  placement, cache outcome, prediction), written with ``write_jsonl``.
* ``result_from_rows(rows, ...)``: rebuild a SimResult-compatible object
  from rows, so ``metrics.summarize`` computes identical metrics for a
  testbed log and a simulated run.
* Time series: the engine samples queue lengths and slot states every
  ``SimConfig.monitor_interval_s`` (``SimResult.timeseries``); the
  testbed samples the same fields plus NVML GPU utilization and memory.

Rows carry ``arrival`` (first submission) and ``resubmitted`` (the last
retry's arrival) so retries survive the round trip.
"""
from __future__ import annotations

import json
from typing import Iterable, Optional

from looseleaf_sim.engine import SimConfig, SimResult
from looseleaf_sim.model import Cell, Request

ROW_FIELDS = (
    "rid", "kind", "user", "session", "cell_id", "code_hash", "cls", "exec_s", "cell_restore_bytes",
    "import_s", "arrival", "resubmitted", "admitted", "started", "finished", "warm_hit", "prefetch_hit",
    "cross_host", "evicted_victim", "failed", "dropped", "speculative", "attempts", "restore_s",
    "restore_bytes", "host", "pred_s", "exec_measured_s", "gap_before", "rerun", "hold_hit", "runahead",
    "june_kind",
)


def request_row(r: Request) -> dict:
    return {
        "rid": r.rid, "kind": r.kind, "user": r.user, "session": r.session,
        "cell_id": r.cell.cell_id, "code_hash": r.cell.code_hash, "cls": r.cell.cls,
        "exec_s": r.cell.exec_s, "cell_restore_bytes": r.cell.restore_bytes, "import_s": r.cell.import_s,
        "arrival": r.first_arrival, "resubmitted": r.arrival, "admitted": r.admitted,
        "started": r.started, "finished": r.finished, "warm_hit": r.warm_hit,
        "prefetch_hit": r.prefetch_hit, "cross_host": r.cross_host, "evicted_victim": r.evicted_victim,
        "failed": r.failed, "dropped": r.dropped, "speculative": r.speculative,
        "attempts": r.attempts, "restore_s": r.restore_s, "restore_bytes": r.restore_bytes,
        "host": r.host, "pred_s": r.pred_s,
        "exec_measured_s": getattr(r, "exec_measured_s", None),
        "gap_before": r.gap_before, "rerun": r.rerun, "hold_hit": r.hold_hit, "runahead": r.runahead,
        "june_kind": getattr(r, "june_kind", None),
    }


def request_rows(result) -> list:
    return [request_row(r) for r in result.requests]


def write_jsonl(path: str, rows: Iterable[dict]) -> None:
    with open(path, "w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


def read_jsonl(path: str) -> list:
    with open(path) as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def request_from_row(row: dict) -> Request:
    cell = Cell(cell_id=row["cell_id"], code_hash=row.get("code_hash") or row["cell_id"],
                cls=row.get("cls", "other"), exec_s=float(row.get("exec_s") or 0.0),
                restore_bytes=int(row.get("cell_restore_bytes") or 0),
                import_s=float(row.get("import_s") or 0.0))
    r = Request(rid=int(row["rid"]), kind=row["kind"], cell=cell, session=row["session"],
                user=row["user"], arrival=float(row.get("resubmitted", row["arrival"])),
                speculative=bool(row.get("speculative", False)),
                first_arrival=float(row["arrival"]))
    for k in ("admitted", "started", "finished", "pred_s"):
        v = row.get(k)
        setattr(r, k, None if v is None else float(v))
    for k in ("warm_hit", "prefetch_hit", "cross_host", "evicted_victim", "failed", "dropped",
              "rerun", "hold_hit", "runahead"):
        setattr(r, k, bool(row.get(k, False)))
    gap = row.get("gap_before")
    r.gap_before = None if gap is None else float(gap)
    r.attempts = int(row.get("attempts") or 0)
    r.restore_s = float(row.get("restore_s") or 0.0)
    r.restore_bytes = int(row.get("restore_bytes") or 0)
    r.host = row.get("host")
    return r


def result_from_rows(rows: list, *, hosts: tuple, duration_s: float, warmup_s: float,
                     policy: str, predictor: str, reserve: int = 0, prefetch: bool = True,
                     evictions: int = 0, prefetch_skipped: int = 0, occupancy_slot_s: float = 0.0,
                     timeseries: Optional[list] = None, hold_mode: str = "off", hold_s: float = 2.0,
                     holds: int = 0, hold_hits: int = 0, hold_slot_s: float = 0.0) -> SimResult:
    """A SimResult over logged rows (the testbed's, or a re-loaded sim log).
    Use the *measured* execution time as ``exec_s`` when one was logged, so
    utilization and slowdown reflect what actually ran."""
    reqs = []
    for row in rows:
        row = dict(row)
        if row.get("exec_measured_s") is not None:
            row["exec_s"] = row["exec_measured_s"]
        reqs.append(request_from_row(row))
    cfg = SimConfig(hosts=hosts, duration_s=duration_s, warmup_s=warmup_s, reserve=reserve, prefetch=prefetch,
                    hold_mode=hold_mode, hold_s=hold_s)
    return SimResult(config=cfg, policy=policy, predictor=predictor, requests=reqs, sessions={},
                     hosts={}, occupancy_slot_s=occupancy_slot_s, evictions=evictions,
                     prefetch_skipped=prefetch_skipped, end_time=duration_s, events=len(rows),
                     users=sorted({r.user for r in reqs}), timeseries=timeseries or [],
                     holds=holds, hold_hits=hold_hits, hold_slot_s=hold_slot_s)
