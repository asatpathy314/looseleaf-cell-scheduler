"""The real-time engine against a fake worker pool (no GPU needed).

    python -m pytest -q testbed/test_realtime.py
"""
from __future__ import annotations

import queue
import threading
import time

from looseleaf_sim.engine import SimConfig
from looseleaf_sim.model import Cell, CostModel, PREFETCH, RUN
from looseleaf_sim.policies import make_policy
from looseleaf_sim.predictor import OraclePredictor
from looseleaf_sim.workload import Workload

from testbed.realtime import RealTimeSimulator


class FakePool:
    """Replies after a sleep: assign 10 ms, restore 20 ms, exec = the cell's
    scripted seconds, evict 10 ms. One command at a time per worker."""

    def __init__(self, k: int, done_q: queue.Queue, exec_s: dict) -> None:
        self.qs = [queue.Queue() for _ in range(k)]
        self.done_q = done_q
        self.exec_s = exec_s
        self.log: list = []
        self.busy = [0] * k
        for w in range(k):
            threading.Thread(target=self._pump, args=(w,), daemon=True).start()

    def _pump(self, w: int) -> None:
        while True:
            cmd, cb, args = self.qs[w].get()
            self.busy[w] += 1
            assert self.busy[w] == 1, "two commands at once on one worker"
            op = cmd[0]
            dt = {"assign": 0.01, "restore": 0.02, "evict": 0.01}.get(op, 0.0)
            if op == "exec":
                dt = self.exec_s[cmd[2]]
            time.sleep(dt)
            self.log.append((w, op))
            self.busy[w] -= 1
            self.done_q.put((cb, ({"ok": True, "s": dt},) + args))

    def submit(self, w, cmd, cb, *args):
        self.qs[w].put((cmd, cb, args))


class Script(Workload):
    def __init__(self, items):
        self.items = items

    def start(self, sim):
        for t, kind, c, sid in self.items:
            req = sim.new_request(kind, c, sid, sid, t)
            sim.schedule_at(t, sim.submit, req)


def _cell(cid, key, exec_s):
    return Cell(cell_id=cid, code_hash=cid, cls="inference", exec_s=exec_s, restore_bytes=10**6, state_key=key)


def test_realtime_engine_runs_scripted_load_with_real_threads():
    cells = {f"c{i}": _cell(f"c{i}", f"k{i % 3}", 0.05 + 0.02 * (i % 4)) for i in range(12)}
    items = []
    for i, c in enumerate(cells.values()):
        sid = f"s{i % 5}"
        items.append((0.05 * i, PREFETCH, c, sid))
        items.append((0.05 * i + 0.03, RUN, c, sid))
    done_q: queue.Queue = queue.Queue()
    pool = FakePool(2, done_q, {cid: c.exec_s for cid, c in cells.items()})
    cfg = SimConfig(hosts=(("h0", 2),), cost=CostModel(), duration_s=3.0, warmup_s=0.0, check_invariants=True,
                    monitor_interval_s=0.25)
    sim = RealTimeSimulator(cfg, make_policy("sjf"), Script(items), OraclePredictor(), pool=pool, done_q=done_q,
                            store_path=lambda k: f"/store/{k}", code_of=lambda h: h)
    res = sim.run()
    runs = [r for r in res.requests if r.kind == RUN]
    assert all(r.finished is not None for r in runs), [(r.rid, r.session) for r in runs if r.finished is None]
    assert res.evictions > 0                        # 5 sessions on 2 slots
    assert all(r.exec_measured_s is not None for r in runs)
    ops = [op for _, op in pool.log]
    assert ops.count("exec") == len(runs)          # every run executed exactly once
    assert len(res.timeseries) >= 10
    assert not sim.errors
