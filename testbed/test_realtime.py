"""The real-time engine against a fake worker pool (no GPU needed).

    python -m pytest -q testbed/test_realtime.py
"""
from __future__ import annotations

import queue

from looseleaf_sim.engine import SimConfig
from looseleaf_sim.model import Cell, CostModel, PREFETCH, RUN
from looseleaf_sim.policies import make_policy
from looseleaf_sim.predictor import OraclePredictor
from looseleaf_sim.workload import Workload

from testbed.fake import FakePool
from testbed.realtime import RealTimeSimulator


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
