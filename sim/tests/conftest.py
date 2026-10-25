from __future__ import annotations

import pytest

from looseleaf_sim.engine import SimConfig, Simulator
from looseleaf_sim.model import Cell, CostModel, PREFETCH, RUN
from looseleaf_sim.policies import make_policy
from looseleaf_sim.predictor import OraclePredictor
from looseleaf_sim.workload import Workload

MiB = 1 << 20


def cell(cid: str, exec_s: float = 1.0, restore_bytes: int = 100 * MiB,
         import_s: float = 0.0, cls: str = "inference") -> Cell:
    return Cell(cell_id=cid, code_hash=cid, cls=cls, exec_s=exec_s,
                restore_bytes=restore_bytes, import_s=import_s)


class ScriptedWorkload(Workload):
    """Open-loop list of (t, kind, cell, session, user, speculative)."""

    def __init__(self, items):
        self.items = items
        self.done = []

    def start(self, sim):
        for t, kind, c, sid, user, *rest in self.items:
            spec = bool(rest[0]) if rest else False
            req = sim.new_request(kind, c, sid, user, t, speculative=spec)
            sim.schedule_at(t, sim.submit, req)

    def after_run(self, sim, req):
        self.done.append((sim.now, req.rid))


def cost_fast() -> CostModel:
    # 0.4 s spawn, 0.2 s evict, 100 MiB restores in ~0.1 s local
    return CostModel(spawn_s=0.4, evict_s=0.2, restore_bw_local=1e9,
                     restore_bw_remote=0.25e9, restore_overhead_s=0.0,
                     warm_resident_frac=0.5, reserved_ttl_s=600.0)


@pytest.fixture
def build():
    def _build(items, policy="fifo", slots=2, hosts=1, duration=1000.0, **cfg_kw):
        host_tuple = tuple((f"h{i}", slots) for i in range(hosts))
        cfg = SimConfig(hosts=host_tuple, cost=cost_fast(), duration_s=duration,
                        warmup_s=0.0, check_invariants=True, **cfg_kw)
        wl = ScriptedWorkload(items)
        sim = Simulator(cfg, make_policy(policy), wl, predictor=OraclePredictor())
        return sim, wl
    return _build


def runs(result):
    return [r for r in result.requests if r.kind == RUN]


__all__ = ["cell", "ScriptedWorkload", "cost_fast", "runs", "RUN", "PREFETCH"]
