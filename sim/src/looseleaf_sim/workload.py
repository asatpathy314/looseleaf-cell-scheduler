"""Workloads: a synthetic closed-loop generator and JSONL trace replay.

Closed loop per user: cell done → think/edit → prefetch arrives →
``lead`` seconds later the run arrives → wait for completion → repeat.
A user with ``spec_per_min > 0`` also fires speculative prefetches for
cells they never run (the contention experiment in the proposal).
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, replace
from typing import Any, Optional

from looseleaf_sim.model import Cell, PREFETCH, RUN

MiB = 1 << 20
GiB = 1 << 30


@dataclass
class UserProfile:
    name: str
    think_mean_s: float = 20.0
    p_training: float = 0.2
    inference_mean_s: float = 2.0
    training_mean_s: float = 60.0
    inference_bytes: int = 200 * MiB
    training_bytes: int = 1 * GiB
    p_cold_import: float = 0.2
    import_s: float = 3.0
    lead_mean_s: float = 5.0        # edit window between prefetch and run
    spec_per_min: float = 0.0       # speculative prefetches per minute (never run)
    n_cells: int = 8                # distinct cells the user cycles through
    p_jump: float = 0.2             # chance to re-run an older cell instead of the next
    exec_cv: float = 0.3            # lognormal sigma for repeated executions
    priority: int = 0
    session: Optional[str] = None

    @property
    def sid(self) -> str:
        return self.session or f"s-{self.name}"


class Workload:
    def start(self, sim) -> None:
        raise NotImplementedError

    def after_run(self, sim, req) -> None:
        pass

    def profiles(self) -> list:
        return []


def _lognormal(rng: random.Random, mean: float, sigma: float) -> float:
    mu = math.log(mean) - sigma * sigma / 2.0
    return rng.lognormvariate(mu, sigma)


class SyntheticWorkload(Workload):
    def __init__(self, profiles: list, seed: int = 0, prefetch: bool = True) -> None:
        self._profiles = list(profiles)
        self.rng = random.Random(seed)
        self.prefetch = prefetch
        self._templates: dict[str, list] = {}
        self._cursor: dict[str, int] = {}
        self._last_done: dict[str, float] = {}
        self._seq = 0
        for u in self._profiles:
            self._templates[u.name] = [self._template(u, i) for i in range(u.n_cells)]
            self._cursor[u.name] = 0
            self._last_done[u.name] = 0.0
        self._by_name = {u.name: u for u in self._profiles}

    def profiles(self) -> list:
        return self._profiles

    def _template(self, u: UserProfile, i: int) -> Cell:
        training = self.rng.random() < u.p_training
        mean = u.training_mean_s if training else u.inference_mean_s
        base_bytes = u.training_bytes if training else u.inference_bytes
        return Cell(
            cell_id=f"{u.name}-c{i}",
            code_hash=f"{u.name}-h{i}",
            cls="training" if training else "inference",
            exec_s=_lognormal(self.rng, mean, 0.5),
            restore_bytes=int(base_bytes * self.rng.uniform(0.5, 1.5)),
            import_s=u.import_s if self.rng.random() < u.p_cold_import else 0.0,
            defs_bytes=int(base_bytes * 0.2),
        )

    def _next_template(self, u: UserProfile) -> Cell:
        ts = self._templates[u.name]
        if self.rng.random() < u.p_jump:
            idx = self.rng.randrange(len(ts))
        else:
            idx = self._cursor[u.name]
            self._cursor[u.name] = (idx + 1) % len(ts)
        return ts[idx]

    def _instance(self, u: UserProfile, tmpl: Cell) -> Cell:
        return replace(tmpl, exec_s=tmpl.exec_s * _lognormal(self.rng, 1.0, u.exec_cv))

    def start(self, sim) -> None:
        for u in self._profiles:
            self._emit(sim, u, self.rng.expovariate(1.0 / u.think_mean_s))

    def after_run(self, sim, req) -> None:
        u = self._by_name[req.user]
        self._last_done[u.name] = sim.now
        self._emit(sim, u, sim.now + self.rng.expovariate(1.0 / u.think_mean_s))

    def _emit(self, sim, u: UserProfile, t: float) -> None:
        tmpl = self._next_template(u)
        cell = self._instance(u, tmpl)
        lead = self.rng.expovariate(1.0 / u.lead_mean_s) if self.prefetch and u.lead_mean_s > 0 else 0.0
        if u.spec_per_min > 0:
            tt = self._last_done[u.name]
            others = [c for c in self._templates[u.name] if c.cell_id != tmpl.cell_id]
            while others:
                tt += self.rng.expovariate(u.spec_per_min / 60.0)
                if tt >= t:
                    break
                spec = sim.new_request(PREFETCH, self.rng.choice(others), u.sid, u.name, tt, speculative=True)
                sim.schedule_at(tt, sim.submit, spec)
        if self.prefetch:
            pre = sim.new_request(PREFETCH, cell, u.sid, u.name, t)
            sim.schedule_at(t, sim.submit, pre)
        run = sim.new_request(RUN, cell, u.sid, u.name, t + lead)
        sim.schedule_at(t + lead, sim.submit, run)


def make_profiles(n_users: int, *, think_mean_s: float = 20.0, p_training: float = 0.2,
                  spec_users: int = 0, spec_per_min: float = 6.0,
                  priorities: Optional[dict] = None, **kw: Any) -> list:
    """``n_users`` ordinary users plus ``spec_users`` speculation-heavy
    ones. Priorities default to alternating 1/0 so the priority policy
    has two classes to separate."""
    out = []
    for i in range(n_users):
        name = f"u{i}"
        p = (priorities or {}).get(name, i % 2)
        out.append(UserProfile(name=name, think_mean_s=think_mean_s, p_training=p_training,
                               priority=p, **kw))
    for j in range(spec_users):
        name = f"spec{j}"
        out.append(UserProfile(name=name, think_mean_s=think_mean_s, p_training=p_training,
                               spec_per_min=spec_per_min, priority=(priorities or {}).get(name, 0), **kw))
    return out


class TraceWorkload(Workload):
    """Open-loop replay of a JSONL trace. One record per request:

        {"t": 12.5, "user": "alice", "session": "s1", "kind": "run",
         "cell_id": "c3", "code_hash": "ab12", "cls": "inference",
         "exec_s": 1.8, "restore_bytes": 2.1e8, "import_s": 0,
         "defs_bytes": 1e7, "speculative": false}

    ``session`` defaults to the user; ``code_hash`` to ``cell_id``.
    """

    def __init__(self, records: list) -> None:
        self.records = sorted(records, key=lambda r: float(r["t"]))
        names = sorted({r["user"] for r in self.records})
        self._profiles = [UserProfile(name=n) for n in names]

    @classmethod
    def load(cls, path: str) -> "TraceWorkload":
        recs = []
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if line and not line.startswith("#"):
                    recs.append(json.loads(line))
        return cls(recs)

    def profiles(self) -> list:
        return self._profiles

    def start(self, sim) -> None:
        for r in self.records:
            user = r["user"]
            cell = Cell(
                cell_id=str(r["cell_id"]), code_hash=str(r.get("code_hash", r["cell_id"])),
                cls=str(r.get("cls", "other")), exec_s=float(r.get("exec_s", 0.0)),
                restore_bytes=int(r.get("restore_bytes", 0)), import_s=float(r.get("import_s", 0.0)),
                defs_bytes=int(r.get("defs_bytes", 0)),
            )
            kind = RUN if r.get("kind", "run") == "run" else PREFETCH
            req = sim.new_request(kind, cell, str(r.get("session", user)), user, float(r["t"]),
                                  speculative=bool(r.get("speculative", False)))
            sim.schedule_at(float(r["t"]), sim.submit, req)
