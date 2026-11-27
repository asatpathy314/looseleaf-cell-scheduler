"""Workloads: closed-loop synthetic and corpus-driven generators, and
JSONL trace replay.

Closed loop per user: cell done → think → (edit window opens: prefetch)
→ ``lead`` seconds later the run → wait for completion → repeat. A user
with ``spec_per_min > 0`` also fires speculative prefetches for cells
they never run (the contention experiment in the proposal).

Each user draws from its own random stream (seeded by ``seed`` and the
user's name), and the edit window is drawn whether or not prefetching is
on. Two configurations that differ only in policy or prefetch gate
therefore see the same users doing the same things at the same think
times, which makes paired comparisons tight. (The first version of the
simulator skipped the edit window when prefetch was off, so the "off"
arm offered more load; see the report.)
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

TRAINING_FAMILIES = frozenset({"mlp_train", "cnn_train", "transformer_train", "rnn_train", "helper_train"})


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
    p_edit: float = 0.0             # corpus workload: chance a run follows an edit of loop constants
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
        self.seed = seed
        self.rng = random.Random(seed)                 # notebook construction only
        self.prefetch = prefetch
        self._templates: dict[str, list] = {}
        self._cursor: dict[str, int] = {}
        self._last_done: dict[str, float] = {}
        self._urng: dict[str, random.Random] = {}
        for u in self._profiles:
            self._templates[u.name] = self._build_notebook(u)
            self._cursor[u.name] = 0
            self._last_done[u.name] = 0.0
            self._urng[u.name] = random.Random(f"{seed}:{u.name}")
        self._by_name = {u.name: u for u in self._profiles}

    def profiles(self) -> list:
        return self._profiles

    # -- notebook construction (overridden by CorpusWorkload) -----------
    def _build_notebook(self, u: UserProfile) -> list:
        return [self._template(u, i) for i in range(u.n_cells)]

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

    def _pick_slot(self, u: UserProfile, rng: random.Random) -> int:
        n = len(self._templates[u.name])
        if rng.random() < u.p_jump:
            return rng.randrange(n)
        idx = self._cursor[u.name]
        self._cursor[u.name] = (idx + 1) % n
        return idx

    def _next_template(self, u: UserProfile, rng: random.Random) -> Cell:
        return self._templates[u.name][self._pick_slot(u, rng)]

    def _instance(self, u: UserProfile, tmpl: Cell, rng: random.Random) -> Cell:
        return replace(tmpl, exec_s=tmpl.exec_s * _lognormal(rng, 1.0, u.exec_cv))

    def _notebook_cells(self, u: UserProfile) -> list:
        return self._templates[u.name]

    # -- closed loop ----------------------------------------------------
    def start(self, sim) -> None:
        for u in self._profiles:
            rng = self._urng[u.name]
            self._emit(sim, u, rng.expovariate(1.0 / u.think_mean_s))

    def after_run(self, sim, req) -> None:
        u = self._by_name[req.user]
        self._last_done[u.name] = sim.now
        self._emit(sim, u, sim.now + self._urng[u.name].expovariate(1.0 / u.think_mean_s))

    def _emit(self, sim, u: UserProfile, t: float) -> None:
        rng = self._urng[u.name]
        tmpl = self._next_template(u, rng)
        cell = self._instance(u, tmpl, rng)
        # the edit window is part of the user's behaviour, prefetch or not
        lead = rng.expovariate(1.0 / u.lead_mean_s) if u.lead_mean_s > 0 else 0.0
        if u.spec_per_min > 0:
            tt = self._last_done[u.name]
            others = [c for c in self._notebook_cells(u) if c.cell_id != tmpl.cell_id]
            while others:
                tt += rng.expovariate(u.spec_per_min / 60.0)
                if tt >= t:
                    break
                spec_cell = rng.choice(others)
                if self.prefetch:
                    spec = sim.new_request(PREFETCH, spec_cell, u.sid, u.name, tt, speculative=True)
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


# ----------------------------------------------------------------------
# corpus-driven workload
# ----------------------------------------------------------------------
def load_corpus(path: str, *, max_peak_mb: Optional[float] = None) -> list:
    """Measured cells (``gpu/measure.py`` output) that ran successfully."""
    out = []
    with open(path) as fh:
        for ln in fh:
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("error") or r.get("exec_s") is None:
                continue
            if max_peak_mb is not None and (r.get("peak_mb") or 0) > max_peak_mb:
                continue
            out.append(r)
    return out


class CorpusWorkload(SyntheticWorkload):
    """Closed-loop users whose notebooks are built from measured cells.

    Each user's notebook has ``n_cells`` cells; each cell is a corpus
    template (setup state + a family of variants) drawn from the training
    families with probability ``p_training``. A cell starts on a random
    variant; before a run, with probability ``p_edit`` the user edits its
    loop constants, switching to another variant of the same template:
    the code hash changes, the cell id does not. Execution times are the
    GPU-measured medians times lognormal noise (``exec_cv``); restore and
    def bytes, the static class and the features come from the corpus.
    """

    def __init__(self, cells: list, profiles: list, seed: int = 0, prefetch: bool = True) -> None:
        by_tmpl: dict[str, list] = {}
        for r in cells:
            by_tmpl.setdefault(r["template_id"], []).append(r)
        self._train_t = sorted(t for t, rs in by_tmpl.items() if rs[0]["family"] in TRAINING_FAMILIES)
        self._other_t = sorted(t for t, rs in by_tmpl.items() if rs[0]["family"] not in TRAINING_FAMILIES)
        if not self._train_t and not self._other_t:
            raise ValueError("empty corpus")
        self._by_tmpl = {t: sorted(rs, key=lambda r: r["cell_id"]) for t, rs in by_tmpl.items()}
        self._variant: dict[tuple, int] = {}         # (user, slot) -> variant index
        super().__init__(profiles, seed=seed, prefetch=prefetch)

    def _build_notebook(self, u: UserProfile) -> list:
        slots = []
        for i in range(u.n_cells):
            pool = self._train_t if (self.rng.random() < u.p_training and self._train_t) else (self._other_t or self._train_t)
            tid = self.rng.choice(pool)
            cold = self.rng.random() < u.p_cold_import
            slots.append({"tid": tid, "cold_import": cold})
            self._variant[(u.name, i)] = self.rng.randrange(len(self._by_tmpl[tid]))
        return slots

    def _cell_for(self, u: UserProfile, i: int) -> Cell:
        slot = self._templates[u.name][i]
        rec = self._by_tmpl[slot["tid"]][self._variant[(u.name, i)]]
        return Cell(
            cell_id=f"{u.name}:{i}:{slot['tid']}",
            code_hash=rec["cell_id"],
            cls=rec.get("cls", "other"),
            exec_s=float(rec["exec_s"]),
            restore_bytes=int(rec.get("restore_bytes") or 0),
            import_s=u.import_s if slot["cold_import"] else 0.0,
            defs_bytes=int(rec.get("defs_bytes") or 0),
            features=tuple(rec.get("features") or ()),
            state_key=f"{u.name}:{i}:{slot['tid']}",
        )

    def _next_template(self, u: UserProfile, rng: random.Random) -> Cell:
        i = self._pick_slot(u, rng)
        n_var = len(self._by_tmpl[self._templates[u.name][i]["tid"]])
        if n_var > 1 and rng.random() < u.p_edit:
            cur = self._variant[(u.name, i)]
            nxt = rng.randrange(n_var - 1)
            self._variant[(u.name, i)] = nxt if nxt < cur else nxt + 1
        return self._cell_for(u, i)

    def _notebook_cells(self, u: UserProfile) -> list:
        return [self._cell_for(u, i) for i in range(len(self._templates[u.name]))]


def make_corpus_profiles(n_users: int, *, think_mean_s: float = 20.0, p_training: float = 0.3,
                         spec_users: int = 0, spec_per_min: float = 6.0, n_cells: int = 6,
                         p_edit: float = 0.3, exec_cv: float = 0.05, p_cold_import: float = 0.1,
                         import_s: float = 3.9, heavy_users: int = 0, heavy_p_training: float = 0.8,
                         **kw: Any) -> list:
    """Profiles for ``CorpusWorkload``: shorter notebooks, small run-to-run
    noise (measured CV is a few percent), and edits of loop constants.
    The first ``heavy_users`` ordinary users train much more
    (``heavy_p_training``), for the fairness experiments."""
    out = make_profiles(n_users, think_mean_s=think_mean_s, p_training=p_training,
                        spec_users=spec_users, spec_per_min=spec_per_min, n_cells=n_cells,
                        p_edit=p_edit, exec_cv=exec_cv, p_cold_import=p_cold_import,
                        import_s=import_s, **kw)
    for u in out[:min(heavy_users, n_users)]:
        u.p_training = heavy_p_training
    return out


# ----------------------------------------------------------------------
# trace replay
# ----------------------------------------------------------------------
class TraceWorkload(Workload):
    """Open-loop replay of a JSONL trace. One record per request:

        {"t": 12.5, "user": "alice", "session": "s1", "kind": "run",
         "cell_id": "c3", "code_hash": "ab12", "cls": "inference",
         "exec_s": 1.8, "restore_bytes": 2.1e8, "import_s": 0,
         "defs_bytes": 1e7, "speculative": false, "features": [...]}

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
                defs_bytes=int(r.get("defs_bytes", 0)), features=tuple(r.get("features") or ()),
                state_key=str(r.get("state_key", "")),
            )
            kind = RUN if r.get("kind", "run") == "run" else PREFETCH
            req = sim.new_request(kind, cell, str(r.get("session", user)), user, float(r["t"]),
                                  speculative=bool(r.get("speculative", False)))
            sim.schedule_at(float(r["t"]), sim.submit, req)
