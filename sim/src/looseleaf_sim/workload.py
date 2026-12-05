"""Workloads: closed-loop synthetic and corpus-driven generators, JSONL
trace replay, and a JuNE-timed workload (real notebook rhythm over the
measured GPU cells).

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

import hashlib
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


# ----------------------------------------------------------------------
# JuNE-timed workload: real notebook rhythm over measured GPU cells
# ----------------------------------------------------------------------
def load_june_runs(path: str) -> list:
    """Per-run records written by ``eval/june_extract.py``."""
    with open(path) as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def _unit_hash(text: str) -> float:
    """Deterministic uniform [0, 1) from a string (``hash()`` is salted)."""
    return int(hashlib.sha1(text.encode()).hexdigest()[:8], 16) / float(1 << 32)


def june_sessions(runs: list, *, p_gpu: float = 1.0, label_seed: int = 0, max_gap_s: Optional[float] = 600.0,
                  min_runs: int = 30) -> dict:
    """Group JuNE runs into sessions of *GPU-cell* runs.

    JuNE's tasks are CPU data science, so which cells would be GPU cells is
    unknown: each distinct cell is labelled a GPU cell with probability
    ``p_gpu`` (the paper's corpus has a median of 20% GPU cells per
    notebook; 1.0 keeps every cell). A kept run's ``gap`` is the time from
    the previous kept run *finishing* to this one being requested in the
    original session, so it includes whatever CPU cells ran in between; 0
    means it was requested while the previous one was still running.
    """
    by_s: dict = {}
    for r in runs:
        by_s.setdefault(r["session"], []).append(r)
    out: dict = {}
    for sess in sorted(by_s):
        fin = 0.0
        prev_fin: Optional[float] = None
        seq = []
        for r in by_s[sess]:
            start = max(float(r["t"]), fin)
            fin = start + float(r.get("service_s") or 0.0)
            if p_gpu < 1.0 and _unit_hash(f"{label_seed}|{sess}|{r['cell']}") >= p_gpu:
                continue
            gap = 0.0 if prev_fin is None else max(0.0, float(r["t"]) - prev_fin)
            if max_gap_s is not None:
                gap = min(gap, max_gap_s)
            seq.append({"cell": r["cell"], "pos": r.get("pos"), "kind": r["kind"], "gap": gap})
            prev_fin = fin
        if len(seq) >= min_runs:
            out[sess] = seq
    return out


class JuneWorkload(Workload):
    """Closed-loop users who replay the rhythm of real notebook sessions.

    *When* a user runs a cell, *which* cell (the same one again, the one
    below, another), and whether its code changed since its last run come
    from a JuNE session, replayed in a loop from a random starting point.
    *What* the cell costs comes from the GPU-measured corpus. A user's
    notebook holds ``n_cells`` pieces of GPU state (corpus templates, as in
    ``CorpusWorkload``); every JuNE cell of the user reads one of them and
    runs one of that template's variants. An edit switches the variant (new
    code hash, same cell id), a re-run keeps it.

    After a run completes, the next one is requested ``gap`` seconds later
    (the recorded gap; at least ``client_rtt_s``, because the kernel adapter
    sends a queued cell only once the previous one has returned). A run of
    an edited or new cell is preceded by a prefetch, sent ``edit_frac`` of
    the gap before it; JuNE has no keystroke events, and 0.7 puts the
    median edit window at 9 s, the paper's figure. Re-runs of unchanged
    code get no prefetch: nothing was edited, so LooseLeaf's edit trigger
    does not fire.

    Each run carries ``next_hint``, the frontend's guess at the next GPU
    cell: the nearest one below it in the notebook.
    """

    def __init__(self, june_runs: list, cells: list, n_users: int, seed: int = 0, *, prefetch: bool = True,
                 p_gpu: float = 1.0, edit_frac: float = 0.7, client_rtt_s: float = 0.05,
                 max_gap_s: Optional[float] = 600.0, gap_scale: float = 1.0, p_training: float = 0.3,
                 p_cold_import: float = 0.1, import_s: float = 3.9, exec_cv: float = 0.05,
                 n_cells: int = 6, min_runs: int = 30) -> None:
        self.sessions = june_sessions(june_runs, p_gpu=p_gpu, label_seed=seed, max_gap_s=max_gap_s,
                                      min_runs=min_runs)
        if not self.sessions:
            raise ValueError("no JuNE session has enough GPU-cell runs")
        by_tmpl: dict = {}
        for r in cells:
            by_tmpl.setdefault(r["template_id"], []).append(r)
        if not by_tmpl:
            raise ValueError("empty corpus")
        self._by_tmpl = {t: sorted(rs, key=lambda r: r["cell_id"]) for t, rs in by_tmpl.items()}
        self._train_t = sorted(t for t, rs in by_tmpl.items() if rs[0]["family"] in TRAINING_FAMILIES)
        self._other_t = sorted(t for t, rs in by_tmpl.items() if rs[0]["family"] not in TRAINING_FAMILIES)
        self.seed, self.prefetch = seed, prefetch
        self.edit_frac, self.client_rtt_s, self.gap_scale = edit_frac, client_rtt_s, gap_scale
        self.p_training, self.p_cold_import, self.import_s, self.exec_cv = p_training, p_cold_import, import_s, exec_cv
        names = sorted(self.sessions)
        random.Random(f"{seed}:sessions").shuffle(names)
        self._profiles = [UserProfile(name=f"u{i}") for i in range(n_users)]
        self._seq: dict = {}
        self._idx: dict = {}
        self._urng: dict = {}
        self._nb: dict = {}             # user -> [{"tid", "cold"}] the notebook's GPU states
        self._slots: dict = {}          # (user, june cell) -> {"i", "variant"}
        self._pos: dict = {}            # user -> {june cell: last known position}
        self._next_arrival: dict = {}   # session id -> when its next run will be requested
        for i, u in enumerate(self._profiles):
            rng = self._urng[u.name] = random.Random(f"{seed}:{u.name}")
            seq = self.sessions[names[i % len(names)]]
            self._seq[u.name] = seq
            self._idx[u.name] = rng.randrange(len(seq))
            self._pos[u.name] = {}
            nb = []
            for _ in range(max(1, n_cells)):
                train = rng.random() < p_training and self._train_t
                nb.append({"tid": rng.choice(self._train_t if train else (self._other_t or self._train_t)),
                           "cold": rng.random() < p_cold_import})
            self._nb[u.name] = nb
        self._by_name = {u.name: u for u in self._profiles}

    def profiles(self) -> list:
        return self._profiles

    # -- cells -----------------------------------------------------------
    def state_templates(self) -> dict:
        """state key -> corpus template, for every user's notebook (the
        testbed checkpoints these before a run)."""
        return {f"{u}:{i}:{st['tid']}": st["tid"] for u, nb in self._nb.items() for i, st in enumerate(nb)}

    def _slot(self, user: str, jcell: str) -> dict:
        slot = self._slots.get((user, jcell))
        if slot is None:
            rng = random.Random(f"{self.seed}:{user}:{jcell}")
            i = rng.randrange(len(self._nb[user]))
            tid = self._nb[user][i]["tid"]
            slot = self._slots[(user, jcell)] = {"i": i, "tid": tid, "variant": rng.randrange(len(self._by_tmpl[tid])),
                                                 "new": True}
        return slot

    def _cell(self, user: str, jcell: str, noise: float = 1.0) -> Cell:
        slot = self._slot(user, jcell)
        rec = self._by_tmpl[slot["tid"]][slot["variant"]]
        return Cell(cell_id=f"{user}:{jcell}", code_hash=rec["cell_id"], cls=rec.get("cls", "other"),
                    exec_s=float(rec["exec_s"]) * noise, restore_bytes=int(rec.get("restore_bytes") or 0),
                    import_s=self.import_s if self._nb[user][slot["i"]]["cold"] else 0.0,
                    defs_bytes=int(rec.get("defs_bytes") or 0), features=tuple(rec.get("features") or ()),
                    state_key=f"{user}:{slot['i']}:{slot['tid']}")

    def _hint(self, user: str, jcell: str, pos) -> Optional[Cell]:
        """The nearest known GPU cell below ``jcell`` in the notebook."""
        if pos is None:
            return None
        best = None
        for c, p in self._pos[user].items():
            if c != jcell and p is not None and p > pos and (best is None or p < best[0]):
                best = (p, c)
        return self._cell(user, best[1]) if best else None

    # -- closed loop -----------------------------------------------------
    def start(self, sim) -> None:
        for u in self._profiles:
            self._emit(sim, u, self._urng[u.name].uniform(0.0, 30.0), first=True)

    def after_run(self, sim, req) -> None:
        self._emit(sim, self._by_name[req.user], sim.now)

    def peek_next_gap(self, sim, sid: str) -> Optional[float]:
        t = self._next_arrival.get(sid)
        return None if t is None else max(0.0, t - sim.now)

    def _emit(self, sim, u: UserProfile, t_prev: float, first: bool = False) -> None:
        rng = self._urng[u.name]
        seq = self._seq[u.name]
        i = self._idx[u.name]
        self._idx[u.name] = (i + 1) % len(seq)
        r = seq[i]
        slot = self._slot(u.name, r["cell"])
        fresh = slot.pop("new", False)
        kind = r["kind"]
        if fresh:
            # the replay starts mid-session: this user's first run of the cell,
            # whatever the record says about its earlier runs
            kind = {"rerun": "first_old", "edited": "new"}.get(kind, kind)
        elif kind == "edited":
            n_var = len(self._by_tmpl[slot["tid"]])
            if n_var > 1:
                nxt = rng.randrange(n_var - 1)
                slot["variant"] = nxt if nxt < slot["variant"] else nxt + 1
        elif kind in ("new", "first_old"):
            kind = "rerun"                  # the loop came round to a cell this user already ran
        cell = self._cell(u.name, r["cell"], _lognormal(rng, 1.0, self.exec_cv) if self.exec_cv > 0 else 1.0)
        self._pos[u.name][r["cell"]] = r.get("pos")
        gap = 0.0 if first else max(r["gap"] * self.gap_scale, self.client_rtt_s)
        t_run = t_prev + gap
        if self.prefetch and kind in ("edited", "new") and not first:
            lead = self.edit_frac * gap
            if lead > 0:
                pre = sim.new_request(PREFETCH, cell, u.sid, u.name, t_run - lead)
                sim.schedule_at(t_run - lead, sim.submit, pre)
        run = sim.new_request(RUN, cell, u.sid, u.name, t_run)
        run.next_hint = self._hint(u.name, r["cell"], r.get("pos"))
        run.june_kind = kind
        run.june_gap = None if first else r["gap"]
        self._next_arrival[u.sid] = t_run
        sim.schedule_at(t_run, sim.submit, run)
