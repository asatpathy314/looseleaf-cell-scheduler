"""Data model shared by the policies and the engine.

Everything here is plain dataclasses so ``policies.py`` can be imported
by the backend scheduler later without pulling in the simulator.

Units: time in seconds, sizes in bytes. GreedyDual ``L`` values are in
bytes (``anchor_clock + loaded_bytes``), matching ``gpu_pool.compute_L``.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from typing import Optional

RUN = "run"
PREFETCH = "prefetch"

# Session worker states (mirror the pool's transition states).
NONE = "none"            # no worker
STARTING = "starting"    # zygote fork in flight
WARMING = "warming"      # restore / import in flight
IDLE = "idle"            # keep-warm worker, cell done
RESERVED = "reserved"    # prefetched, awaiting its run
BUSY = "busy"            # executing a cell
EVICTING = "evicting"    # /evict in flight

HAS_WORKER = frozenset({STARTING, WARMING, IDLE, RESERVED, BUSY, EVICTING})


@dataclass(frozen=True)
class Cell:
    """One notebook cell as the analyzer describes it plus ground truth."""
    cell_id: str
    code_hash: str
    cls: str                  # "inference" | "training" | "other"
    exec_s: float             # ground-truth execution time
    restore_bytes: int        # bytes a fresh worker must restore for this cell's refs
    import_s: float = 0.0     # cold import cost when the zygote tree lacks the packages
    defs_bytes: int = 0       # bytes of new state the cell commits
    features: tuple = ()      # static features (``features.FEATURE_NAMES`` order), may be empty
    state_key: str = ""       # identity of the state the cell's refs live in (corpus: its template);
                              # empty = residency modelled by CostModel.warm_resident_frac


@dataclass
class Request:
    rid: int
    kind: str                 # RUN | PREFETCH
    cell: Cell
    session: str
    user: str
    arrival: float            # (re)submission time, used by FIFO ordering
    speculative: bool = False # prefetch never followed by a run
    first_arrival: float = -1.0
    attempts: int = 0
    # filled in by the engine
    admitted: Optional[float] = None   # slot granted or warm worker reused
    started: Optional[float] = None    # execution began
    finished: Optional[float] = None
    warm_hit: bool = False
    prefetch_hit: bool = False
    cross_host: bool = False
    evicted_victim: bool = False
    failed: bool = False               # terminal failure (gave up)
    dropped: bool = False              # prefetch superseded / absorbed / skipped
    restore_s: float = 0.0
    restore_bytes: int = 0
    host: Optional[str] = None
    pred_s: Optional[float] = None     # predicted execution time at first submission (runs)
    # run-ahead (runahead.py)
    gap_before: Optional[float] = None # s since the session's previous cell finished (0 = arrived while busy)
    rerun: bool = False                # same code as this cell's previous run in the session
    hold_hit: bool = False             # arrived while its worker was held for it
    runahead: bool = False             # prefetch issued by the run-ahead rule, not by an edit
    next_hint: Optional[Cell] = None   # frontend's guess at the session's next GPU cell (the cell below)
    seen: bool = False                 # the engine has recorded this request's arrival

    def __post_init__(self) -> None:
        if self.first_arrival < 0:
            self.first_arrival = self.arrival

    @property
    def queueing_delay(self) -> Optional[float]:
        return None if self.admitted is None else self.admitted - self.first_arrival

    @property
    def start_latency(self) -> Optional[float]:
        return None if self.started is None else self.started - self.first_arrival

    @property
    def completion(self) -> Optional[float]:
        return None if self.finished is None else self.finished - self.first_arrival


@dataclass
class SessionState:
    sid: str
    user: str
    home_host: Optional[str] = None     # host holding the checkpoint arena
    worker_host: Optional[str] = None
    status: str = NONE
    loaded_bytes: int = 0               # resident state on the worker
    prefetched_cell: Optional[str] = None
    anchor: float = 0.0                 # GreedyDual anchor clock (bytes)
    last_access: float = 0.0
    reserved_at: Optional[float] = None
    pending_run: Optional[Request] = None     # run attached to an in-flight transition
    run_queue: list = field(default_factory=list)   # runs waiting on a BUSY worker
    resident: set = field(default_factory=set)       # state keys restored or computed on the worker
    hold_until: float = 0.0             # run-ahead: not evictable before this time
    hold_start: float = 0.0
    last_finish: Optional[float] = None # when the session's last cell finished
    last_hash: dict = field(default_factory=dict)   # cell id -> code hash of its last run

    @property
    def L(self) -> float:
        return self.anchor + self.loaded_bytes

    @property
    def has_worker(self) -> bool:
        return self.status in HAS_WORKER


@dataclass
class HostState:
    host_id: str
    slots: int
    clock: float = 0.0                  # GreedyDual clock (bytes)
    sessions: set = field(default_factory=set)   # sids holding a slot (any HAS_WORKER status)
    claimed: int = 0                    # slots promised to an admitted request mid-eviction

    @property
    def used(self) -> int:
        return len(self.sessions) + self.claimed

    @property
    def free(self) -> int:
        return self.slots - self.used


@dataclass
class CostModel:
    """Calibration constants. Defaults are placeholders to be replaced
    with numbers from ``eval_stats`` (fork/warmup/fetch breakdowns)."""
    spawn_s: float = 0.4                # zygote fork → worker ready
    evict_s: float = 0.2                # /evict round trip for an idle worker
    restore_bw_local: float = 2.0e9     # bytes/s, same-host arena restore
    restore_bw_remote: float = 0.5e9    # bytes/s, cross-host pull
    restore_overhead_s: float = 0.05    # per-restore fixed cost
    warm_resident_frac: float = 0.7     # share of a cell's refs already on a warm worker
    reserved_ttl_s: float = 600.0       # LOOSELEAF_GPU_RESERVED_TTL_SECONDS

    def restore_s(self, nbytes: int, cross_host: bool) -> float:
        if nbytes <= 0:
            return 0.0
        bw = self.restore_bw_remote if cross_host else self.restore_bw_local
        return self.restore_overhead_s + nbytes / bw

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "CostModel":
        """Build from a dict; unknown keys (provenance notes) are ignored.
        A ``cost_model`` sub-dict, as written by ``gpu/calibrate.py``, wins."""
        d = d.get("cost_model", d)
        names = {f.name for f in fields(cls)}
        return cls(**{k: float(v) for k, v in d.items() if k in names})

    @classmethod
    def from_json(cls, path: str) -> "CostModel":
        with open(path) as fh:
            return cls.from_dict(json.load(fh))


@dataclass
class Decision:
    """What the policy wants the engine to do for one request."""
    request: Request
    host: str
    victim: Optional[str] = None        # sid to evict first
    mode: str = "spawn"                 # "spawn" | "evict"


class SchedState:
    """Read-only view the engine hands to a policy on every decision."""

    def __init__(self, *, now: float, hosts: dict, sessions: dict, cost: CostModel,
                 predictor, usage, priority: dict, reserve: int,
                 queued_run_sessions: set, prefetch_stats: dict,
                 interactive_reserve: int = 0, long_threshold_s: float = 10.0,
                 victim_order: str = "class") -> None:
        self.victim_order = victim_order   # "class": IDLE before RESERVED; "recency": least recently active first
        self.now = now
        self.hosts = hosts
        self.sessions = sessions
        self.cost = cost
        self.predictor = predictor
        self._usage = usage              # callable user -> gpu-seconds
        self.priority = priority
        self.reserve = reserve
        self.queued_run_sessions = queued_run_sessions
        self.prefetch_stats = prefetch_stats   # user -> [followed by a run, issued]
        self.interactive_reserve = interactive_reserve   # slots long runs may not take
        self.long_threshold_s = long_threshold_s

    # -- capacity ----------------------------------------------------
    def free_slots(self, host_id: str) -> int:
        return self.hosts[host_id].free

    def total_free(self) -> int:
        return sum(h.free for h in self.hosts.values())

    def total_slots(self) -> int:
        return sum(h.slots for h in self.hosts.values())

    def count_status(self, statuses) -> int:
        """Slots held by sessions in any of ``statuses``."""
        n = 0
        for h in self.hosts.values():
            for sid in h.sessions:
                if self.sessions[sid].status in statuses:
                    n += 1
        return n

    def available_slots(self) -> int:
        """Free slots plus slots held by evictable (IDLE / RESERVED) workers."""
        return self.total_free() + sum(len(self.victims(h)) for h in self.hosts)

    def busy_slots(self) -> int:
        """Slots doing work or about to: executing, starting, warming, or
        promised to an admitted request mid-eviction. IDLE and RESERVED
        workers are excluded, since a run may reclaim them."""
        return self.count_status((BUSY, STARTING, WARMING)) + sum(h.claimed for h in self.hosts.values())

    def victims(self, host_id: str) -> list:
        """GreedyDual victim order on a host: keep-warm (IDLE) first by
        ascending L with LRU tie-break, then RESERVED workers; a worker
        under a run-ahead hold is not a victim. Memoized:
        a SchedState is built per decision and never mutated during one."""
        cache = self.__dict__.setdefault("_victims_cache", {})
        hit = cache.get(host_id)
        if hit is not None:
            return hit
        cache[host_id] = out = self._victims(host_id)
        return out

    def _victims(self, host_id: str) -> list:
        idle, reserved = [], []
        for sid in self.hosts[host_id].sessions:
            s = self.sessions[sid]
            if s.hold_until > self.now:        # run-ahead hold: the session is mid-burst
                continue
            if s.status == IDLE:
                idle.append(s)
            elif s.status == RESERVED:
                reserved.append(s)
        if self.victim_order == "recency":
            # one list, least recently active first: a worker reserved by an
            # edit long ago goes before one whose cell ended a moment ago
            return sorted(idle + reserved, key=lambda s: (s.last_access, s.L))
        key = lambda s: (s.L, s.last_access)  # noqa: E731
        idle.sort(key=key)
        reserved.sort(key=key)
        return idle + reserved

    # -- signals -----------------------------------------------------
    def predicted_exec(self, req: Request) -> float:
        return float(self.predictor.predict(req.cell, req.user, req.session))

    def usage(self, user: str) -> float:
        return float(self._usage(user))

    def prefetch_usefulness(self, user: str) -> float:
        """Share of this user's prefetches that were followed by a run of
        the same cell. Measures speculation quality, not scheduler luck."""
        followed, total = self.prefetch_stats.get(user, (0, 0))
        return 1.0 if total < 3 else followed / total

    def start_cost(self, req: Request, host_id: str, evict: bool) -> float:
        """Estimated time from admission to execution start if placed cold
        on ``host_id``. Uses the cell's restore bytes and host locality."""
        s = self.sessions.get(req.session)
        home = s.home_host if s else None
        cross = home is not None and home != host_id
        c = self.cost
        return ((c.evict_s if evict else 0.0) + c.spawn_s + req.cell.import_s
                + c.restore_s(req.cell.restore_bytes, cross))
