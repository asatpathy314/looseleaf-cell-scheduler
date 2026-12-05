"""Discrete-event simulator for LooseLeaf's GPU admission path.

Models what the dispatcher, pool, and placement do today, with a policy
layer inserted in front of worker acquisition:

  * hosts with a fixed number of GPU slots; one worker per session;
  * a session keeps its slot while warm (IDLE / RESERVED) until evicted,
    exactly like the real pool — cell completion frees nothing;
  * cold start = zygote fork + cold import + restore of the cell's refs
    (local or cross-host bandwidth), warm reuse restores only the
    missing fraction, a completed prefetch for the same cell restores
    nothing;
  * GreedyDual eviction: keep-warm victims before reserved ones, min L
    with LRU tie-break, host clock := L[victim];
  * a run arriving during an in-flight prefetch attaches to it (the
    transition-lock wait); a prefetch arriving during a BUSY worker is
    absorbed;
  * the default policy has no queue: a run that cannot get a slot fails
    (DispatchError) and the user retries after ``retry_delay_s``;
  * residency: a cell with a ``state_key`` restores nothing on a warm
    worker that already holds that state, everything otherwise; cells
    without a key restore ``1 - warm_resident_frac`` of their bytes;
  * optional GPU sharing (``slots_per_gpu > 1``): slots on one GPU execute
    concurrently under processor sharing, each running cell progressing at
    ``s(n) / n`` of its solo speed, where ``s`` is the measured aggregate
    throughput curve ``gpu_share_speedup``. One slot per GPU (the default)
    is the original model, exactly.

The policy only ever sees requests that need a slot. Warm hits bypass
it, because the GPU is already held by that session.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from looseleaf_sim.model import (
    BUSY, EVICTING, IDLE, NONE, PREFETCH, RESERVED, RUN, STARTING, WARMING,
    Cell, CostModel, Decision, HostState, Request, SchedState, SessionState,
)
from looseleaf_sim.policies import Policy
from looseleaf_sim.predictor import EwmaCellPredictor, Predictor
from looseleaf_sim.runahead import RunAhead


@dataclass
class SimConfig:
    hosts: tuple = (("h0", 4),)             # (host_id, slots)
    cost: CostModel = field(default_factory=CostModel)
    reserve: int = 0                        # free slots prefetch may not consume
    prefetch: bool = True                   # edit-window speculation on/off
    duration_s: float = 3600.0
    warmup_s: float = 300.0                 # stats exclude cells submitted before this
    retry_delay_s: float = 5.0              # default policy: user re-runs after an error
    max_retries: int = 20
    queue_timeout_s: Optional[float] = None # queueing policies: give up after this
    usage_half_life_s: Optional[float] = None  # fair share decay (None = cumulative)
    priorities: dict = field(default_factory=dict)
    check_invariants: bool = False
    seed: int = 0
    monitor_interval_s: Optional[float] = None  # sample a time series every N s (None = off)
    slots_per_gpu: int = 1                  # >1: slots time-share a GPU (processor sharing)
    interactive_reserve: int = 0            # available slots long runs may not take
    long_threshold_s: float = 10.0          # predicted exec above this = "long" for the reserve
    gpu_share_speedup: tuple = (1.0,)       # s(n), aggregate throughput of n co-running cells
    hold_mode: str = "off"                  # run-ahead hold after a cell ends (runahead.HOLD_MODES)
    hold_s: float = 2.0                     # how long a held worker stays non-evictable
    hold_gap_s: float = 2.0                 # "burst": the run arrived within this of the previous cell
    runahead_warm: bool = False             # while held, also warm the frontend's next-cell hint
    hold_next_max_s: Optional[float] = None # hold only if the likely next cell is predicted this short
    victim_order: str = "class"             # eviction order: "class" (IDLE before RESERVED) or "recency"

    @property
    def total_slots(self) -> int:
        return sum(n for _, n in self.hosts)

    @property
    def gpus(self) -> int:
        k = max(1, self.slots_per_gpu)
        return sum(-(-n // k) for _, n in self.hosts)


@dataclass
class SimResult:
    config: SimConfig
    policy: str
    predictor: str
    requests: list
    sessions: dict
    hosts: dict
    occupancy_slot_s: float
    evictions: int
    prefetch_skipped: int
    end_time: float
    events: int
    users: list
    timeseries: list = field(default_factory=list)
    holds: int = 0                  # run-ahead holds granted
    hold_hits: int = 0              # ... that the session's next run arrived within
    hold_slot_s: float = 0.0        # slot-seconds spent held
    runahead_warms: int = 0         # next-cell warms issued when a cell ended


class Simulator:
    def __init__(self, cfg: SimConfig, policy: Policy, workload: Any,
                 predictor: Optional[Predictor] = None) -> None:
        self.cfg = cfg
        self.policy = policy
        self.workload = workload
        self.predictor = predictor if predictor is not None else EwmaCellPredictor()
        self.now = 0.0
        self._heap: list = []
        self._seq = 0
        self._rid = 0
        self.pending: list[Request] = []
        self.requests: list[Request] = []
        self.sessions: dict[str, SessionState] = {}
        self.hosts: dict[str, HostState] = {h: HostState(h, n) for h, n in cfg.hosts}
        self._usage: dict[str, list] = {}         # user -> [value, stamp]
        self.prefetch_stats: dict[str, list] = {} # user -> [followed by a run, issued]
        self._last_pf: dict[str, set] = {}        # user -> cell ids prefetched since their last run
        self._inflight: dict[str, Request] = {}
        self._mailbox: dict[str, Request] = {}
        self._wait_evict: dict[str, list] = {}   # sid -> requests waiting for /evict to finish
        self._admitting: dict[str, Request] = {}  # sid -> request admitted, waiting for its victim's /evict
        self._scheduling = False
        self.evictions = 0
        self.prefetch_skipped = 0
        self.events = 0
        self._occ_t = 0.0
        self._occ = 0.0
        self.runs_done = 0
        self.timeseries: list = []
        self._ps = cfg.slots_per_gpu > 1
        self._ps_run: dict = {h: {} for h in self.hosts}     # host -> rid -> [req, session, remaining work]
        self._ps_t: dict = {h: 0.0 for h in self.hosts}
        self._ps_ver: dict = {}                             # rid -> completion-event version
        self.runahead = RunAhead(cfg.hold_mode, cfg.hold_s, cfg.hold_gap_s, cfg.hold_next_max_s)
        self.runahead_warms = 0
        self.holds = 0
        self.hold_hits = 0
        self.hold_slot_s = 0.0

    # ------------------------------------------------------------------
    # public API used by workloads
    # ------------------------------------------------------------------
    def schedule_at(self, t: float, fn: Callable, *args: Any) -> None:
        self._seq += 1
        heapq.heappush(self._heap, (t, self._seq, fn, args))

    def new_request(self, kind: str, cell: Cell, session: str, user: str,
                    t: float, speculative: bool = False) -> Request:
        self._rid += 1
        req = Request(rid=self._rid, kind=kind, cell=cell, session=session,
                      user=user, arrival=t, speculative=speculative)
        self.requests.append(req)
        return req

    def session(self, sid: str, user: str) -> SessionState:
        s = self.sessions.get(sid)
        if s is None:
            s = self.sessions[sid] = SessionState(sid=sid, user=user)
        return s

    def run(self) -> SimResult:
        self.workload.start(self)
        if self.cfg.monitor_interval_s:
            self.schedule_at(0.0, self._sample)
        while self._heap and self._heap[0][0] <= self.cfg.duration_s:
            t, _, fn, args = heapq.heappop(self._heap)
            self.now = t
            fn(*args)
            self.events += 1
            if self.cfg.check_invariants:
                self._check()
        self.now = self.cfg.duration_s
        self._occ_update()
        users = sorted({r.user for r in self.requests})
        return SimResult(
            config=self.cfg, policy=self.policy.name,
            predictor=getattr(self.predictor, "name", "?"),
            requests=self.requests, sessions=self.sessions, hosts=self.hosts,
            occupancy_slot_s=self._occ, evictions=self.evictions,
            prefetch_skipped=self.prefetch_skipped, end_time=self.now,
            events=self.events, users=users, timeseries=self.timeseries,
            holds=self.holds, hold_hits=self.hold_hits, hold_slot_s=self.hold_slot_s, runahead_warms=self.runahead_warms,
        )

    # ------------------------------------------------------------------
    # arrivals
    # ------------------------------------------------------------------
    def submit(self, req: Request) -> None:
        s = self.session(req.session, req.user)
        if req.kind == PREFETCH and not self.cfg.prefetch and not req.runahead:
            req.dropped = True
            return
        if req.attempts == 0:                      # first submission only
            if req.kind == PREFETCH:
                if not req.runahead:               # usefulness statistics are about edit prefetches
                    self._pf(req.user)[1] += 1
                    self._last_pf.setdefault(req.user, set()).add(req.cell.cell_id)
            else:
                recent = self._last_pf.pop(req.user, set())
                if req.cell.cell_id in recent:
                    self._pf(req.user)[0] += 1
                req.pred_s = float(self.predictor.predict(req.cell, req.user, req.session))
                if not req.seen:
                    # what the server observes about the session's rhythm (run-ahead);
                    # once, at arrival: a request parked behind an eviction comes back here
                    req.seen = True
                    if s.status in (BUSY, STARTING, WARMING) and (s.status == BUSY or s.pending_run is not None):
                        req.gap_before = 0.0
                    elif s.last_finish is not None:
                        req.gap_before = self.now - s.last_finish
                    req.rerun = s.last_hash.get(req.cell.cell_id) == req.cell.code_hash
        if req.kind == RUN and s.hold_until > self.now:
            # the run the hold was waiting for
            if s.has_worker and s.status != EVICTING:
                req.hold_hit = True
                self.hold_hits += 1
            self.hold_slot_s += self.now - s.hold_start
            s.hold_until = 0.0
        if req.kind == RUN:
            # a run supersedes its session's queued prefetch
            for p in [p for p in self.pending if p.kind == PREFETCH and p.session == req.session]:
                self.pending.remove(p)
                p.dropped = True
        st = s.status
        if st == BUSY:
            if req.kind == RUN:
                req.warm_hit = True
                s.run_queue.append(req)
            else:
                req.dropped = True
            return
        if st in (IDLE, RESERVED):
            if req.kind == RUN:
                req.warm_hit = True
                self._run_on_worker(s, req)
            else:
                self._warm_on_worker(s, req)
            return
        if st in (STARTING, WARMING):
            if req.kind == RUN:
                req.warm_hit = True
                if s.pending_run is None:
                    req.admitted = self.now
                    req.host = s.worker_host
                    s.pending_run = req
                else:
                    s.run_queue.append(req)
            elif st == STARTING and s.pending_run is None:
                old = self._mailbox.get(s.sid)
                if old is not None:
                    old.dropped = True
                self._mailbox[s.sid] = req      # mailbox overwrite
            else:
                req.dropped = True              # absorbed by the in-flight warmup
            return
        if st == EVICTING:
            self._wait_evict.setdefault(s.sid, []).append(req)
            return
        if s.sid in self._admitting:
            # already admitted, its slot is being freed by an eviction: treat
            # like STARTING (a run attaches, a prefetch goes to the mailbox)
            # instead of admitting the session a second time
            if req.kind == RUN:
                req.warm_hit = True
                if s.pending_run is None:
                    req.admitted = self.now
                    req.host = self._admitting[s.sid].host
                    s.pending_run = req
                else:
                    s.run_queue.append(req)
            else:
                old = self._mailbox.get(s.sid)
                if old is not None:
                    old.dropped = True
                self._mailbox[s.sid] = req
            return
        # NONE: needs a slot
        if self.policy.queueing:
            self.pending.append(req)
            if self.cfg.queue_timeout_s is not None:
                self.schedule_at(self.now + self.cfg.queue_timeout_s, self._timeout, req)
            self._schedule()
        else:
            d = self.policy.next([req], self._state())
            if d is None:
                self._fail(req)
            else:
                self._apply(d)

    def _timeout(self, req: Request) -> None:
        if req in self.pending and req.admitted is None:
            self.pending.remove(req)
            self._fail(req)

    def _fail(self, req: Request) -> None:
        if req.kind == PREFETCH:
            req.dropped = True
            self.prefetch_skipped += 1
            return
        req.attempts += 1
        if req.attempts <= self.cfg.max_retries:
            self.schedule_at(self.now + self.cfg.retry_delay_s, self._resubmit, req)
        else:
            req.failed = True
            req.finished = self.now
            self.workload.after_run(self, req)

    def _resubmit(self, req: Request) -> None:
        req.arrival = self.now
        self.submit(req)

    # ------------------------------------------------------------------
    # policy loop
    # ------------------------------------------------------------------
    def _state(self) -> SchedState:
        queued = {r.session for r in self.pending if r.kind == RUN}
        return SchedState(
            now=self.now, hosts=self.hosts, sessions=self.sessions, cost=self.cfg.cost,
            predictor=self.predictor, usage=self._usage_get, priority=self.cfg.priorities,
            reserve=self.cfg.reserve, queued_run_sessions=queued,
            prefetch_stats=self.prefetch_stats,
            interactive_reserve=self.cfg.interactive_reserve,
            long_threshold_s=self.cfg.long_threshold_s, victim_order=self.cfg.victim_order,
        )

    def _schedule(self) -> None:
        if self._scheduling:          # re-entered from submit()/_apply(); outer loop continues
            return
        self._scheduling = True
        try:
            while True:
                # requests whose session gained a worker meanwhile are warm hits now
                stale = next((r for r in self.pending if self.sessions[r.session].status != NONE
                              or r.session in self._admitting), None)
                if stale is not None:
                    self.pending.remove(stale)
                    self.submit(stale)
                    continue
                if not self.pending:
                    return
                d = self.policy.next(self.pending, self._state())
                if d is None:
                    return
                self.pending.remove(d.request)
                self._apply(d)
        finally:
            self._scheduling = False

    def _apply(self, d: Decision) -> None:
        req, host = d.request, self.hosts[d.host]
        s = self.session(req.session, req.user)
        if req.admitted is None:
            req.admitted = self.now
        req.host = d.host
        if d.mode == "spawn":
            assert host.free > 0, "spawn without a free slot"
            self._spawn(s, req, host)
            return
        v = self.sessions[d.victim]
        assert v.status in (IDLE, RESERVED), f"victim {v.sid} not evictable ({v.status})"
        req.evicted_victim = True
        self._admitting[s.sid] = req
        self._evict(v, host, then=(s, req))

    # ------------------------------------------------------------------
    # worker lifecycle
    # ------------------------------------------------------------------
    def _slot_take(self, host: HostState, sid: str) -> None:
        self._occ_update()
        host.sessions.add(sid)

    def _slot_give(self, host: HostState, sid: str) -> None:
        self._occ_update()
        host.sessions.discard(sid)

    def _occ_update(self) -> None:
        start = max(self._occ_t, self.cfg.warmup_s)
        if self.now > start:
            used = sum(len(h.sessions) for h in self.hosts.values())
            self._occ += used * (self.now - start)
        self._occ_t = self.now

    def _evict(self, v: SessionState, host: HostState, then=None) -> None:
        self.evictions += 1
        v.status = EVICTING
        host.clock = v.L                      # GreedyDual: clock := L[victim]
        self._slot_give(host, v.sid)          # slot in transit: still counted via `claimed`
        host.claimed += 1
        self.schedule_at(self.now + self.cfg.cost.evict_s, self._evict_done, v, host, then)

    def _evict_done(self, v: SessionState, host: HostState, then) -> None:
        host.claimed -= 1
        v.status = NONE
        v.worker_host = None
        v.loaded_bytes = 0
        v.resident.clear()
        v.prefetched_cell = None
        v.reserved_at = None
        self._mailbox.pop(v.sid, None)
        if then is not None:
            s, req = then
            self._admitting.pop(s.sid, None)
            self._spawn(s, req, host)
        for r in self._wait_evict.pop(v.sid, []):
            self.submit(r)
        self._schedule()

    def _spawn(self, s: SessionState, req: Request, host: HostState) -> None:
        self._slot_take(host, s.sid)
        s.status = STARTING
        s.worker_host = host.host_id
        self._inflight[s.sid] = req
        self.schedule_at(self.now + self.cfg.cost.spawn_s, self._spawn_done, s, req)

    def _spawn_done(self, s: SessionState, req: Request) -> None:
        if s.status != STARTING or self._inflight.get(s.sid) is not req:
            return
        target = s.pending_run or self._mailbox.pop(s.sid, None) or req
        if s.pending_run is not None:
            s.pending_run = None              # the attached run is now the in-flight request
            if req.kind == PREFETCH and req.cell.cell_id == target.cell.cell_id:
                target.prefetch_hit = True    # the prefetch had the spawn in flight already
        if target is not req:
            if target.kind == PREFETCH and target.admitted is None:
                target.admitted = req.admitted
                target.host = req.host
            if req.kind == PREFETCH:
                req.dropped = True
        cross = s.home_host is not None and s.home_host != s.worker_host
        nbytes = target.cell.restore_bytes
        cost = target.cell.import_s + self.cfg.cost.restore_s(nbytes, cross)
        target.cross_host = cross
        self._warm(s, target, cost, nbytes)

    def _warm(self, s: SessionState, req: Request, cost_s: float, nbytes: int) -> None:
        s.status = WARMING
        req.restore_s += cost_s
        req.restore_bytes += nbytes
        self._inflight[s.sid] = req
        self.schedule_at(self.now + cost_s, self._warm_done, s, req, nbytes)

    def _warm_done(self, s: SessionState, req: Request, nbytes: int) -> None:
        if s.status != WARMING or self._inflight.get(s.sid) is not req:
            return
        s.loaded_bytes += nbytes
        if req.cell.state_key:
            s.resident.add(req.cell.state_key)
        if req.kind == RUN:
            self._exec(s, req)
            return
        s.prefetched_cell = req.cell.cell_id
        req.finished = self.now
        pr = s.pending_run
        if pr is not None:
            s.pending_run = None
            self._run_on_worker(s, pr)
            return
        if req.runahead:
            s.status = IDLE                   # opportunistic warm: no reservation, still a first-class victim
            s.reserved_at = None
        else:
            self._set_reserved(s)
        self._schedule()                      # RESERVED workers are second-class victims

    def _set_reserved(self, s: SessionState) -> None:
        s.status = RESERVED
        s.reserved_at = self.now
        s.last_access = self.now
        self.schedule_at(self.now + self.cfg.cost.reserved_ttl_s, self._reserved_expire, s, self.now)

    def _reserved_expire(self, s: SessionState, stamp: float) -> None:
        if s.status == RESERVED and s.reserved_at == stamp:
            s.status = IDLE
            s.reserved_at = None

    def _run_on_worker(self, s: SessionState, req: Request) -> None:
        """A run meets a worker that is IDLE / RESERVED / just warmed."""
        if req.admitted is None:
            req.admitted = self.now
        req.host = s.worker_host
        hit = s.prefetched_cell is not None and s.prefetched_cell == req.cell.cell_id
        req.prefetch_hit = hit
        s.prefetched_cell = None
        s.reserved_at = None
        missing = 0 if hit else self._missing_bytes(s, req.cell)
        if missing > 0:
            self._warm(s, req, self.cfg.cost.restore_s(missing, False), missing)
        else:
            self._exec(s, req)

    def _warm_on_worker(self, s: SessionState, req: Request) -> None:
        """A prefetch meets an IDLE / RESERVED worker: hot-path /warmup."""
        req.admitted = self.now
        req.host = s.worker_host
        if s.prefetched_cell == req.cell.cell_id:
            req.finished = self.now
            self._set_reserved(s)
            return
        missing = self._missing_bytes(s, req.cell)
        self._warm(s, req, self.cfg.cost.restore_s(missing, False), missing)

    def _missing_bytes(self, s: SessionState, cell: Cell) -> int:
        """Bytes a warm worker must still restore for ``cell``."""
        if cell.state_key:
            return 0 if cell.state_key in s.resident else int(cell.restore_bytes)
        return int(cell.restore_bytes * (1.0 - self.cfg.cost.warm_resident_frac))

    def _exec(self, s: SessionState, req: Request) -> None:
        assert req.started is None, f"request {req.rid} executed twice"
        assert s.pending_run is None or s.pending_run is not req, f"request {req.rid} still attached"
        s.status = BUSY
        s.prefetched_cell = None
        s.reserved_at = None
        s.last_access = self.now
        req.started = self.now
        if not self._ps:
            self.schedule_at(self.now + req.cell.exec_s, self._exec_done, s, req)
            return
        h = s.worker_host
        self._ps_advance(h)
        self._ps_run[h][req.rid] = [req, s, req.cell.exec_s]
        self._ps_reschedule(h)

    # -- processor sharing among slots of one GPU ---------------------------
    def _ps_rate(self, host_id: str, n: int) -> float:
        """Per-cell progress rate with ``n`` cells executing on a host."""
        slots = self.hosts[host_id].slots
        gpus = max(1, -(-slots // self.cfg.slots_per_gpu))
        if n <= gpus:
            return 1.0
        m = n / gpus                                   # co-running cells per GPU
        curve = self.cfg.gpu_share_speedup or (1.0,)
        i = int(math.floor(m))
        lo = curve[min(i, len(curve)) - 1]
        hi = curve[min(i + 1, len(curve)) - 1]
        s = lo + (hi - lo) * (m - i)                   # piecewise-linear s(m)
        return max(1e-6, s / m)

    def _ps_advance(self, host_id: str) -> None:
        run = self._ps_run[host_id]
        dt = self.now - self._ps_t[host_id]
        if run and dt > 0:
            r = self._ps_rate(host_id, len(run))
            for e in run.values():
                e[2] = max(0.0, e[2] - dt * r)
        self._ps_t[host_id] = self.now

    def _ps_reschedule(self, host_id: str) -> None:
        run = self._ps_run[host_id]
        if not run:
            return
        r = self._ps_rate(host_id, len(run))
        for rid, e in run.items():
            v = self._ps_ver.get(rid, 0) + 1
            self._ps_ver[rid] = v
            self.schedule_at(self.now + e[2] / r, self._ps_done, host_id, rid, v)

    def _ps_done(self, host_id: str, rid: int, ver: int) -> None:
        if self._ps_ver.get(rid) != ver or rid not in self._ps_run[host_id]:
            return
        self._ps_advance(host_id)
        req, s, _ = self._ps_run[host_id].pop(rid)
        self._ps_ver.pop(rid, None)
        self._exec_done(s, req)
        self._ps_reschedule(host_id)

    def _exec_done(self, s: SessionState, req: Request) -> None:
        req.finished = self.now
        self.runs_done += 1
        s.status = IDLE
        s.loaded_bytes += req.cell.defs_bytes
        s.last_access = self.now
        s.home_host = s.worker_host               # checkpoint committed locally
        if req.cell.state_key:
            s.resident.add(req.cell.state_key)
        s.anchor = self.hosts[s.worker_host].clock  # GreedyDual re-anchor on access
        self._usage_add(req.user, req.cell.exec_s)
        self.predictor.observe(req.cell, req.user, req.session, req.cell.exec_s)
        s.last_finish = self.now
        s.last_hash[req.cell.cell_id] = req.cell.code_hash
        if s.run_queue:
            nxt = s.run_queue.pop(0)
            self._run_on_worker(s, nxt)
        self.workload.after_run(self, req)
        if s.status == IDLE:
            self._maybe_hold(s, req)
            self._maybe_warm_next(s, req)
        self._schedule()                          # an IDLE worker is a new victim (unless held)

    # ------------------------------------------------------------------
    # run-ahead hold
    # ------------------------------------------------------------------
    def _maybe_hold(self, s: SessionState, req: Request) -> None:
        """The cell just ended and the worker is idle: keep it out of the
        victim list for a moment if the session looks mid-burst."""
        peek = getattr(self.workload, "peek_next_gap", None)
        next_gap = peek(self, s.sid) if (peek is not None and self.runahead.mode == "oracle") else None
        pred_next = None
        if self.runahead.next_max_s is not None:
            # the likely next cell: the frontend's hint (the cell below), else this cell again
            nxt = req.next_hint if req.next_hint is not None else req.cell
            pred_next = float(self.predictor.predict(nxt, req.user, req.session))
        h = self.runahead.hold_for(gap=req.gap_before, rerun=req.rerun, next_gap=next_gap, pred_next_s=pred_next)
        if h <= 0:
            return
        s.hold_until = self.now + h
        s.hold_start = self.now
        self.holds += 1
        self.schedule_at(s.hold_until, self._hold_expire, s, s.hold_until)

    def _maybe_warm_next(self, s: SessionState, req: Request) -> None:
        """Run-triggered prefetch: the cell just ended and its worker is
        idle, so restore what the frontend's next-cell hint (the cell below)
        needs onto that worker. Opportunistic: it takes no slot and makes no
        reservation, the worker stays an ordinary eviction candidate."""
        if not self.cfg.runahead_warm or req.next_hint is None:
            return
        if self._missing_bytes(s, req.next_hint) <= 0:
            return
        pre = self.new_request(PREFETCH, req.next_hint, s.sid, req.user, self.now)
        pre.runahead = True
        self.runahead_warms += 1
        self.submit(pre)

    def _hold_expire(self, s: SessionState, stamp: float) -> None:
        if s.hold_until != stamp:
            return                                # the run came, or a newer hold replaced this one
        self.hold_slot_s += self.now - s.hold_start
        s.hold_until = 0.0
        self._schedule()                          # the worker is a victim again

    # ------------------------------------------------------------------
    # monitoring
    # ------------------------------------------------------------------
    def _sample(self) -> None:
        """One row of the monitor time series: queue and slot states."""
        counts = {BUSY: 0, STARTING: 0, WARMING: 0, IDLE: 0, RESERVED: 0}
        for h in self.hosts.values():
            for sid in h.sessions:
                st = self.sessions[sid].status
                if st in counts:
                    counts[st] += 1
        self.timeseries.append({
            "t": self.now,
            "q_runs": sum(1 for r in self.pending if r.kind == RUN),
            "q_prefetch": sum(1 for r in self.pending if r.kind == PREFETCH),
            "busy": counts[BUSY],
            "warming": counts[STARTING] + counts[WARMING],
            "idle": counts[IDLE],
            "reserved": counts[RESERVED],
            "evicting": sum(h.claimed for h in self.hosts.values()),
            "free": sum(h.free for h in self.hosts.values()),
            "evictions": self.evictions,
            "runs_done": self.runs_done,
        })
        nxt = self.now + self.cfg.monitor_interval_s
        if nxt <= self.cfg.duration_s:
            self.schedule_at(nxt, self._sample)

    # ------------------------------------------------------------------
    # accounting
    # ------------------------------------------------------------------
    def _pf(self, user: str) -> list:
        return self.prefetch_stats.setdefault(user, [0, 0])

    def _usage_get(self, user: str) -> float:
        rec = self._usage.get(user)
        if rec is None:
            return 0.0
        hl = self.cfg.usage_half_life_s
        if hl:
            rec[0] *= math.pow(0.5, (self.now - rec[1]) / hl)
            rec[1] = self.now
        return rec[0]

    def _usage_add(self, user: str, x: float) -> None:
        self._usage_get(user)
        rec = self._usage.setdefault(user, [0.0, self.now])
        rec[0] += x
        rec[1] = self.now

    def _check(self) -> None:
        for h in self.hosts.values():
            assert 0 <= h.claimed, f"{h.host_id}: claimed {h.claimed} < 0"
            assert h.used <= h.slots, f"{h.host_id}: used {h.used} > slots {h.slots} at t={self.now}"
            for sid in h.sessions:
                s = self.sessions[sid]
                assert s.has_worker and s.status != EVICTING and s.worker_host == h.host_id, \
                    f"{sid} listed on {h.host_id} but {s.status}/{s.worker_host}"
        for s in self.sessions.values():
            if s.has_worker and s.status != EVICTING:
                assert s.sid in self.hosts[s.worker_host].sessions, f"{s.sid} {s.status} not on {s.worker_host}"
            else:
                assert all(s.sid not in h.sessions for h in self.hosts.values()), f"{s.sid} {s.status} still holds a slot"
        for r in self.pending:
            assert r.admitted is None, f"admitted request {r.rid} still pending"
