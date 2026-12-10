# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""Policy-driven admission queue in front of GPU worker acquisition.

Today a GPU run that finds the pool exhausted fails with
``DispatchError("No GPU containers available")`` and the user re-runs the
cell. With ``LOOSELEAF_SCHED_POLICY`` set to a queueing policy (``fifo``,
``sjf``, ``fair``, ``priority``, ``aware``), such a run waits here
instead, and the scheduling policy from ``looseleaf_sim.policies`` (the
same objects the simulator and the testbed run) decides which waiting run
goes next whenever capacity frees up.

Division of labour:

* this module decides *order* and *admission* (who may try to acquire a
  slot now, and whether a cold prefetch may take capacity at all);
* ``placement.place_gpu`` and GreedyDual still decide *where* and *which
  idle worker to evict*, exactly as before.

Flow for a GPU-targeted run (``dispatcher.acquire_worker``):

1. a session with a warm worker bypasses the queue (the GPU is already
   held by that session);
2. if nothing is queued, try to acquire directly; success is today's path;
3. on exhaustion (or if others are already waiting) the run is enqueued;
   the scheduler loop builds a ``SchedState`` from the pool (free devices,
   per-session BUSY / RESERVED / IDLE, GreedyDual ``L``), asks the policy
   for the next decision, and grants that ticket; the granted run then
   acquires through the normal path. Grants in flight are counted as
   claimed slots so two tickets never race for one free device; a run that
   loses a race anyway is re-queued with its original arrival time;
4. after ``LOOSELEAF_SCHED_QUEUE_TIMEOUT_S`` the run fails with
   ``DispatchError`` as before.

The loop wakes on run completions (``notify``) and polls every
``LOOSELEAF_SCHED_POLL_S`` as a fallback, which also covers capacity freed
by other server processes. Per-user attained GPU time (fair share) and the
runtime predictor's history are kept in-process; with several server
processes each one schedules its own queue (documented limitation).

Environment:
  LOOSELEAF_SCHED_POLICY          default (off) | fifo | sjf | fair | priority | aware
  LOOSELEAF_SCHED_PREDICTOR       ewma (default) | hint | hybrid | learned | class | session_mean
  LOOSELEAF_SCHED_PREFETCH_GATE   native (default) | always | selective | off | paperweight (30 s idle; not yet tested in the backend)
  LOOSELEAF_SCHED_QUEUE_TIMEOUT_S 300
  LOOSELEAF_SCHED_POLL_S          0.2
  LOOSELEAF_SCHED_HALF_LIFE_S     fair-share usage half-life (unset = cumulative)
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import os
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Optional, Protocol

LOGGER = logging.getLogger(__name__)

# DispatchError messages that mean "no capacity right now" (worth queueing)
EXHAUSTION_MARKERS = (
    "No GPU containers available",
    "no GPU host available",
    "GPU placement unavailable",
)


def is_exhaustion(exc: BaseException) -> bool:
    msg = str(exc)
    return any(m in msg for m in EXHAUSTION_MARKERS)


# ----------------------------------------------------------------------
# pool view: what the scheduler needs to know about capacity
# ----------------------------------------------------------------------
class PoolView(Protocol):
    def hosts(self) -> list: ...
    def free(self, host: str) -> int: ...
    def sessions(self, host: str) -> list: ...
    def status(self, host: str, sid: str) -> str: ...          # sim model status constant
    def L(self, host: str, sid: str) -> float: ...
    def last_access(self, host: str, sid: str) -> float: ...
    def has_warm_worker(self, sid: str) -> bool: ...


class RedisPoolView:
    """``PoolView`` over the live per-host ``RedisGpuPool`` objects."""

    def __init__(self, registry: Any = None) -> None:
        if registry is None:
            from looseleaf_backend import host_registry
            registry = host_registry.get_gpu_registry()
        self.reg = registry

    def hosts(self) -> list:
        return list(self.reg.all_hosts())

    def _pool(self, host: str):
        return self.reg.for_host(host)

    def free(self, host: str) -> int:
        return int(self._pool(host).free_gpu_count())

    def sessions(self, host: str) -> list:
        return list(self._pool(host).list_sessions_on_host(host))

    def status(self, host: str, sid: str) -> str:
        from looseleaf_sim.model import BUSY, IDLE, NONE, RESERVED, STARTING
        p = self._pool(host)
        if p.get_transition_state(sid) is not None:
            return STARTING
        cid = p.get_session_container(sid)
        if cid is None:
            return NONE
        name = p.get_container_name(cid)
        if name is not None and p.is_busy(name):
            return BUSY
        return RESERVED if p.is_reserved(sid) else IDLE

    def L(self, host: str, sid: str) -> float:
        v = self._pool(host).compute_L(host, sid)
        return float(v or 0)

    def last_access(self, host: str, sid: str) -> float:
        return float(self._pool(host).get_last_access(sid) or 0.0)

    def has_warm_worker(self, sid: str) -> bool:
        for p in self.reg.all_pools():
            try:
                if p.get_warm_worker(sid) is not None:
                    return True
            except Exception:                                   # noqa: BLE001
                continue
            break                                               # session keys are cross-host
        return False


# ----------------------------------------------------------------------
# the queue
# ----------------------------------------------------------------------
@dataclass
class Ticket:
    req: Any                      # looseleaf_sim.model.Request (kind RUN)
    future: asyncio.Future
    claimed_host: Optional[str] = None


def cell_from_run(run: Any) -> Any:
    """A simulator ``Cell`` for a backend run: identity from the code,
    static class and features from the analyzer-free AST pass."""
    from looseleaf_sim.features import classify, features
    from looseleaf_sim.model import Cell
    code = getattr(run, "code", "") or ""
    chash = hashlib.sha1(code.encode("utf-8", "replace")).hexdigest()[:16]
    cid = getattr(run, "cell_id", None) or chash
    try:
        feats = features(code)
        cls = classify(code)
    except Exception:                                           # noqa: BLE001
        feats, cls = (), "other"
    return Cell(cell_id=str(cid), code_hash=chash, cls=cls, exec_s=0.0, restore_bytes=0, features=feats)


class AdmissionQueue:
    def __init__(self, policy: Any, predictor: Any = None, view: Optional[PoolView] = None, *,
                 timeout_s: float = 300.0, poll_s: float = 0.2, half_life_s: Optional[float] = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        from looseleaf_sim.model import CostModel
        from looseleaf_sim.predictor import EwmaCellPredictor
        self.policy = policy
        self.predictor = predictor if predictor is not None else EwmaCellPredictor()
        self.view = view
        self.timeout_s = timeout_s
        self.poll_s = poll_s
        self.half_life_s = half_life_s
        self.clock = clock
        self.cost = CostModel()
        self.pending: list = []
        self._rid = 0
        self._claims: dict = {}            # host -> grants in flight
        self._users: dict = {}             # sid -> user
        self._usage: dict = {}             # user -> [gpu seconds, stamp]
        self.prefetch_stats: dict = {}     # user -> [followed by a run, issued]
        self._recent_pf: dict = {}         # user -> cell ids prefetched since their last run
        self._wake: Optional[asyncio.Event] = None
        self._task: Optional[asyncio.Task] = None
        self.granted = 0
        self.requeued = 0
        self.timeouts = 0

    @property
    def enabled(self) -> bool:
        return bool(getattr(self.policy, "queueing", False))

    # -- bookkeeping fed by the dispatcher ------------------------------
    def _user(self, run: Any) -> str:
        u = getattr(run, "user", None) or getattr(run, "session_id", "anon")
        self._users[getattr(run, "session_id", u)] = u
        return u

    def usage(self, user: str) -> float:
        rec = self._usage.get(user)
        if rec is None:
            return 0.0
        if self.half_life_s:
            now = self.clock()
            rec[0] *= math.pow(0.5, (now - rec[1]) / self.half_life_s)
            rec[1] = now
        return rec[0]

    def record_completion(self, run: Any, cell: Any, ok: bool, exec_s: float) -> None:
        """A run finished: charge its GPU time, teach the predictor, wake the loop."""
        user = self._user(run)
        if ok and exec_s > 0:
            self.usage(user)
            rec = self._usage.setdefault(user, [0.0, self.clock()])
            rec[0] += exec_s
            rec[1] = self.clock()
            try:
                self.predictor.observe(cell, user, run.session_id, exec_s)
            except Exception:                                   # noqa: BLE001
                LOGGER.debug("predictor.observe failed", exc_info=True)
        self.notify()

    def record_prefetch(self, user: str, cell_id: Optional[str]) -> None:
        st = self.prefetch_stats.setdefault(user, [0, 0])
        st[1] += 1
        if cell_id:
            self._recent_pf.setdefault(user, set()).add(cell_id)

    def _note_run(self, user: str, cell_id: str) -> None:
        recent = self._recent_pf.pop(user, set())
        if cell_id in recent:
            self.prefetch_stats.setdefault(user, [0, 0])[0] += 1

    def notify(self) -> None:
        if self._wake is not None:
            self._wake.set()

    # -- scheduler state --------------------------------------------------
    def state(self) -> Any:
        from looseleaf_sim.model import HostState, SchedState, SessionState
        hosts, sessions = {}, {}
        for h in self.view.hosts():
            sids = self.view.sessions(h)
            held = []
            for sid in sids:
                st = self.view.status(h, sid)
                if st == "none":
                    continue
                held.append(sid)
                sessions[sid] = SessionState(sid=sid, user=self._users.get(sid, sid), home_host=h, worker_host=h,
                                             status=st, loaded_bytes=int(self.view.L(h, sid)),
                                             last_access=self.view.last_access(h, sid))
            free = max(0, self.view.free(h))
            hs = HostState(h, free + len(held))
            hs.sessions.update(held)
            claimed = self._claims.get(h, 0)
            hs.claimed = min(claimed, max(0, hs.slots - len(held)))  # grants not yet visible in Redis
            hosts[h] = hs
        queued = {t.req.session for t in self.pending}
        return SchedState(now=self.clock(), hosts=hosts, sessions=sessions, cost=self.cost,
                          predictor=self.predictor, usage=self.usage, priority={},
                          reserve=0, queued_run_sessions=queued, prefetch_stats=self.prefetch_stats)

    # -- runs ---------------------------------------------------------------
    def _request(self, run: Any, cell: Any) -> Any:
        from looseleaf_sim.model import RUN, Request
        self._rid += 1
        now = self.clock()
        return Request(rid=self._rid, kind=RUN, cell=cell, session=run.session_id, user=self._user(run),
                       arrival=now, first_arrival=now)

    async def acquire(self, run: Any, acquire_fn: Callable[[], Awaitable[Any]]) -> Any:
        """Acquire a GPU worker for ``run`` through the queue. ``acquire_fn``
        is today's route + acquire; it raises ``DispatchError`` when the
        pool is exhausted."""
        from looseleaf_backend.dispatcher import DispatchError
        if not self.enabled:
            return await acquire_fn()
        cell = cell_from_run(run)
        user = self._user(run)
        self._note_run(user, cell.cell_id)
        try:
            if self.view is not None and await asyncio.to_thread(self.view.has_warm_worker, run.session_id):
                return await acquire_fn()                       # warm hit: never queued
        except Exception:                                       # noqa: BLE001
            LOGGER.debug("warm-worker check failed; queueing normally", exc_info=True)
        if not self.pending:
            try:
                return await acquire_fn()
            except DispatchError as exc:
                if not is_exhaustion(exc):
                    raise
        deadline = self.clock() + self.timeout_s
        ticket = self._enqueue(self._request(run, cell))
        while True:
            remaining = deadline - self.clock()
            try:
                await asyncio.wait_for(asyncio.shield(ticket.future), timeout=max(0.0, remaining))
            except asyncio.TimeoutError:
                if ticket in self.pending:
                    self.pending.remove(ticket)
                self._release_claim(ticket)
                self.timeouts += 1
                raise DispatchError(f"no GPU within {self.timeout_s:.0f}s (queued behind {len(self.pending)} runs)")
            try:
                worker = await acquire_fn()
                self._release_claim(ticket)
                return worker
            except DispatchError as exc:
                self._release_claim(ticket)
                if not is_exhaustion(exc) or self.clock() >= deadline:
                    raise
                self.requeued += 1                              # lost a race: keep the arrival time
                ticket = self._enqueue(ticket.req)

    def _enqueue(self, req: Any) -> Ticket:
        loop = asyncio.get_running_loop()
        t = Ticket(req=req, future=loop.create_future())
        self.pending.append(t)
        if self._wake is None:
            self._wake = asyncio.Event()
        if self._task is None or self._task.done():
            self._task = loop.create_task(self._loop())
        self.notify()
        return t

    def _release_claim(self, t: Ticket) -> None:
        if t.claimed_host is not None:
            self._claims[t.claimed_host] = max(0, self._claims.get(t.claimed_host, 0) - 1)
            t.claimed_host = None
            self.notify()

    async def _loop(self) -> None:
        while self.pending:
            try:
                state = await asyncio.to_thread(self.state)
                live = [t for t in self.pending if not t.future.done()]
                d = self.policy.next([t.req for t in live], state) if live else None
            except Exception:                                   # noqa: BLE001
                LOGGER.warning("admission scheduler step failed", exc_info=True)
                d = None
            if d is not None:
                t = next(t for t in self.pending if t.req is d.request)
                self.pending.remove(t)
                t.claimed_host = d.host
                self._claims[d.host] = self._claims.get(d.host, 0) + 1
                self.granted += 1
                if not t.future.done():
                    t.future.set_result(d)
                continue
            self._wake.clear()
            try:
                await asyncio.wait_for(self._wake.wait(), timeout=self.poll_s)
            except asyncio.TimeoutError:
                pass

    # -- prefetches --------------------------------------------------------
    def admit_prefetch(self, session_id: str, user: Optional[str], cell_id: Optional[str]) -> bool:
        """May a cold prefetch for this session take GPU capacity now?
        Uses the policy's placement check and its prefetch gate."""
        from looseleaf_sim.model import PREFETCH, Cell, Request
        user = user or session_id
        self._users[session_id] = user
        if self.view is None:
            return True
        state = self.state()
        cell = Cell(cell_id=str(cell_id or "?"), code_hash=str(cell_id or "?"), cls="other", exec_s=0.0,
                    restore_bytes=0)
        req = Request(rid=-1, kind=PREFETCH, cell=cell, session=session_id, user=user, arrival=state.now)
        d = self.policy.choose_host(req, state)
        return d is not None and self.policy.admit_prefetch(d, state)


# ----------------------------------------------------------------------
# process-wide singleton, configured from the environment
# ----------------------------------------------------------------------
_SINGLETON: Optional[AdmissionQueue] = None
_CONFIGURED = False


def get_admission() -> Optional[AdmissionQueue]:
    """The configured queue, or ``None`` when scheduling is off (the
    default), in which case the dispatcher behaves exactly as before."""
    global _SINGLETON, _CONFIGURED
    if _CONFIGURED:
        return _SINGLETON
    _CONFIGURED = True
    name = os.getenv("LOOSELEAF_SCHED_POLICY", "default").strip().lower()
    if name in ("", "default", "off", "none"):
        return None
    try:
        from looseleaf_sim.policies import make_policy
        from looseleaf_sim.predictor import make_predictor
        from looseleaf_sim.prefetch_gate import make_gate
    except ImportError:
        LOGGER.error("LOOSELEAF_SCHED_POLICY=%s but looseleaf-sim is not installed (pip install -e sim); "
                     "scheduling stays off", name)
        return None
    gate_name = os.getenv("LOOSELEAF_SCHED_PREFETCH_GATE", "native").strip().lower()
    gate = None if gate_name == "native" else make_gate(gate_name)
    policy = make_policy(name, gate=gate)
    try:
        predictor = make_predictor(os.getenv("LOOSELEAF_SCHED_PREDICTOR", "ewma"))
    except Exception as exc:                                    # noqa: BLE001
        LOGGER.warning("scheduler predictor unavailable (%s); using ewma", exc)
        predictor = make_predictor("ewma")
    hl = os.getenv("LOOSELEAF_SCHED_HALF_LIFE_S")
    _SINGLETON = AdmissionQueue(
        policy, predictor, RedisPoolView(),
        timeout_s=float(os.getenv("LOOSELEAF_SCHED_QUEUE_TIMEOUT_S", "300")),
        poll_s=float(os.getenv("LOOSELEAF_SCHED_POLL_S", "0.2")),
        half_life_s=float(hl) if hl else None,
    )
    LOGGER.info("GPU admission queue on: policy=%s gate=%s predictor=%s", name, policy.gate.name,
                getattr(predictor, "name", "?"))
    return _SINGLETON


def reset_admission() -> None:
    """Forget the configured queue (tests, config reload)."""
    global _SINGLETON, _CONFIGURED
    _SINGLETON, _CONFIGURED = None, False
