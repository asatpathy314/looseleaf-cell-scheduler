"""Scheduling policies.

A policy is a pure object over ``model.SchedState``: it orders pending
requests, picks a host and (if needed) an eviction victim, and decides
whether a prefetch may consume capacity. It never mutates state, so the
same classes can back the simulator and the backend's admission queue.

Policies:
  default   LooseLeaf today: no queue, admit on arrival or fail
  fifo      arrival order
  sjf       predicted shortest-job-first (pluggable predictor)
  fair      least attained GPU-seconds per user first
  priority  static per-user priority, FIFO within a class
  aware     LooseLeaf-aware: predicted exec + restoration cost + locality,
            fairness and aging terms, prefetch-usefulness gating,
            victims that avoid sessions with queued runs
"""
from __future__ import annotations

from typing import Optional, Sequence

from looseleaf_sim.model import Decision, Request, SchedState, RUN, PREFETCH


class Policy:
    name = "base"
    queueing = True             # False: admit-or-fail on arrival (no queue)
    prefetch_may_evict = True   # may a prefetch evict an idle worker (when reserve == 0)

    # -- ordering ------------------------------------------------------
    def key(self, req: Request, state: SchedState):
        return (req.arrival, req.rid)

    def order(self, pending: Sequence[Request], state: SchedState) -> list:
        return sorted(pending, key=lambda r: self.key(r, state))

    # -- placement -----------------------------------------------------
    def host_order(self, req: Request, state: SchedState) -> list:
        s = state.sessions.get(req.session)
        home = s.home_host if s else None
        others = sorted((h for h in state.hosts if h != home),
                        key=lambda h: (-state.free_slots(h), h))
        return ([home] if home in state.hosts else []) + others

    def choose_victim(self, req: Request, host_id: str, state: SchedState) -> Optional[str]:
        vs = state.victims(host_id)
        return vs[0].sid if vs else None

    def choose_host(self, req: Request, state: SchedState) -> Optional[Decision]:
        order = self.host_order(req, state)
        may_spawn = req.kind == RUN or state.total_free() > state.reserve
        if may_spawn:
            for h in order:
                if state.free_slots(h) > 0:
                    return Decision(req, h, None, "spawn")
        may_evict = req.kind == RUN or (self.prefetch_may_evict and state.reserve == 0)
        if may_evict:
            for h in order:
                v = self.choose_victim(req, h, state)
                if v is not None:
                    return Decision(req, h, v, "evict")
        return None

    def admit_prefetch(self, d: Decision, state: SchedState) -> bool:
        return True

    # -- the entry point the engine calls -----------------------------
    def next(self, pending: Sequence[Request], state: SchedState) -> Optional[Decision]:
        for req in self.order(pending, state):
            d = self.choose_host(req, state)
            if d is None:
                continue
            if req.kind == PREFETCH and not self.admit_prefetch(d, state):
                continue
            return d
        return None


class DefaultPolicy(Policy):
    """What the dispatcher does now: placement → warm/free/evict, else
    DispatchError. No queue; the engine retries failed runs after a
    user-visible delay."""
    name = "default"
    queueing = False


class FifoPolicy(Policy):
    name = "fifo"


class SjfPolicy(Policy):
    """Predicted shortest-job-first. The predictor lives on the state so
    the engine can feed it completions."""
    name = "sjf"

    def key(self, req: Request, state: SchedState):
        return (state.predicted_exec(req), req.arrival, req.rid)


class FairSharePolicy(Policy):
    """Least-attained-service by GPU-seconds (optionally decayed by the
    engine's half-life). Ties fall back to FIFO."""
    name = "fair"

    def key(self, req: Request, state: SchedState):
        return (state.usage(req.user), req.arrival, req.rid)


class StaticPriorityPolicy(Policy):
    """Higher priority first; FIFO within a priority class."""
    name = "priority"

    def __init__(self, default_priority: int = 0) -> None:
        self.default_priority = default_priority

    def key(self, req: Request, state: SchedState):
        p = state.priority.get(req.user, self.default_priority)
        return (-p, req.arrival, req.rid)


class LooseLeafAwarePolicy(Policy):
    """First cut of the proposal's own policy.

    Ordering score (lower first), runs before prefetches:
        (pred_exec + w_cost * best_start_cost) * (1 + w_fair * usage_norm)
        - w_age * wait
    Placement: the host with the lowest estimated start cost, so a local
    eviction can beat a remote free slot. Victims skip sessions with a
    queued run and prefer the GreedyDual order otherwise. Prefetches
    from users whose speculation rarely turns into runs are not allowed
    to evict, and never dip into the reserve.
    """
    name = "aware"

    def __init__(self, w_cost: float = 1.0, w_fair: float = 0.5, w_age: float = 0.1,
                 min_usefulness_evict: float = 0.5, min_usefulness_spawn: float = 0.25) -> None:
        self.w_cost = w_cost
        self.w_fair = w_fair
        self.w_age = w_age
        self.min_usefulness_evict = min_usefulness_evict
        self.min_usefulness_spawn = min_usefulness_spawn

    def _best_cost(self, req: Request, state: SchedState) -> float:
        best = None
        for h in state.hosts:
            if state.free_slots(h) > 0:
                c = state.start_cost(req, h, evict=False)
            elif state.victims(h):
                c = state.start_cost(req, h, evict=True)
            else:
                continue
            best = c if best is None else min(best, c)
        return best if best is not None else state.start_cost(req, next(iter(state.hosts)), True)

    def key(self, req: Request, state: SchedState):
        pred = state.predicted_exec(req)
        cost = self._best_cost(req, state)
        usages = [state.usage(u) for u in {r.user for r in state.sessions.values()}] or [0.0]
        mean_u = sum(usages) / len(usages)
        usage_norm = state.usage(req.user) / mean_u if mean_u > 0 else 0.0
        wait = state.now - req.first_arrival
        score = (pred + self.w_cost * cost) * (1.0 + self.w_fair * usage_norm) - self.w_age * wait
        return (0 if req.kind == RUN else 1, score, req.arrival, req.rid)

    def choose_victim(self, req: Request, host_id: str, state: SchedState) -> Optional[str]:
        vs = state.victims(host_id)
        for s in vs:
            if s.sid in state.queued_run_sessions:
                continue
            return s.sid
        return None

    def choose_host(self, req: Request, state: SchedState) -> Optional[Decision]:
        best: Optional[Decision] = None
        best_cost = None
        may_spawn = req.kind == RUN or state.total_free() > state.reserve
        may_evict = req.kind == RUN or state.reserve == 0
        for h in state.hosts:
            if may_spawn and state.free_slots(h) > 0:
                d, c = Decision(req, h, None, "spawn"), state.start_cost(req, h, False)
            elif may_evict:
                v = self.choose_victim(req, h, state)
                if v is None:
                    continue
                d, c = Decision(req, h, v, "evict"), state.start_cost(req, h, True)
            else:
                continue
            if best is None or c < best_cost:
                best, best_cost = d, c
        return best

    def admit_prefetch(self, d: Decision, state: SchedState) -> bool:
        u = state.prefetch_usefulness(d.request.user)
        if d.mode == "evict":
            return u >= self.min_usefulness_evict
        return u >= self.min_usefulness_spawn


POLICY_NAMES = ("default", "fifo", "sjf", "fair", "priority", "aware")


def make_policy(name: str, **kw) -> Policy:
    table = {
        "default": DefaultPolicy,
        "fifo": FifoPolicy,
        "sjf": SjfPolicy,
        "fair": FairSharePolicy,
        "priority": StaticPriorityPolicy,
        "aware": LooseLeafAwarePolicy,
    }
    try:
        cls = table[name]
    except KeyError:
        raise ValueError(f"unknown policy {name!r}; choose from {POLICY_NAMES}")
    return cls(**kw)
