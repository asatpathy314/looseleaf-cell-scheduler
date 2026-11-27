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
  aware     LooseLeaf-aware (v2): SJF over log-scale buckets of predicted
            slot time (execution + estimated cold-start cost), a starvation
            guard for aged requests, fair-share tie-break inside a bucket,
            cost/locality-aware host choice, selective prefetch admission
  aware_v1  the first LooseLeaf-aware cut shown in the October deck:
            multiplicative cost/fairness score with linear aging

Every policy carries a prefetch gate (``prefetch_gate.py``) deciding
whether a cold prefetch may take capacity; ``make_policy(..., gate=...)``
swaps it, so the gate can be varied with the ordering held fixed.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

from looseleaf_sim.model import Decision, Request, SchedState, RUN, PREFETCH
from looseleaf_sim.prefetch_gate import AlwaysGate, PrefetchGate, SelectiveGate


class Policy:
    name = "base"
    queueing = True             # False: admit-or-fail on arrival (no queue)
    prefetch_may_evict = True   # may a prefetch evict an idle worker (when reserve == 0)
    gate: PrefetchGate = AlwaysGate()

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
        return self.gate.admit(d, state)

    # -- interactive reserve -------------------------------------------
    def held_back(self, req: Request, state: SchedState) -> bool:
        """A run predicted to be long may not take the last
        ``interactive_reserve`` available slots, which stay for short,
        interactive cells (the latency-for-utilization trade)."""
        k = state.interactive_reserve
        if k <= 0 or req.kind != RUN:
            return False
        if state.predicted_exec(req) <= state.long_threshold_s:
            return False
        return state.available_slots() <= k

    # -- the entry point the engine calls -----------------------------
    def next(self, pending: Sequence[Request], state: SchedState) -> Optional[Decision]:
        # nothing can be placed without a free slot or an evictable worker:
        # skip ordering the whole queue (exactly equivalent, much faster in overload)
        if state.total_free() <= 0 and not any(state.victims(h) for h in state.hosts):
            return None
        for req in self.order(pending, state):
            if self.held_back(req, state):
                continue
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


class LooseLeafAwarePolicyV1(Policy):
    """First cut of the proposal's own policy (the October deck's "aware").

    Ordering score (lower first), runs before prefetches:
        (pred_exec + w_cost * best_start_cost) * (1 + w_fair * usage_norm)
        - w_age * wait
    Placement: the host with the lowest estimated start cost, so a local
    eviction can beat a remote free slot. Victims skip sessions with a
    queued run and prefer the GreedyDual order otherwise. Prefetches
    from users whose speculation rarely turns into runs are not allowed
    to evict, and never dip into the reserve.
    """
    name = "aware_v1"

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


def best_start_cost(req: Request, state: SchedState) -> float:
    """Cheapest estimated cold start (eviction + spawn + import + restore)
    over the hosts that can take the request now."""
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


class LooseLeafAwarePolicy(Policy):
    """LooseLeaf-aware policy, v2.

    Ordering (lower first), runs before prefetches, then one of:

    * ``age_mode="threshold"``: requests that have waited longer than
      ``age_factor * eff + age_floor_s`` first (FIFO among them, so nothing
      starves); then SJF on ``eff = predicted execution + w_cost *
      estimated cold-start cost`` quantised into buckets that grow by
      ``bucket_base`` from ``bucket_unit_s`` (``bucket_base <= 1`` means
      exact SJF); inside a bucket the user with less attained GPU time goes
      first (``fair_tiebreak``), then arrival order. Fairness and cost can
      therefore reorder only requests of similar size.
    * ``age_mode="hrrn"``: highest response ratio next, ``(wait + eff) /
      eff``: short cells still go first, but every waiting cell's priority
      grows without bound, so long cells cannot starve and no threshold
      lets a convoy of aged long cells cut in front of short ones.

    Placement picks the host with the lowest estimated start cost, so a
    local eviction can beat a remote free slot. Prefetches pass the
    selective gate by default.
    """
    name = "aware"

    # Defaults chosen on validation seeds (eval/run_experiments.py tune_aware,
    # tune_cap, tune_fair; see the report): cost-aware size in factor-2
    # buckets with a fair-share tie-break, proportional aging (a request is
    # aged once it has waited 8x its estimated size + 30 s, which bounds
    # every cell's slowdown, short or long), and selective prefetch
    # admission. An absolute cap (age_factor=0, age_floor_s=900) bounds the
    # longest wait harder but costs p99; no aging is best on p95 but starves.
    def __init__(self, w_cost: float = 1.0, bucket_base: float = 2.0, bucket_unit_s: float = 0.5,
                 fair_tiebreak: bool = True, age_factor: Optional[float] = 8.0, age_floor_s: float = 30.0,
                 age_mode: str = "threshold", gate: Optional[PrefetchGate] = None) -> None:
        if age_mode not in ("threshold", "hrrn"):
            raise ValueError(f"age_mode must be 'threshold' or 'hrrn', not {age_mode!r}")
        self.age_mode = age_mode
        self.w_cost = w_cost
        self.bucket_base = bucket_base
        self.bucket_unit_s = bucket_unit_s
        self.fair_tiebreak = fair_tiebreak
        self.age_factor = age_factor
        self.age_floor_s = age_floor_s
        self.gate = gate if gate is not None else SelectiveGate()

    def effective_size(self, req: Request, state: SchedState) -> float:
        pred = state.predicted_exec(req)
        return pred + (self.w_cost * best_start_cost(req, state) if self.w_cost else 0.0)

    def _aged(self, req: Request, state: SchedState) -> bool:
        if self.age_mode != "threshold" or self.age_factor is None:
            return False
        wait = state.now - req.first_arrival
        return wait > self.age_factor * self.effective_size(req, state) + self.age_floor_s

    def held_back(self, req: Request, state: SchedState) -> bool:
        """The starvation cap is a hard bound and the interactive reserve a
        soft preference: a request past its cap is never held back."""
        if self._aged(req, state):
            return False
        return super().held_back(req, state)

    def key(self, req: Request, state: SchedState):
        kind = 0 if req.kind == RUN else 1
        eff = self.effective_size(req, state)
        wait = state.now - req.first_arrival
        if self.age_mode == "hrrn":
            fair = state.usage(req.user) if self.fair_tiebreak else 0.0
            return (kind, 1, -(wait + eff) / max(eff, 1e-3), fair, req.first_arrival, req.rid)
        if self.age_factor is not None and wait > self.age_factor * eff + self.age_floor_s:
            return (kind, 0, req.first_arrival, 0.0, req.rid)
        if self.bucket_base and self.bucket_base > 1.0:
            size = math.floor(math.log(max(eff, self.bucket_unit_s) / self.bucket_unit_s, self.bucket_base))
        else:
            size = eff
        fair = state.usage(req.user) if self.fair_tiebreak else 0.0
        return (kind, 1, size, fair, req.first_arrival, req.rid)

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


POLICY_NAMES = ("default", "fifo", "sjf", "fair", "priority", "aware", "aware_v1")


def make_policy(name: str, gate: Optional[PrefetchGate] = None, **kw) -> Policy:
    """Build a policy by name. ``gate`` replaces its prefetch gate (the
    v1 aware policy keeps its own usefulness gating and ignores it)."""
    table = {
        "default": DefaultPolicy,
        "fifo": FifoPolicy,
        "sjf": SjfPolicy,
        "fair": FairSharePolicy,
        "priority": StaticPriorityPolicy,
        "aware": LooseLeafAwarePolicy,
        "aware_v1": LooseLeafAwarePolicyV1,
    }
    try:
        cls = table[name]
    except KeyError:
        raise ValueError(f"unknown policy {name!r}; choose from {POLICY_NAMES}")
    pol = cls(**kw)
    if gate is not None:
        pol.gate = gate
    return pol
