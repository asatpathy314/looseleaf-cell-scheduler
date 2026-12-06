"""Prefetch admission, separate from request ordering.

A *cold* prefetch (the session holds no worker) asks the scheduler for a
GPU slot ahead of a run that has not arrived yet: it spawns a worker
into a free slot or evicts an idle one, then holds the slot RESERVED
until the run comes. Hot-path prefetches on a session's own warm worker
never reach the gate, because they consume no capacity.

Gates (the October deck's three arms, holding the ordering fixed):

  off        never admit (the engine drops prefetches at submission)
  always     admit whenever placement finds capacity (LooseLeaf today)
  selective  admit only when demand is low and reuse is likely:
               * no run is waiting in the queue,
               * at most ``max_busy_frac`` of the slots are doing work
                 (executing / starting / warming / mid-eviction),
               * the user's prefetches usually turn into runs
                 (``prefetch_usefulness >= min_usefulness``),
               * an eviction may only displace a keep-warm (IDLE) worker,
                 never another session's prepared (RESERVED) one.

  paperweight
             holds a recently used session's worker in place, the way a
             paperweight holds a loose leaf. Admit when it costs no other
             session anything it is likely to need: into a free slot
             always; by eviction only if the victim is a keep-warm (IDLE)
             worker whose session has been idle for ``min_idle_s``
             (default 30 s). Real notebook traces (JuNE,
             ``eval/june_analyze.py``) put numbers on both sides of that
             trade: a prefetched run arrives within 10 s of its prefetch
             49% of the time, and a session whose last cell ended t seconds
             ago runs again within 10 s with probability 0.46 (t = 0),
             0.31 (10 s), 0.20 (30 s), 0.15 (60 s). Evicting a worker
             that just went idle for a prefetch is a coin flip that costs
             a cold start; evicting one that has been idle for a minute
             is not.

Like the policies, a gate is a pure function of ``SchedState``.
"""
from __future__ import annotations

from typing import Optional

from looseleaf_sim.model import RESERVED, Decision, SchedState


class PrefetchGate:
    name = "base"

    def admit(self, d: Decision, state: SchedState) -> bool:
        raise NotImplementedError


class AlwaysGate(PrefetchGate):
    name = "always"

    def admit(self, d: Decision, state: SchedState) -> bool:
        return True


class OffGate(PrefetchGate):
    name = "off"

    def admit(self, d: Decision, state: SchedState) -> bool:
        return False


class SelectiveGate(PrefetchGate):
    name = "selective"

    def __init__(self, max_busy_frac: float = 0.75, min_usefulness: float = 0.5,
                 require_empty_queue: bool = True, protect_reserved: bool = True) -> None:
        self.max_busy_frac = max_busy_frac
        self.min_usefulness = min_usefulness
        self.require_empty_queue = require_empty_queue
        self.protect_reserved = protect_reserved

    def admit(self, d: Decision, state: SchedState) -> bool:
        if self.require_empty_queue and state.queued_run_sessions:
            return False
        if state.prefetch_usefulness(d.request.user) < self.min_usefulness:
            return False
        total = state.total_slots()
        if total and state.busy_slots() / total > self.max_busy_frac:
            return False
        if self.protect_reserved and d.mode == "evict" and d.victim is not None:
            v = state.sessions.get(d.victim)
            if v is not None and v.status == RESERVED:
                return False
        return True


class PaperweightGate(PrefetchGate):
    name = "paperweight"

    def __init__(self, min_idle_s: float = 30.0) -> None:
        self.min_idle_s = float(min_idle_s)

    def admit(self, d: Decision, state: SchedState) -> bool:
        if d.mode != "evict" or d.victim is None:
            return True                              # a free slot: nobody loses a worker
        v = state.sessions.get(d.victim)
        if v is None:
            return True
        if v.status == RESERVED:
            return False                             # never another session's prepared worker
        return state.now - v.last_access >= self.min_idle_s


GATE_NAMES = ("off", "always", "selective", "paperweight")


def make_gate(name: Optional[str], **kw) -> PrefetchGate:
    if name is None or name == "always":
        return AlwaysGate()
    if name == "off":
        return OffGate()
    if name == "selective":
        return SelectiveGate(**kw)
    if name == "paperweight":
        return PaperweightGate(**kw)
    raise ValueError(f"unknown prefetch gate {name!r}; choose from {GATE_NAMES}")
