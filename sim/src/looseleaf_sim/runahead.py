"""Run-ahead reservation: keep a session's worker across a burst of cells.

LooseLeaf prepares and reserves a worker when an *edit* predicts a run.
Real notebook traces (JuNE; ``eval/june_analyze.py``) show a second
regime that the edit signal never sees: about a third of runs arrive
within two seconds of the session's previous cell finishing, 87% of those
are cells whose code did not change, and such bursts persist (after one
short gap the next gap is short again 72% of the time).

In that regime the worker is already warm; what matters is keeping it.
The pool treats a worker whose cell just finished as the first eviction
candidate, so with a queue in front of the pool a waiting run takes the
slot in the gap between two cells of a burst, and every cell of the burst
then queues and cold-starts.

``RunAhead`` decides, when a cell finishes, how long the session's worker
stays out of the victim list. Like the policies and gates it is a pure
function of what the server already observes:

  gap     seconds between the session's previous cell finishing and this
          run arriving (0 if it arrived while the worker was busy; None
          for the session's first run)
  rerun   the run's code is identical to the cell's previous run

Modes:

  off             today's behaviour: evictable as soon as the cell ends
  always          hold ``hold_s`` after every cell
  burst           hold ``hold_s`` if ``gap <= gap_s`` (the session is mid-burst)
  rerun           hold ``hold_s`` after a run of unchanged code
  burst_or_rerun  either signal
  oracle          hold exactly until the next run if it comes within
                  ``hold_s`` (upper bound; needs the workload's future)
"""
from __future__ import annotations

from typing import Optional

HOLD_MODES = ("off", "always", "burst", "rerun", "burst_or_rerun", "oracle")


class RunAhead:
    def __init__(self, mode: str = "off", hold_s: float = 2.0, gap_s: float = 2.0,
                 next_max_s: Optional[float] = None) -> None:
        if mode not in HOLD_MODES:
            raise ValueError(f"unknown hold mode {mode!r}; choose from {HOLD_MODES}")
        self.mode = mode
        self.hold_s = float(hold_s)
        self.gap_s = float(gap_s)
        self.next_max_s = None if next_max_s is None else float(next_max_s)

    @property
    def name(self) -> str:
        if self.mode == "off":
            return "off"
        short = "" if self.next_max_s is None else f"<={self.next_max_s:g}s"
        return f"{self.mode}:{self.hold_s:g}{short}"

    def hold_for(self, *, gap: Optional[float], rerun: bool, next_gap: Optional[float] = None,
                 pred_next_s: Optional[float] = None) -> float:
        """Seconds to keep the worker non-evictable after its cell ended.

        ``pred_next_s`` is the predicted runtime of the session's likely next
        cell. A held worker lets that cell run ahead of everything queued, so
        with ``next_max_s`` set the hold is given only when the cell is
        predicted short: a short cell jumping the queue is what shortest-job-
        first would do anyway, a long one would make every waiting run pay.
        """
        m = self.mode
        if m == "off" or self.hold_s <= 0:
            return 0.0
        if self.next_max_s is not None and pred_next_s is not None and pred_next_s > self.next_max_s:
            return 0.0
        if m == "always":
            return self.hold_s
        if m == "oracle":
            return next_gap + 1e-6 if next_gap is not None and next_gap <= self.hold_s else 0.0
        in_burst = gap is not None and gap <= self.gap_s
        if m == "burst":
            return self.hold_s if in_burst else 0.0
        if m == "rerun":
            return self.hold_s if rerun else 0.0
        return self.hold_s if (in_burst or rerun) else 0.0     # burst_or_rerun
