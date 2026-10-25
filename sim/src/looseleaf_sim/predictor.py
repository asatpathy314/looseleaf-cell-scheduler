"""Cell-duration predictors for predicted-shortest-job-first.

Each predictor sees the same signal the backend would have: the cell's
analyzer-visible identity (code hash, class label) and observed
execution times of completed cells. ``OraclePredictor`` is the upper
bound; it reads ground truth and is only meaningful in the simulator.
"""
from __future__ import annotations

from typing import Optional

from looseleaf_sim.model import Cell


class Predictor:
    name = "base"

    def predict(self, cell: Cell, user: str, session: str) -> float:
        raise NotImplementedError

    def observe(self, cell: Cell, user: str, session: str, exec_s: float) -> None:
        pass


class OraclePredictor(Predictor):
    name = "oracle"

    def predict(self, cell: Cell, user: str, session: str) -> float:
        return cell.exec_s


class ConstantPredictor(Predictor):
    """Everything looks the same; SJF degenerates to FIFO."""
    name = "constant"

    def __init__(self, value: float = 5.0) -> None:
        self.value = value

    def predict(self, cell: Cell, user: str, session: str) -> float:
        return self.value


class _RunningMean:
    __slots__ = ("n", "mean")

    def __init__(self) -> None:
        self.n = 0
        self.mean = 0.0

    def add(self, x: float) -> None:
        self.n += 1
        self.mean += (x - self.mean) / self.n


class EwmaCellPredictor(Predictor):
    """EWMA keyed by (user, code_hash). Falls back to the session mean,
    then the global mean, then a fixed prior for never-seen cells.

    This is the predictor the backend can implement directly: the worker
    already emits ``exec_ms`` per cell and the kernel sends the code.
    """
    name = "ewma"

    def __init__(self, alpha: float = 0.5, prior_s: float = 5.0) -> None:
        self.alpha = alpha
        self.prior_s = prior_s
        self._cell: dict[tuple[str, str], float] = {}
        self._session: dict[str, _RunningMean] = {}
        self._global = _RunningMean()

    def predict(self, cell: Cell, user: str, session: str) -> float:
        v = self._cell.get((user, cell.code_hash))
        if v is not None:
            return v
        sm = self._session.get(session)
        if sm is not None and sm.n > 0:
            return sm.mean
        if self._global.n > 0:
            return self._global.mean
        return self.prior_s

    def observe(self, cell: Cell, user: str, session: str, exec_s: float) -> None:
        k = (user, cell.code_hash)
        old = self._cell.get(k)
        self._cell[k] = exec_s if old is None else (self.alpha * exec_s + (1 - self.alpha) * old)
        self._session.setdefault(session, _RunningMean()).add(exec_s)
        self._global.add(exec_s)


class SessionMeanPredictor(Predictor):
    """Mean of the session's past cells; ignores cell identity."""
    name = "session_mean"

    def __init__(self, prior_s: float = 5.0) -> None:
        self.prior_s = prior_s
        self._session: dict[str, _RunningMean] = {}

    def predict(self, cell: Cell, user: str, session: str) -> float:
        sm = self._session.get(session)
        return sm.mean if sm is not None and sm.n > 0 else self.prior_s

    def observe(self, cell: Cell, user: str, session: str, exec_s: float) -> None:
        self._session.setdefault(session, _RunningMean()).add(exec_s)


class ClassPriorPredictor(Predictor):
    """Running mean per static cell class (the analyzer's
    inference/training label). Learns across users."""
    name = "class"

    def __init__(self, prior_s: float = 5.0) -> None:
        self.prior_s = prior_s
        self._cls: dict[str, _RunningMean] = {}

    def predict(self, cell: Cell, user: str, session: str) -> float:
        m = self._cls.get(cell.cls)
        return m.mean if m is not None and m.n > 0 else self.prior_s

    def observe(self, cell: Cell, user: str, session: str, exec_s: float) -> None:
        self._cls.setdefault(cell.cls, _RunningMean()).add(exec_s)


PREDICTORS = {
    "oracle": OraclePredictor,
    "ewma": EwmaCellPredictor,
    "session_mean": SessionMeanPredictor,
    "class": ClassPriorPredictor,
    "constant": ConstantPredictor,
}


def make_predictor(name: Optional[str]) -> Predictor:
    if name is None:
        return EwmaCellPredictor()
    try:
        return PREDICTORS[name]()
    except KeyError:
        raise ValueError(f"unknown predictor {name!r}; choose from {sorted(PREDICTORS)}")
