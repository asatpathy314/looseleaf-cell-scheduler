"""Cell-duration predictors for predicted-shortest-job-first.

Each predictor sees the same signal the backend would have: the cell's
analyzer-visible identity (code hash, class label) and observed
execution times of completed cells. ``OraclePredictor`` is the upper
bound; it reads ground truth and is only meaningful in the simulator.

The static-feature predictors read ``Cell.features`` (``features.py``):

  hint     cell-history EWMA keyed by code hash; when a user edits a cell
           (new code hash, same cell id) it rescales the cell's last
           runtime by the change in loop steps and batch size. This is the
           "loop-steps hint" for predictive SJF.
  learned  a small MLP trained on GPU measurements of the cell corpus
           (``gpu/train_predictor.py``), evaluated in pure Python from
           JSON. Needs no history at all.
  hybrid   ``hint`` whose no-history fallback is ``learned`` instead of
           the session / global mean ("learned+history").
"""
from __future__ import annotations

import json
import math
import os
from typing import Optional

from looseleaf_sim.features import FEATURE_NAMES, iter_total_of, value_of
from looseleaf_sim.model import Cell

DEFAULT_MODEL = os.path.join(os.path.dirname(__file__), "models", "runtime_mlp.json")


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


class LearnedPredictor(Predictor):
    """MLP over standardized static features, predicting log(exec_s).

    The model file holds ``feature_names``, ``mean``, ``std``, optional
    per-feature ``x_min`` / ``x_max`` (inputs are clamped to the training
    range, so the network never extrapolates), and either one list of dense
    ``layers`` (``W`` as out x in, ``b``; ReLU between) or several
    ``members`` (an ensemble, averaged in log space), plus an optional
    ``clip_s`` range. Predictions are cached per code hash, so the
    simulator's SJF key costs a dict lookup after the first call. Cells
    without features get ``prior_s``.

    Out-of-fold mode: with ``LOOSELEAF_RUNTIME_OOF=<csv>:<column>`` set,
    cells listed in that table (the measured corpus, keyed by code hash)
    get the prediction a model made *without* seeing them
    (``gpu/train_predictor.py`` writes ``results/predictor_oof.csv``),
    so simulations over the corpus do not score the model on its training
    data. Cells not in the table use the model.
    """
    name = "learned"

    def __init__(self, path: Optional[str] = None, prior_s: float = 5.0) -> None:
        path = path or os.environ.get("LOOSELEAF_RUNTIME_MODEL") or DEFAULT_MODEL
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"no runtime model at {path}; train one with `python -m gpu.train_predictor`")
        with open(path) as fh:
            m = json.load(fh)
        names = tuple(m["feature_names"])
        if names != FEATURE_NAMES:
            raise ValueError("runtime model was trained on a different feature set; retrain it")
        self.mean = [float(x) for x in m["mean"]]
        self.std = [float(x) if float(x) > 1e-12 else 1.0 for x in m["std"]]
        self.x_min = [float(x) for x in m["x_min"]] if "x_min" in m else None
        self.x_max = [float(x) for x in m["x_max"]] if "x_max" in m else None
        members = m.get("members") or [{"layers": m["layers"]}]
        self.members = [[([list(map(float, row)) for row in L["W"]], list(map(float, L["b"])))
                         for L in mem["layers"]] for mem in members]
        off = m.get("offset_feature")
        self.offset_idx = FEATURE_NAMES.index(off) if off else None
        lo, hi = m.get("clip_s", (0.01, 3600.0))
        self.clip = (float(lo), float(hi))
        self.prior_s = prior_s
        self.meta = {k: v for k, v in m.items() if k not in ("layers", "members", "mean", "std", "x_min", "x_max")}
        self._cache: dict = {}
        self.oof = self._load_oof(os.environ.get("LOOSELEAF_RUNTIME_OOF"))

    @staticmethod
    def _load_oof(spec: Optional[str]) -> dict:
        if not spec:
            return {}
        path, _, col = spec.rpartition(":")
        if not path or not os.path.exists(path):
            raise FileNotFoundError(f"LOOSELEAF_RUNTIME_OOF table not found: {spec}")
        import csv
        with open(path) as fh:
            return {r["cell_id"]: float(r[col]) for r in csv.DictReader(fh) if r.get(col)}

    def forward(self, x: tuple) -> float:
        """log(predicted seconds). With an ``offset_feature`` (log1p of the
        loop iterations), the network predicts the per-iteration cost and
        log(iterations) is added back."""
        base = 0.0
        if self.offset_idx is not None:
            base = math.log(max(1.0, math.expm1(x[self.offset_idx])))
        if self.x_min is not None:
            x = [min(max(xi, lo), hi) for xi, lo, hi in zip(x, self.x_min, self.x_max)]
        h0 = [(xi - mu) / sd for xi, mu, sd in zip(x, self.mean, self.std)]
        outs = []
        for layers in self.members:
            h = h0
            last = len(layers) - 1
            for i, (W, b) in enumerate(layers):
                h = [sum(w * v for w, v in zip(row, h)) + bi for row, bi in zip(W, b)]
                if i < last:
                    h = [v if v > 0.0 else 0.0 for v in h]
            outs.append(h[0])
        return base + sum(outs) / len(outs)

    def predict(self, cell: Cell, user: str, session: str) -> float:
        if self.oof:
            v = self.oof.get(cell.code_hash)
            if v is not None:
                return v
        if not cell.features:
            return self.prior_s
        key = (cell.code_hash, cell.features)
        v = self._cache.get(key)
        if v is None:
            v = min(max(math.exp(self.forward(cell.features)), self.clip[0]), self.clip[1])
            self._cache[key] = v
        return v


class HintPredictor(EwmaCellPredictor):
    """Cell history plus the loop-steps hint.

    Exact code seen before: EWMA of its runtimes. Same notebook cell
    (cell id) seen before under different code: its last runtime scaled
    by ``(iters_new / iters_old) ** iter_exp * (batch_new / batch_old) **
    batch_exp``, where iterations and batch come from the static features.
    Otherwise ``fallback`` if given, else the EWMA fallback chain
    (session mean, global mean, prior).
    """
    name = "hint"

    def __init__(self, alpha: float = 0.5, prior_s: float = 5.0, iter_exp: float = 1.0,
                 batch_exp: float = 0.5, fallback: Optional[Predictor] = None) -> None:
        super().__init__(alpha=alpha, prior_s=prior_s)
        self.iter_exp = iter_exp
        self.batch_exp = batch_exp
        self.fallback = fallback
        self._last_by_cell: dict = {}       # (user, cell_id) -> (exec_s, iters, batch)

    @staticmethod
    def _shape(cell: Cell) -> tuple:
        return iter_total_of(cell.features), value_of(cell.features, "log_batch")

    def predict(self, cell: Cell, user: str, session: str) -> float:
        v = self._cell.get((user, cell.code_hash))
        if v is not None:
            return v
        last = self._last_by_cell.get((user, cell.cell_id))
        if last is not None and cell.features:
            exec_prev, it_prev, b_prev = last
            it_new, b_new = self._shape(cell)
            ratio = (it_new / it_prev) ** self.iter_exp
            if b_prev > 0 and b_new > 0:
                ratio *= (b_new / b_prev) ** self.batch_exp
            return exec_prev * ratio
        if self.fallback is not None:
            return self.fallback.predict(cell, user, session)
        return super().predict(cell, user, session)

    def observe(self, cell: Cell, user: str, session: str, exec_s: float) -> None:
        super().observe(cell, user, session, exec_s)
        if cell.features:
            it, b = self._shape(cell)
            self._last_by_cell[(user, cell.cell_id)] = (exec_s, it, b)
        if self.fallback is not None:
            self.fallback.observe(cell, user, session, exec_s)


class HybridPredictor(HintPredictor):
    """``hint`` with the learned model as its no-history fallback."""
    name = "hybrid"

    def __init__(self, path: Optional[str] = None, **kw) -> None:
        super().__init__(fallback=LearnedPredictor(path), **kw)


PREDICTORS = {
    "oracle": OraclePredictor,
    "ewma": EwmaCellPredictor,
    "session_mean": SessionMeanPredictor,
    "class": ClassPriorPredictor,
    "constant": ConstantPredictor,
    "hint": HintPredictor,
    "learned": LearnedPredictor,
    "hybrid": HybridPredictor,
}
ALIASES = {"learned+history": "hybrid", "cell_history": "ewma"}


def make_predictor(name: Optional[str]) -> Predictor:
    if name is None:
        return EwmaCellPredictor()
    name = ALIASES.get(name, name)
    try:
        cls = PREDICTORS[name]
    except KeyError:
        raise ValueError(f"unknown predictor {name!r}; choose from {sorted(PREDICTORS)}")
    return cls()
