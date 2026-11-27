"""Train and evaluate the learned cell-runtime predictor (on the GPU).

Data: ``data/cells.jsonl`` from ``gpu/measure.py`` — static features of
each cell (``looseleaf_sim.features``) and its measured runtime. Target:
``log(exec_s)``.

Models compared:
  mlp        the deployed ``learned`` predictor, trained on CUDA: predicts
             log(runtime) = log(loop iterations) + f(features), so the
             network learns the per-iteration cost (runtime scales almost
             exactly linearly with loop steps: the fitted hint exponent is
             ~1.0); f is a 27 -> 64 -> 64 -> 1 ReLU MLP on inputs clamped to
             the training range, Huber loss, AdamW (wd 1e-2), 600 epochs,
             an ensemble of 3 seeds
  mlp_plain  the same network on log(runtime) directly, unclamped
             (the first version; extrapolates badly to unseen families)
  gbm        sklearn gradient boosting (CPU reference)
  loglinear  ridge on log loop-iterations, log batch, log ref bytes
  class      mean log runtime of the cell's static class
  global     mean log runtime

Protocols:
  random     5-fold CV over cells
  template   5-fold CV grouped by template (unseen notebook state)
  family     leave-one-family-out (unseen kinds of code)

Metrics: log-MAE, share within 2x, Spearman rank correlation (what SJF
ordering needs). The loop-steps ``hint`` rule is scored separately on
ordered pairs of variants of the same template (it needs one known
runtime of the cell), with its exponents fitted by least squares.

Outputs: ``sim/src/looseleaf_sim/models/runtime_mlp.json`` (trained on
all cells), ``results/predictor_eval.csv``, ``results/predictor_hint.csv``
and ``results/predictor_meta.json``.

    python -m gpu.train_predictor
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import time

import numpy as np

from looseleaf_sim.features import FEATURE_NAMES
from looseleaf_sim.metrics import spearman

MODEL_OUT = os.path.join("sim", "src", "looseleaf_sim", "models", "runtime_mlp.json")


def load(path: str):
    recs = [json.loads(ln) for ln in open(path) if ln.strip()]
    recs = [r for r in recs if not r.get("error") and r.get("exec_s") and r["exec_s"] > 0]
    X = np.array([r["features"] for r in recs], dtype=np.float64)
    y = np.log(np.array([r["exec_s"] for r in recs], dtype=np.float64))
    return recs, X, y


def scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    err = np.abs(y_true - y_pred)
    return {"log_mae": float(err.mean()), "within_2x": float((err <= math.log(2)).mean()),
            "spearman": spearman(list(y_pred), list(y_true)), "n": int(len(y_true))}


# ----------------------------------------------------------------------
# models
# ----------------------------------------------------------------------
IT_IDX = FEATURE_NAMES.index("log_iter_total")


def iter_offset(X: np.ndarray) -> np.ndarray:
    """log(loop iterations) from the feature matrix."""
    return np.log(np.maximum(1.0, np.expm1(X[:, IT_IDX])))


class MLP:
    def __init__(self, hidden: int = 64, epochs: int = 600, lr: float = 3e-3, wd: float = 1e-2,
                 seed: int = 0, device: str = "cuda", clamp: bool = True, offset: bool = True) -> None:
        self.hidden, self.epochs, self.lr, self.wd, self.seed, self.device = hidden, epochs, lr, wd, seed, device
        self.clamp, self.offset = clamp, offset

    def _prep(self, X: np.ndarray) -> np.ndarray:
        return np.clip(X, self.x_min, self.x_max) if self.clamp else X

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MLP":
        import torch
        torch.manual_seed(self.seed)
        self.x_min, self.x_max = X.min(0), X.max(0)
        Xc = self._prep(X)
        if self.offset:
            y = y - iter_offset(X)
        self.mean = Xc.mean(0)
        self.std = Xc.std(0)
        self.std[self.std < 1e-12] = 1.0
        dev = torch.device(self.device)
        Xt = torch.tensor((Xc - self.mean) / self.std, dtype=torch.float32, device=dev)
        yt = torch.tensor(y, dtype=torch.float32, device=dev)[:, None]
        d = X.shape[1]
        self.net = torch.nn.Sequential(torch.nn.Linear(d, self.hidden), torch.nn.ReLU(),
                                       torch.nn.Linear(self.hidden, self.hidden), torch.nn.ReLU(),
                                       torch.nn.Linear(self.hidden, 1)).to(dev)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, self.epochs)
        loss_fn = torch.nn.HuberLoss(delta=1.0)
        for _ in range(self.epochs):
            opt.zero_grad()
            loss = loss_fn(self.net(Xt), yt)
            loss.backward()
            opt.step()
            sched.step()
        self.final_loss = float(loss.item())
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        import torch
        with torch.no_grad():
            Xt = torch.tensor((self._prep(X) - self.mean) / self.std, dtype=torch.float32, device=self.device)
            out = self.net(Xt).squeeze(1).double().cpu().numpy()
        return out + iter_offset(X) if self.offset else out

    def layers(self) -> list:
        out = []
        for m in self.net:
            if hasattr(m, "weight"):
                out.append({"W": m.weight.detach().double().cpu().numpy().round(7).tolist(),
                            "b": m.bias.detach().double().cpu().numpy().round(7).tolist()})
        return out


def export_ensemble(members: list) -> dict:
    """One JSON model from seed-ensemble members that share preprocessing
    (same training data, so identical clamp range and standardization)."""
    m0 = members[0]
    out = {"feature_names": list(FEATURE_NAMES), "mean": m0.mean.round(7).tolist(), "std": m0.std.round(7).tolist(),
           "members": [{"layers": m.layers()} for m in members], "activation": "relu", "target": "log_exec_s"}
    if m0.clamp:
        out["x_min"] = m0.x_min.round(7).tolist()
        out["x_max"] = m0.x_max.round(7).tolist()
    if m0.offset:
        out["offset_feature"] = "log_iter_total"
    return out


class GBM:
    def fit(self, X, y):
        from sklearn.ensemble import GradientBoostingRegressor
        self.m = GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05,
                                           subsample=0.8, random_state=0).fit(X, y)
        return self

    def predict(self, X):
        return self.m.predict(X)


class LogLinear:
    cols = [FEATURE_NAMES.index(c) for c in ("log_iter_total", "log_batch", "log_ref_bytes", "log_alloc_elems")]

    def fit(self, X, y):
        from sklearn.linear_model import Ridge
        self.m = Ridge(alpha=1.0).fit(X[:, self.cols], y)
        return self

    def predict(self, X):
        return self.m.predict(X[:, self.cols])


class ClassPrior:
    idx = (FEATURE_NAMES.index("is_training"), FEATURE_NAMES.index("is_inference"))

    def _cls(self, X):
        return np.where(X[:, self.idx[0]] > 0, 0, np.where(X[:, self.idx[1]] > 0, 1, 2))

    def fit(self, X, y):
        c = self._cls(X)
        self.g = float(y.mean())
        self.means = {k: float(y[c == k].mean()) if (c == k).any() else self.g for k in (0, 1, 2)}
        return self

    def predict(self, X):
        return np.array([self.means[k] for k in self._cls(X)])


class GlobalMean:
    def fit(self, X, y):
        self.v = float(y.mean())
        return self

    def predict(self, X):
        return np.full(len(X), self.v)


def make(name: str, device: str, seed: int = 0):
    return {"mlp": lambda: MLP(seed=seed, device=device),
            "mlp_plain": lambda: MLP(seed=seed, device=device, clamp=False, offset=False, epochs=1500, wd=1e-3),
            "gbm": GBM, "loglinear": LogLinear, "class": ClassPrior, "global": GlobalMean}[name]()


# ----------------------------------------------------------------------
# protocols
# ----------------------------------------------------------------------
def folds(recs: list, protocol: str, k: int = 5, seed: int = 0):
    n = len(recs)
    if protocol == "random":
        idx = list(range(n))
        random.Random(seed).shuffle(idx)
        for f in range(k):
            test = set(idx[f::k])
            yield f"fold{f}", [i for i in range(n) if i not in test], sorted(test)
    elif protocol == "template":
        groups = sorted({r["template_id"] for r in recs})
        random.Random(seed).shuffle(groups)
        for f in range(k):
            test_g = set(groups[f::k])
            test = [i for i, r in enumerate(recs) if r["template_id"] in test_g]
            yield f"fold{f}", [i for i in range(n) if i not in set(test)], test
    elif protocol == "family":
        for fam in sorted({r["family"] for r in recs}):
            test = [i for i, r in enumerate(recs) if r["family"] == fam]
            yield fam, [i for i in range(n) if recs[i]["family"] != fam], test


def evaluate(recs, X, y, models, device, seeds: int, oof: dict) -> list:
    rows = []
    for protocol in ("random", "template", "family"):
        for name in models:
            preds = np.zeros(len(y))
            per_fold = []
            for fold, tr, te in folds(recs, protocol):
                ps = []
                for s in range(seeds if name.startswith("mlp") else 1):
                    m = make(name, device, seed=s).fit(X[tr], y[tr])
                    ps.append(m.predict(X[te]))
                preds[te] = np.mean(ps, axis=0)
                per_fold.append((fold, scores(y[te], preds[te])))
            sc = scores(y, preds)
            oof[(protocol, name)] = preds.copy()
            rows.append({"protocol": protocol, "model": name, "fold": "all", **sc})
            for fold, fs in per_fold:
                rows.append({"protocol": protocol, "model": name, "fold": fold, **fs})
            print(f"  {protocol:8s} {name:9s} log-MAE {sc['log_mae']:.3f}  within2x {sc['within_2x']:.2f}  "
                  f"spearman {sc['spearman']:.3f}", flush=True)
    return rows


def hint_pairs(recs: list) -> tuple:
    """Score the loop-steps hint on ordered variant pairs of each template."""
    it_i, b_i = FEATURE_NAMES.index("log_iter_total"), FEATURE_NAMES.index("log_batch")
    by_t: dict = {}
    for r in recs:
        by_t.setdefault(r["template_id"], []).append(r)
    pairs = []
    for rs in by_t.values():
        for a in rs:
            for b in rs:
                if a is b:
                    continue
                d_it = a["features"][it_i] - b["features"][it_i]      # log1p differences ~ log ratios
                ba, bb = math.expm1(a["features"][b_i]), math.expm1(b["features"][b_i])
                d_b = math.log(ba / bb) if ba > 0 and bb > 0 else 0.0
                pairs.append((a, b, d_it, d_b, math.log(a["exec_s"]) - math.log(b["exec_s"])))
    # least-squares exponents for log(t_a/t_b) = p * dlog_iter + q * dlog_batch
    A = np.array([[p[2], p[3]] for p in pairs])
    t = np.array([p[4] for p in pairs])
    (p_fit, q_fit), *_ = np.linalg.lstsq(A, t, rcond=None)
    out = []
    for label, (pe, qe) in (("default(1,0.5)", (1.0, 0.5)), ("fitted", (p_fit, q_fit)), ("no_rescale", (0.0, 0.0))):
        pred = np.array([math.log(p[1]["exec_s"]) + pe * p[2] + qe * p[3] for p in pairs])
        truth = np.array([math.log(p[0]["exec_s"]) for p in pairs])
        sc = scores(truth, pred)
        out.append({"rule": label, "iter_exp": round(float(pe), 3), "batch_exp": round(float(qe), 3), **sc})
        print(f"  hint {label:15s} iter^{pe:.2f} batch^{qe:.2f}  log-MAE {sc['log_mae']:.3f}  "
              f"within2x {sc['within_2x']:.2f}  spearman {sc['spearman']:.3f}", flush=True)
    return out, (float(p_fit), float(q_fit))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cells", default="data/cells.jsonl")
    ap.add_argument("--out-model", default=MODEL_OUT)
    ap.add_argument("--seeds", type=int, default=3, help="MLP seeds averaged per fold")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)

    import torch
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is not available; pass --device cpu to train on the CPU")
    print(f"device={args.device} ({torch.cuda.get_device_name(0) if args.device == 'cuda' else 'cpu'}), "
          f"torch {torch.__version__}", flush=True)
    recs, X, y = load(args.cells)
    fams = sorted({r["family"] for r in recs})
    print(f"{len(recs)} cells, {len(fams)} families, exec {math.exp(y.min()):.3f}–{math.exp(y.max()):.1f}s "
          f"(median {math.exp(np.median(y)):.2f}s)", flush=True)

    t0 = time.time()
    oof: dict = {}
    models = ["mlp", "mlp_plain", "gbm", "loglinear", "class", "global"]
    rows = evaluate(recs, X, y, models, args.device, args.seeds, oof)
    hint_rows, (p_fit, q_fit) = hint_pairs(recs)

    # final model on all cells: an ensemble of seeds, like the evaluation
    members = [MLP(seed=s, device=args.device).fit(X, y) for s in range(args.seeds)]
    final = members[0]
    model = export_ensemble(members)
    model["clip_s"] = [round(float(math.exp(y.min())) / 4, 4), round(float(math.exp(y.max())) * 4, 1)]
    model["trained_on"] = {"cells": len(recs), "families": fams, "device": torch.cuda.get_device_name(0)
                           if args.device == "cuda" else "cpu", "torch": torch.__version__,
                           "final_train_huber": final.final_loss,
                           "date": time.strftime("%Y-%m-%dT%H:%M:%S")}
    os.makedirs(os.path.dirname(args.out_model), exist_ok=True)
    with open(args.out_model, "w") as fh:
        json.dump(model, fh)
    print(f"wrote {args.out_model}", flush=True)

    # the simulator's pure-Python forward pass must reproduce the torch ensemble
    from looseleaf_sim.model import Cell
    from looseleaf_sim.predictor import LearnedPredictor
    saved_oof = os.environ.pop("LOOSELEAF_RUNTIME_OOF", None)
    lp = LearnedPredictor(args.out_model)
    if saved_oof is not None:
        os.environ["LOOSELEAF_RUNTIME_OOF"] = saved_oof
    torch_pred = np.mean([m.predict(X) for m in members], axis=0)
    py_pred = np.array([lp.forward(tuple(x)) for x in X])
    worst = float(np.max(np.abs(torch_pred - py_pred)))
    assert worst < 1e-3, f"pure-Python predictor disagrees with torch by {worst} (log s)"
    _ = Cell
    print(f"pure-Python forward matches torch (max |diff| {worst:.2e} in log s)", flush=True)

    os.makedirs("results", exist_ok=True)
    with open("results/predictor_eval.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["protocol", "model", "fold", "log_mae", "within_2x", "spearman", "n"])
        w.writeheader()
        w.writerows(rows)
    with open("results/predictor_oof.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["cell_id", "family", "cls", "exec_s"] + [f"{p}_{m}_s" for p in ("family", "template") for m in models])
        for i, r in enumerate(recs):
            w.writerow([r["cell_id"], r["family"], r.get("cls"), r["exec_s"]] +
                       [round(math.exp(oof[(p, m)][i]), 5) for p in ("family", "template") for m in models])
    with open("results/predictor_hint.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(hint_rows[0].keys()))
        w.writeheader()
        w.writerows(hint_rows)
    gbm = GBM().fit(X, y)
    imp = sorted(zip(FEATURE_NAMES, gbm.m.feature_importances_), key=lambda t: -t[1])
    with open("results/predictor_meta.json", "w") as fh:
        json.dump({"cells": len(recs), "families": fams, "hint_fit": {"iter_exp": p_fit, "batch_exp": q_fit},
                   "gbm_feature_importance": [[n, round(float(v), 4)] for n, v in imp],
                   "train_seconds": round(time.time() - t0, 1), "device": args.device}, fh, indent=2)
    print("top features (GBM):", ", ".join(f"{n} {v:.2f}" for n, v in imp[:8]))
    print("wrote results/predictor_eval.csv, results/predictor_oof.csv, results/predictor_hint.csv, "
          "results/predictor_meta.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
