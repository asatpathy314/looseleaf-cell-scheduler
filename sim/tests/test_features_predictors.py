"""Static features and the feature-based predictors."""
from __future__ import annotations

import json
import math

import pytest

from looseleaf_sim.features import (
    FEATURE_NAMES, classify, extract, features, iter_total_of, value_of,
)
from looseleaf_sim.model import Cell
from looseleaf_sim.predictor import HintPredictor, HybridPredictor, LearnedPredictor, make_predictor


TRAIN = """batch_size = 256
for step in range(500):
    idx = torch.randint(0, X.shape[0], (batch_size,), device="cuda")
    loss = F.cross_entropy(model(X[idx]), y[idx])
    opt.zero_grad()
    loss.backward()
    opt.step()
print(loss.item())
"""


def test_loop_trip_counts():
    assert extract(TRAIN)["iter_total"] == 500
    nested = "for e in range(3):\n    for i in range(0, N, B):\n        model(x)\n"
    assert extract(nested, context="N = 1000\nB = 100")["iter_total"] == 30
    assert extract("i = 0\nwhile i < 40:\n    i += 1\n")["iter_total"] == 40
    comp = "C = torch.stack([E[a == j].mean(0) for j in range(K)])"
    assert extract(comp, context="K = 16")["iter_total"] == 16
    helper = "def f():\n    for i in range(10):\n        g(i)\nfor e in range(4):\n    f()\n"
    assert extract(helper)["iter_total"] == 40
    unknown = "for xb in loader:\n    model(xb)\n"
    f = extract(unknown)
    assert f["n_unknown_loops"] == 1 and f["iter_total"] == 10      # DEFAULT_TRIP


def test_work_counts_and_class():
    f = extract(TRAIN)
    assert f["w_backward"] == 500 and f["w_opt_step"] == 500 and f["w_forward"] == 500
    assert f["batch"] == 256
    assert classify(TRAIN) == "training"
    inf = "with torch.no_grad():\n    for i in range(20):\n        out = model(x)\n"
    assert classify(inf) == "inference"
    assert classify("A = torch.randn(1024, 1024, device='cuda')\nC = A @ A") == "other"
    mm = extract("A = torch.randn(N, N)\nfor _ in range(10):\n    C = A @ A\n", context="N = 64")
    assert mm["w_matmul"] == 10 and mm["alloc_elems"] == 64 * 64


def test_layer_params_and_magics():
    f = extract("m = nn.Sequential(nn.Linear(784, 100), nn.Conv2d(3, 16, 3))")
    assert f["layer_params"] == 784 * 100 + 100 + 3 * 16 * 9
    assert extract("%time\nx = 1")["loc"] == 2            # parses after dropping the magic


def test_vector_roundtrip():
    v = features(TRAIN, ref_bytes=1e6)
    assert len(v) == len(FEATURE_NAMES)
    assert abs(iter_total_of(v) - 500) < 1e-6
    assert abs(value_of(v, "log_batch") - 256) < 1e-6
    assert abs(value_of(v, "log_ref_bytes") - 1e6) < 1e-3


def _cell(cid, code, exec_s, chash=None):
    return Cell(cell_id=cid, code_hash=chash or code, cls="training", exec_s=exec_s,
                restore_bytes=0, features=features(code))


def test_hint_predictor_rescales_edited_cell_by_loop_steps():
    p = HintPredictor()
    c100 = _cell("nb:c1", TRAIN.replace("500", "100"), 2.0)
    p.observe(c100, "u", "s", 2.0)
    assert p.predict(c100, "u", "s") == 2.0                       # exact code: EWMA
    c500 = _cell("nb:c1", TRAIN, 10.0)
    assert abs(p.predict(c500, "u", "s") - 10.0) < 1e-6          # 5x the steps → 5x the time
    other = _cell("nb:c2", TRAIN, 10.0)
    assert p.predict(other, "u", "s") == 2.0                      # no cell history: session mean


def _tiny_model(path, bias):
    m = {"feature_names": list(FEATURE_NAMES), "mean": [0.0] * len(FEATURE_NAMES),
         "std": [1.0] * len(FEATURE_NAMES),
         "layers": [{"W": [[0.0] * len(FEATURE_NAMES)], "b": [bias]}], "clip_s": [0.01, 100.0]}
    path.write_text(json.dumps(m))


def test_learned_predictor_forward_and_cache(tmp_path):
    path = tmp_path / "m.json"
    _tiny_model(path, math.log(3.0))
    p = LearnedPredictor(str(path))
    c = _cell("c", TRAIN, 1.0)
    assert abs(p.predict(c, "u", "s") - 3.0) < 1e-9
    assert len(p._cache) == 1
    assert p.predict(Cell("x", "x", "other", 1.0, 0), "u", "s") == p.prior_s   # no features


def test_learned_predictor_rejects_other_feature_sets(tmp_path):
    path = tmp_path / "m.json"
    path.write_text(json.dumps({"feature_names": ["a"], "mean": [0], "std": [1],
                                "layers": [{"W": [[0]], "b": [0]}]}))
    with pytest.raises(ValueError):
        LearnedPredictor(str(path))


def test_hybrid_uses_learned_prior_then_history(tmp_path):
    path = tmp_path / "m.json"
    _tiny_model(path, math.log(7.0))
    p = HybridPredictor(path=str(path))
    c = _cell("nb:c1", TRAIN, 1.0)
    assert abs(p.predict(c, "u", "s") - 7.0) < 1e-9              # never seen: learned prior
    p.observe(c, "u", "s", 1.0)
    assert p.predict(c, "u", "s") == 1.0                          # seen: history wins


def test_make_predictor_aliases(tmp_path, monkeypatch):
    path = tmp_path / "m.json"
    _tiny_model(path, 0.0)
    monkeypatch.setenv("LOOSELEAF_RUNTIME_MODEL", str(path))
    assert make_predictor("learned+history").name == "hybrid"
    assert make_predictor("cell_history").name == "ewma"
    with pytest.raises(ValueError):
        make_predictor("nope")


def test_learned_predictor_clamps_inputs_and_averages_members(tmp_path):
    n = len(FEATURE_NAMES)
    w = [[0.0] * n]
    w[0][FEATURE_NAMES.index("log_iter_total")] = 1.0          # output = standardized log iters
    m = {"feature_names": list(FEATURE_NAMES), "mean": [0.0] * n, "std": [1.0] * n,
         "x_min": [0.0] * n, "x_max": [2.0] * n,
         "members": [{"layers": [{"W": w, "b": [0.0]}]}, {"layers": [{"W": w, "b": [1.0]}]}],
         "clip_s": [0.001, 1e6]}
    path = tmp_path / "m.json"
    path.write_text(json.dumps(m))
    p = LearnedPredictor(str(path))
    c = _cell("c", TRAIN, 1.0)                                    # log1p(500) = 6.2 > x_max = 2
    assert abs(p.predict(c, "u", "s") - math.exp(2.0 + 0.5)) < 1e-9


def test_learned_predictor_out_of_fold_table(tmp_path, monkeypatch):
    path = tmp_path / "m.json"
    _tiny_model(path, 0.0)
    table = tmp_path / "oof.csv"
    table.write_text("cell_id,template_mlp_s\nknown,4.5\n")
    monkeypatch.setenv("LOOSELEAF_RUNTIME_OOF", f"{table}:template_mlp_s")
    p = LearnedPredictor(str(path))
    known = Cell("x", "known", "training", 1.0, 0, features=features(TRAIN))
    other = Cell("y", "other", "training", 1.0, 0, features=features(TRAIN))
    assert p.predict(known, "u", "s") == 4.5                       # out-of-fold value
    assert abs(p.predict(other, "u", "s") - 1.0) < 1e-9            # model (exp(0))
