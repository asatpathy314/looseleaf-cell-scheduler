"""Static cell features for runtime prediction.

Standard library only (``ast``), so the backend analyzer, the simulator,
the testbed and the GPU tooling share one implementation.

The extractor reads a cell's source (plus, optionally, the source of the
cells it depends on, to resolve constants such as ``N = 50_000`` defined
upstream) and returns a flat dict of numeric features:

* loop structure: number of loops, nesting depth, loops whose trip count
  cannot be resolved, and ``iter_total``, the estimated number of
  innermost-loop iterations (product along each loop nest, summed over
  nests). ``iter_total`` is the "loop steps" hint for SJF;
* work counts weighted by the enclosing trip counts: calls, model
  forward calls, ``backward``, optimizer steps, matmuls, convolutions,
  host syncs (``.item()``, ``.cpu()``, ``print``);
* magnitudes: batch size, the largest numeric constant, elements
  allocated by tensor factories, parameters of layers built in the cell,
  ``epochs=`` / ``steps=`` keyword hints;
* a static class (training / inference / other) and API flags;
* ``log_ref_bytes``: bytes of the state the cell references, which the
  scheduler knows from the session manifest, not from the code.

Every magnitude is ``log1p``-transformed in :func:`vector`, so the
learned model sees roughly unit-scale inputs.
"""
from __future__ import annotations

import ast
import math
from typing import Iterable, Optional

DEFAULT_TRIP = 10.0          # assumed trip count of a loop we cannot resolve
_MAX_TRIP = 1e9

FEATURE_NAMES = (
    "loc", "n_loops", "max_depth", "n_unknown_loops",
    "log_iter_total", "log_w_calls", "log_w_forward", "log_w_backward",
    "log_w_opt_step", "log_w_matmul", "log_w_conv", "log_w_sync",
    "log_batch", "log_max_const", "log_alloc_elems", "log_layer_params",
    "log_kw_epochs", "log_kw_steps",
    "is_training", "is_inference", "has_no_grad", "has_linalg", "has_fft",
    "has_sort", "has_attention", "has_generate_loop",
    "log_ref_bytes",
)

_FACTORIES = {"randn", "rand", "zeros", "ones", "empty", "full", "randint",
              "arange", "linspace", "normal", "randperm", "eye", "rand_like",
              "randn_like", "zeros_like", "ones_like"}
_MATMUL = {"matmul", "mm", "bmm", "einsum", "linear", "addmm", "baddbmm", "cdist"}
_CONV = {"conv1d", "conv2d", "conv3d", "Conv1d", "Conv2d", "Conv3d", "conv_transpose2d"}
_SYNC = {"item", "cpu", "numpy", "tolist", "synchronize"}
_LINALG = {"svd", "eigh", "eig", "inv", "qr", "cholesky", "solve", "lstsq", "pinv", "det", "svdvals", "eigvalsh"}
_FFT = {"fft", "rfft", "ifft", "irfft", "fft2", "rfft2", "stft", "fftn"}
_SORT = {"sort", "argsort", "topk", "kthvalue", "unique", "median", "quantile"}
_ATTN = {"MultiheadAttention", "TransformerEncoderLayer", "TransformerDecoderLayer",
         "TransformerEncoder", "Transformer", "scaled_dot_product_attention"}
_NOT_FORWARD = {
    "range", "len", "print", "int", "float", "str", "list", "dict", "tuple", "set",
    "zip", "enumerate", "min", "max", "sum", "abs", "round", "sorted", "isinstance",
    "getattr", "setattr", "hasattr", "iter", "next", "map", "filter", "any", "all",
    "super", "type", "open", "format", "repr", "id", "hash", "divmod", "pow",
}
_BATCH_NAMES = ("batch", "bs", "batch_size", "bsz", "mb")
_EPOCH_KWS = {"epochs", "num_epochs", "n_epochs", "max_epochs"}
_STEP_KWS = {"steps", "num_steps", "n_steps", "max_steps", "iters", "n_iter",
             "num_iters", "max_iter", "max_new_tokens", "new_tokens"}


# ----------------------------------------------------------------------
# constant evaluation
# ----------------------------------------------------------------------
def _num(v) -> Optional[float]:
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, (int, float)) and math.isfinite(v):
        return float(v)
    return None


def _eval(node: ast.AST, env: dict) -> Optional[float]:
    """Evaluate a numeric expression over known constants, or None."""
    if isinstance(node, ast.Constant):
        return _num(node.value)
    if isinstance(node, ast.Name):
        return env.get(node.id)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = _eval(node.operand, env)
        if v is None:
            return None
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.BinOp):
        a, b = _eval(node.left, env), _eval(node.right, env)
        if a is None or b is None:
            return None
        try:
            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Sub):
                return a - b
            if isinstance(node.op, ast.Mult):
                return a * b
            if isinstance(node.op, ast.Div):
                return a / b if b else None
            if isinstance(node.op, ast.FloorDiv):
                return float(a // b) if b else None
            if isinstance(node.op, ast.Mod):
                return a % b if b else None
            if isinstance(node.op, ast.Pow):
                return a ** b if abs(b) <= 64 and abs(a) < 1e6 else None
        except (OverflowError, ValueError, ZeroDivisionError):
            return None
        return None
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = node.func.id
        args = [_eval(a, env) for a in node.args]
        if any(a is None for a in args) or not args:
            return None
        if fn in ("int", "round"):
            return float(int(args[0]))
        if fn == "float":
            return args[0]
        if fn == "min":
            return min(args)
        if fn == "max":
            return max(args)
        if fn == "abs":
            return abs(args[0])
    return None


def _harvest_constants(tree: ast.AST, env: dict) -> None:
    """Record ``NAME = <numeric expr>`` assignments at any depth, in order.
    A name that is later rebound to something non-numeric is forgotten."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            v = _eval(node.value, env)
            for t in node.targets:
                if isinstance(t, ast.Name):
                    if v is not None:
                        env[t.id] = v
                    else:
                        env.pop(t.id, None)
                elif isinstance(t, ast.Tuple) and isinstance(node.value, ast.Tuple) \
                        and len(t.elts) == len(node.value.elts):
                    for tt, vv in zip(t.elts, node.value.elts):
                        if isinstance(tt, ast.Name):
                            ev = _eval(vv, env)
                            if ev is not None:
                                env[tt.id] = ev
                            else:
                                env.pop(tt.id, None)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            v = _eval(node.value, env)
            if v is not None:
                env[node.target.id] = v


# ----------------------------------------------------------------------
# loop trip counts
# ----------------------------------------------------------------------
def _range_trip(call: ast.Call, env: dict) -> Optional[float]:
    args = [_eval(a, env) for a in call.args]
    if not args or any(a is None for a in args):
        return None
    if len(args) == 1:
        start, stop, step = 0.0, args[0], 1.0
    elif len(args) == 2:
        start, stop, step = args[0], args[1], 1.0
    else:
        start, stop, step = args[0], args[1], args[2]
    if step == 0:
        return None
    n = math.ceil((stop - start) / step)
    return float(max(0, min(n, _MAX_TRIP)))


def _iter_trip(it: ast.AST, env: dict) -> Optional[float]:
    if isinstance(it, ast.Call) and isinstance(it.func, ast.Name):
        fn = it.func.id
        if fn == "range":
            return _range_trip(it, env)
        if fn in ("enumerate", "reversed", "list", "tuple", "sorted") and it.args:
            return _iter_trip(it.args[0], env)
        if fn == "zip" and it.args:
            trips = [_iter_trip(a, env) for a in it.args]
            known = [t for t in trips if t is not None]
            return min(known) if known else None
    if isinstance(it, (ast.List, ast.Tuple)):
        return float(len(it.elts))
    return None


def _while_trip(test: ast.AST, env: dict) -> Optional[float]:
    """``while i < N`` / ``while N > i`` with a counter assumed to start at 0."""
    if isinstance(test, ast.Compare) and len(test.ops) == 1:
        op, left, right = test.ops[0], test.left, test.comparators[0]
        if isinstance(op, (ast.Lt, ast.LtE)):
            v = _eval(right, env)
        elif isinstance(op, (ast.Gt, ast.GtE)):
            v = _eval(left, env)
        else:
            return None
        if v is not None:
            return float(max(0, min(v, _MAX_TRIP)))
    return None


# ----------------------------------------------------------------------
# the walk
# ----------------------------------------------------------------------
def _call_name(call: ast.Call) -> str:
    f = call.func
    if isinstance(f, ast.Attribute):
        return f.attr
    if isinstance(f, ast.Name):
        return f.id
    return ""


def _shape_elems(call: ast.Call, env: dict) -> Optional[float]:
    """Elements allocated by a tensor factory call, when the shape is constant."""
    name = _call_name(call)
    if name.endswith("_like"):
        return None
    args = list(call.args)
    for kw in call.keywords:
        if kw.arg == "size":
            args = [kw.value]
    if name == "randint":
        # randint(low, high, size) or randint(high, size)
        shape = [a for a in args if isinstance(a, (ast.Tuple, ast.List))]
        args = list(shape[0].elts) if shape else []
    elif name in ("arange", "linspace", "randperm"):
        v = _eval(args[-1], env) if name != "arange" or len(args) == 1 else _eval(args[1], env)
        if name == "linspace" and len(args) >= 3:
            v = _eval(args[2], env)
        if name == "randperm":
            v = _eval(args[0], env) if args else None
        return v
    elif name == "full" and args:
        args = [args[0]]
    if len(args) == 1 and isinstance(args[0], (ast.Tuple, ast.List)):
        args = list(args[0].elts)
    if not args:
        return None
    vals = [_eval(a, env) for a in args]
    if any(v is None for v in vals):
        return None
    out = 1.0
    for v in vals:
        out *= max(v, 0.0)
    return out


def _layer_params(call: ast.Call, env: dict) -> float:
    name = _call_name(call)
    a = [_eval(x, env) for x in call.args]
    kw = {k.arg: _eval(k.value, env) for k in call.keywords if k.arg}

    def arg(i, key, default=None):
        if i < len(a) and a[i] is not None:
            return a[i]
        v = kw.get(key)
        return v if v is not None else default

    if name in ("Linear", "LazyLinear", "Bilinear"):
        i, o = arg(0, "in_features"), arg(1, "out_features")
        if name == "LazyLinear":
            o, i = arg(0, "out_features"), 512.0
        return (i * o + o) if i and o else 0.0
    if name in ("Conv1d", "Conv2d", "Conv3d", "ConvTranspose2d"):
        ci, co, k = arg(0, "in_channels"), arg(1, "out_channels"), arg(2, "kernel_size", 3.0)
        dims = {"Conv1d": 1, "Conv2d": 2, "Conv3d": 3, "ConvTranspose2d": 2}[name]
        return ci * co * (k ** dims) if ci and co and k else 0.0
    if name == "Embedding":
        n, d = arg(0, "num_embeddings"), arg(1, "embedding_dim")
        return n * d if n and d else 0.0
    if name in ("LSTM", "GRU", "RNN"):
        i, h, layers = arg(0, "input_size"), arg(1, "hidden_size"), arg(2, "num_layers", 1.0)
        gates = {"LSTM": 4, "GRU": 3, "RNN": 1}[name]
        return gates * h * (i + h) * layers if i and h else 0.0
    if name == "MultiheadAttention":
        d = arg(0, "embed_dim")
        return 4 * d * d if d else 0.0
    if name in ("TransformerEncoderLayer", "TransformerDecoderLayer"):
        d, ff = arg(0, "d_model"), arg(2, "dim_feedforward", 2048.0)
        return (4 * d * d + 2 * d * ff) if d else 0.0
    return 0.0


class _Walker:
    def __init__(self, env: dict) -> None:
        self.env = env
        self.n_loops = 0
        self.max_depth = 0
        self.n_unknown = 0
        self.iter_total = 0.0
        self.w_calls = 0.0
        self.w_forward = 0.0
        self.w_backward = 0.0
        self.w_opt_step = 0.0
        self.w_matmul = 0.0
        self.w_conv = 0.0
        self.w_sync = 0.0
        self.alloc = 0.0
        self.layer_params = 0.0
        self.kw_epochs = 0.0
        self.kw_steps = 0.0
        self.batch = 0.0
        self.names_called: set = set()
        self.has_no_grad = False
        self.generate_loop = False
        self.local_funcs: dict = {}
        self._stack: set = set()

    # -- statements ----------------------------------------------------
    def block(self, stmts: Iterable[ast.stmt], mult: float, depth: int) -> None:
        for st in stmts:
            self.stmt(st, mult, depth)

    def stmt(self, st: ast.stmt, mult: float, depth: int) -> None:
        if isinstance(st, (ast.For, ast.AsyncFor, ast.While)):
            self.n_loops += 1
            self.max_depth = max(self.max_depth, depth + 1)
            if isinstance(st, ast.While):
                trip = _while_trip(st.test, self.env)
                self.expr(st.test, mult, depth)
            else:
                trip = _iter_trip(st.iter, self.env)
                self.expr(st.iter, mult, depth)
            if trip is None:
                self.n_unknown += 1
                trip = DEFAULT_TRIP
            inner = mult * trip
            loops_before = self.n_loops
            self.block(st.body, inner, depth + 1)
            if self.n_loops == loops_before:          # innermost (helpers inlined count as nested)
                self.iter_total += inner
                if self._grows_sequence(st.body):
                    self.generate_loop = True
            self.block(st.orelse, mult, depth)
            return
        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
            self.local_funcs[st.name] = st      # walked where it is called
            return
        if isinstance(st, ast.ClassDef):
            return
        if isinstance(st, ast.With):
            for item in st.items:
                ce = item.context_expr
                if isinstance(ce, ast.Call) and _call_name(ce) in ("no_grad", "inference_mode"):
                    self.has_no_grad = True
                self.expr(ce, mult, depth)
            self.block(st.body, mult, depth)
            return
        if isinstance(st, ast.If):
            self.expr(st.test, mult, depth)
            self.block(st.body, mult, depth)
            self.block(st.orelse, mult, depth)
            return
        if isinstance(st, ast.Try):
            self.block(st.body, mult, depth)
            for h in st.handlers:
                self.block(h.body, mult, depth)
            self.block(st.orelse, mult, depth)
            self.block(st.finalbody, mult, depth)
            return
        for child in ast.iter_child_nodes(st):
            if isinstance(child, ast.expr):
                self.expr(child, mult, depth)
        if isinstance(st, ast.Assign):
            self._note_batch(st)

    def _note_batch(self, st: ast.Assign) -> None:
        for t in st.targets:
            if isinstance(t, ast.Name) and t.id.lower() in _BATCH_NAMES:
                v = _eval(st.value, self.env)
                if v:
                    self.batch = max(self.batch, v)

    @staticmethod
    def _grows_sequence(body: list) -> bool:
        """``seq = torch.cat([seq, nxt], ...)`` inside a loop: autoregressive decoding."""
        for st in body:
            if isinstance(st, ast.Assign) and isinstance(st.value, ast.Call)                     and _call_name(st.value) in ("cat", "hstack", "column_stack"):
                tgt = {t.id for t in st.targets if isinstance(t, ast.Name)}
                for a in ast.walk(st.value):
                    if isinstance(a, ast.Name) and a.id in tgt:
                        return True
        return False

    # -- expressions ---------------------------------------------------
    def expr(self, node: ast.AST, mult: float, depth: int) -> None:
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            # a comprehension is a loop nest: each generator multiplies the trip
            trip = 1.0
            for g in node.generators:
                self.expr(g.iter, mult * trip, depth)
                t = _iter_trip(g.iter, self.env)
                self.n_loops += 1
                if t is None:
                    self.n_unknown += 1
                    t = DEFAULT_TRIP
                trip *= t
                for cond in g.ifs:
                    self.expr(cond, mult * trip, depth)
            inner_depth = depth + len(node.generators)
            self.max_depth = max(self.max_depth, inner_depth)
            loops_before = self.n_loops
            inner = mult * trip
            if isinstance(node, ast.DictComp):
                self.expr(node.key, inner, inner_depth)
                self.expr(node.value, inner, inner_depth)
            else:
                self.expr(node.elt, inner, inner_depth)
            if self.n_loops == loops_before:
                self.iter_total += inner
            return
        if isinstance(node, ast.Lambda):
            return                                # runs wherever it is called
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
            self.w_matmul += mult
        elif isinstance(node, ast.Call):
            self.call(node, mult, depth)
        for child in ast.iter_child_nodes(node):
            self.expr(child, mult, depth)

    def call(self, c: ast.Call, mult: float, depth: int) -> None:
        name = _call_name(c)
        self.w_calls += mult
        self.names_called.add(name)
        if name == "backward":
            self.w_backward += mult
        elif name == "step" and isinstance(c.func, ast.Attribute):
            owner = c.func.value
            oname = owner.id if isinstance(owner, ast.Name) else (owner.attr if isinstance(owner, ast.Attribute) else "")
            if "sched" not in oname.lower():
                self.w_opt_step += mult
        if name in _MATMUL:
            self.w_matmul += mult
        if name in _CONV:
            self.w_conv += mult
        if name in _SYNC or name == "print":
            self.w_sync += mult
        if name in _FACTORIES:
            e = _shape_elems(c, self.env)
            if e:
                self.alloc += e * mult
        lp = _layer_params(c, self.env)
        if lp:
            self.layer_params += lp
        for kw in c.keywords:
            if kw.arg in ("batch_size",):
                v = _eval(kw.value, self.env)
                if v:
                    self.batch = max(self.batch, v)
            elif kw.arg in _EPOCH_KWS:
                v = _eval(kw.value, self.env)
                if v:
                    self.kw_epochs = max(self.kw_epochs, v)
            elif kw.arg in _STEP_KWS:
                v = _eval(kw.value, self.env)
                if v:
                    self.kw_steps = max(self.kw_steps, v)
        # A bare-name call that is not a builtin is most likely a model
        # (``model(x)``, ``net(xb)``) or a helper defined in the cell; a
        # helper's body is walked in place, once per call site, so loops
        # inside it multiply with the caller's loops.
        if isinstance(c.func, ast.Name) and name not in _NOT_FORWARD:
            fn = self.local_funcs.get(name)
            if fn is not None:
                if name not in self._stack:
                    self._stack.add(name)
                    self.block(fn.body, mult, depth)
                    self._stack.discard(name)
            elif name[:1].islower() or name in ("Net", "Model"):
                self.w_forward += mult


# ----------------------------------------------------------------------
# public API
# ----------------------------------------------------------------------
def _parse(code: str) -> Optional[ast.Module]:
    try:
        return ast.parse(code)
    except SyntaxError:
        # IPython magics and shell escapes: drop the offending lines
        lines = [ln for ln in code.splitlines() if not ln.lstrip().startswith(("%", "!", "?"))]
        try:
            return ast.parse("\n".join(lines))
        except SyntaxError:
            return None


def classify(code: str) -> str:
    """Static cell class, the analyzer's training / inference / other label."""
    f = extract(code)
    if f["is_training"]:
        return "training"
    if f["is_inference"]:
        return "inference"
    return "other"


def extract(code: str, ref_bytes: float = 0.0, context: str | Iterable[str] = "") -> dict:
    """Raw (untransformed) features of one cell. ``context`` is the source
    of upstream cells, used only to resolve numeric constants."""
    env: dict = {}
    ctx = [context] if isinstance(context, str) else list(context)
    for src in ctx:
        t = _parse(src) if src else None
        if t is not None:
            _harvest_constants(t, env)
    tree = _parse(code)
    raw = {k: 0.0 for k in _RAW_KEYS}
    raw["ref_bytes"] = float(ref_bytes or 0.0)
    if tree is None:
        return raw
    # constants assigned in the cell itself, before its loops run
    for st in tree.body:
        if isinstance(st, (ast.Assign, ast.AnnAssign)):
            _harvest_constants(st, env)
    w = _Walker(env)
    w.block(tree.body, 1.0, 0)
    consts = [abs(n.value) for n in ast.walk(tree)
              if isinstance(n, ast.Constant) and _num(n.value) is not None and not isinstance(n.value, bool)]
    names = w.names_called
    raw.update({
        "loc": float(sum(1 for ln in code.splitlines() if ln.strip() and not ln.strip().startswith("#"))),
        "n_loops": float(w.n_loops),
        "max_depth": float(w.max_depth),
        "n_unknown_loops": float(w.n_unknown),
        "iter_total": max(1.0, w.iter_total),
        "w_calls": w.w_calls,
        "w_forward": w.w_forward,
        "w_backward": w.w_backward,
        "w_opt_step": w.w_opt_step,
        "w_matmul": w.w_matmul,
        "w_conv": w.w_conv,
        "w_sync": w.w_sync,
        "batch": w.batch,
        "max_const": max(consts) if consts else 0.0,
        "alloc_elems": w.alloc,
        "layer_params": w.layer_params,
        "kw_epochs": w.kw_epochs,
        "kw_steps": w.kw_steps,
        "is_training": float(w.w_backward > 0 or w.w_opt_step > 0 or "fit" in names),
        "is_inference": float(w.w_backward == 0 and (w.has_no_grad or "eval" in names or w.w_forward > 0
                                                     or "generate" in names)),
        "has_no_grad": float(w.has_no_grad),
        "has_linalg": float(bool(names & _LINALG)),
        "has_fft": float(bool(names & _FFT)),
        "has_sort": float(bool(names & _SORT)),
        "has_attention": float(bool(names & _ATTN)),
        "has_generate_loop": float(w.generate_loop or "generate" in names),
    })
    return raw


_RAW_KEYS = (
    "loc", "n_loops", "max_depth", "n_unknown_loops", "iter_total", "w_calls", "w_forward",
    "w_backward", "w_opt_step", "w_matmul", "w_conv", "w_sync", "batch", "max_const",
    "alloc_elems", "layer_params", "kw_epochs", "kw_steps", "is_training", "is_inference",
    "has_no_grad", "has_linalg", "has_fft", "has_sort", "has_attention", "has_generate_loop",
    "ref_bytes",
)


def vector(raw: dict) -> tuple:
    """Model input in ``FEATURE_NAMES`` order: magnitudes log1p'd."""
    out = []
    for name in FEATURE_NAMES:
        if name.startswith("log_"):
            out.append(math.log1p(max(0.0, float(raw.get(name[4:], 0.0)))))
        else:
            out.append(float(raw.get(name, 0.0)))
    return tuple(out)


def features(code: str, ref_bytes: float = 0.0, context: str | Iterable[str] = "") -> tuple:
    """``vector(extract(...))``: the tuple stored on ``Cell.features``."""
    return vector(extract(code, ref_bytes, context))


def iter_total_of(vec: tuple) -> float:
    """Recover ``iter_total`` from a feature vector (for the hint predictor)."""
    if not vec:
        return 1.0
    return max(1.0, math.expm1(vec[FEATURE_NAMES.index("log_iter_total")]))


def value_of(vec: tuple, name: str) -> float:
    """Raw value of one feature from a vector (``log_`` features are expm1'd)."""
    if not vec:
        return 0.0
    v = vec[FEATURE_NAMES.index(name)]
    return math.expm1(v) if name.startswith("log_") else v
