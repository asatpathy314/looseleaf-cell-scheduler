"""Templated PyTorch notebook cells for runtime measurement.

A *template* is a notebook's setup cell (data, model, optimizer) plus a
set of *variants*: cells that reference that state and differ in their
loop constants (steps, epochs, batch size, ...), the way a user edits a
cell and runs it again. Variants of one template share a ``template_id``
(the notebook cell keeps its id while its code hash changes), which is
what lets a scheduler rescale a known runtime by the change in loop
steps.

Twelve families cover training, inference and "other" GPU work::

    mlp_train  cnn_train  transformer_train  rnn_train  helper_train
    inference  lm_generate  eval_metrics  kmeans
    matmul  linalg  preprocess

A rough FLOP model drops variants expected to run longer than
``MAX_EST_S`` on the GTX 1650, so a full measurement pass stays near an
hour. Output: ``data/corpus.jsonl``, one template per line.

    python -m gpu.corpus --out data/corpus.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass, field

MAX_EST_S = 45.0
GPU_FLOPS = 1.2e12          # effective fp32 FLOP/s used by the estimator
STEP_OVERHEAD_S = 6e-4      # Python + launch overhead per loop iteration (rough)

PRELUDE = (
    "import math\n"
    "import torch\n"
    "import torch.nn as nn\n"
    "import torch.nn.functional as F\n"
)


@dataclass
class Variant:
    variant_id: str
    code: str
    params: dict
    est_s: float


@dataclass
class Template:
    template_id: str
    family: str
    setup: str
    params: dict
    variants: list = field(default_factory=list)

    def add(self, vid: str, code: str, params: dict, est_s: float) -> None:
        if est_s <= MAX_EST_S:
            self.variants.append(Variant(f"{self.template_id}/{vid}", code.strip() + "\n", params, round(est_s, 3)))


def _est(flops: float, iters: float) -> float:
    return flops / GPU_FLOPS + iters * STEP_OVERHEAD_S


def _tid(family: str, i: int) -> str:
    return f"{family}-t{i}"


# ----------------------------------------------------------------------
# training families
# ----------------------------------------------------------------------
def mlp_setup(n: int, d_in: int, width: int, depth: int) -> str:
    return f"""
torch.manual_seed(0)
N, D_IN = {n}, {d_in}
X = torch.randn(N, D_IN, device="cuda")
y = torch.randint(0, 10, (N,), device="cuda")
layers, d = [], D_IN
for _ in range({depth}):
    layers += [nn.Linear(d, {width}), nn.ReLU()]
    d = {width}
model = nn.Sequential(*layers, nn.Linear(d, 10)).cuda()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
"""


def mlp_params(d_in: int, width: int, depth: int) -> float:
    return d_in * width + (depth - 1) * width * width + width * 10


def fam_mlp_train() -> list:
    out = []
    grid = [(20000, 784, 256, 2), (50000, 784, 512, 3), (50000, 784, 1024, 2),
            (30000, 1024, 2048, 3), (100000, 256, 1024, 4), (50000, 784, 2048, 2)]
    for i, (n, d_in, w, depth) in enumerate(grid):
        t = Template(_tid("mlp_train", i), "mlp_train", mlp_setup(n, d_in, w, depth),
                     {"n": n, "d_in": d_in, "width": w, "depth": depth})
        p = mlp_params(d_in, w, depth)
        for steps, batch in [(50, 128), (300, 512), (1000, 64), (2000, 512)]:
            t.add(f"steps{steps}_b{batch}", f"""
batch_size = {batch}
for step in range({steps}):
    idx = torch.randint(0, N, (batch_size,), device="cuda")
    loss = F.cross_entropy(model(X[idx]), y[idx])
    opt.zero_grad()
    loss.backward()
    opt.step()
print(f"step {{step}}: loss {{loss.item():.4f}}")
""", {"steps": steps, "batch": batch, "style": "steps"}, _est(6 * p * batch * steps, steps))
        for epochs, batch in [(1, 256), (2, 1024)]:
            iters = epochs * -(-n // batch)
            t.add(f"epochs{epochs}_b{batch}", f"""
EPOCHS = {epochs}
BATCH = {batch}
for epoch in range(EPOCHS):
    perm = torch.randperm(N, device="cuda")
    for i in range(0, N, BATCH):
        idx = perm[i:i + BATCH]
        loss = F.cross_entropy(model(X[idx]), y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    print(f"epoch {{epoch}}: loss {{loss.item():.4f}}")
""", {"epochs": epochs, "batch": batch, "style": "epochs"}, _est(6 * p * n * epochs, iters))
        steps, batch = 200, 256
        t.add(f"while{steps}_b{batch}", f"""
step = 0
while step < {steps}:
    idx = torch.randint(0, N, ({batch},), device="cuda")
    loss = F.cross_entropy(model(X[idx]), y[idx])
    opt.zero_grad(); loss.backward(); opt.step()
    step += 1
""", {"steps": steps, "batch": batch, "style": "while"}, _est(6 * p * batch * steps, steps))
        out.append(t)
    return out


def fam_cnn_train() -> list:
    out = []
    grid = [(16, 2, 5000), (32, 2, 10000), (32, 3, 10000), (64, 2, 5000), (64, 3, 10000), (24, 3, 8000)]
    for i, (c, blocks, n) in enumerate(grid):
        setup = f"""
torch.manual_seed(0)
N_IMG = {n}
X = torch.randn(N_IMG, 3, 32, 32, device="cuda")
y = torch.randint(0, 10, (N_IMG,), device="cuda")
def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(), nn.MaxPool2d(2))
chans = [3] + [{c} * 2 ** k for k in range({blocks})]
model = nn.Sequential(*[block(a, b) for a, b in zip(chans, chans[1:])], nn.Flatten(), nn.LazyLinear(10)).cuda()
model(X[:2])
opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
"""
        t = Template(_tid("cnn_train", i), "cnn_train", setup, {"c": c, "blocks": blocks, "n": n})
        # forward FLOPs per image: sum over blocks of H*W*cin*cout*9*2
        f_img, hw, cin = 0.0, 32 * 32, 3
        for k in range(blocks):
            cout = c * 2 ** k
            f_img += hw * cin * cout * 9 * 2
            hw //= 4
            cin = cout
        for steps, batch in [(20, 32), (100, 128), (400, 128), (200, 256)]:
            t.add(f"steps{steps}_b{batch}", f"""
for step in range({steps}):
    idx = torch.randint(0, N_IMG, ({batch},), device="cuda")
    loss = F.cross_entropy(model(X[idx]), y[idx])
    opt.zero_grad()
    loss.backward()
    opt.step()
print(f"loss {{loss.item():.4f}}")
""", {"steps": steps, "batch": batch, "style": "steps"}, _est(3 * f_img * batch * steps, steps))
        for epochs, batch in [(1, 256), (2, 64)]:
            iters = epochs * -(-n // batch)
            t.add(f"epochs{epochs}_b{batch}", f"""
EPOCHS, BATCH = {epochs}, {batch}
model.train()
for epoch in range(EPOCHS):
    for i in range(0, N_IMG, BATCH):
        loss = F.cross_entropy(model(X[i:i + BATCH]), y[i:i + BATCH])
        opt.zero_grad()
        loss.backward()
        opt.step()
    print(epoch, loss.item())
""", {"epochs": epochs, "batch": batch, "style": "epochs"}, _est(3 * f_img * n * epochs, iters))
        out.append(t)
    return out


def transformer_setup(V: int, D: int, L: int, T: int, n_tok: int, train: bool) -> str:
    s = f"""
torch.manual_seed(0)
V, D, L, T = {V}, {D}, {L}, {T}
data = torch.randint(0, V, ({n_tok},), device="cuda")
emb = nn.Embedding(V, D).cuda()
enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(D, 4, 4 * D, dropout=0.0, batch_first=True), L,
                            enable_nested_tensor=False).cuda()
head = nn.Linear(D, V).cuda()
"""
    if train:
        s += """params = [*emb.parameters(), *enc.parameters(), *head.parameters()]
opt = torch.optim.AdamW(params, lr=3e-4)
mask = nn.Transformer.generate_square_subsequent_mask(T, device="cuda")
"""
    else:
        s += "emb.eval(); enc.eval(); head.eval()\n"
    return s


def transformer_flops_per_token(V: int, D: int, L: int, T: int) -> float:
    return 2 * (12 * D * D * L + D * V) + 4 * T * D * L


def fam_transformer_train() -> list:
    out = []
    grid = [(1000, 128, 2, 64, 200000), (2000, 128, 4, 128, 200000), (4000, 256, 2, 64, 500000),
            (4000, 256, 4, 128, 500000), (8000, 192, 3, 96, 300000), (1000, 256, 2, 128, 200000)]
    for i, (V, D, L, T, n_tok) in enumerate(grid):
        t = Template(_tid("transformer_train", i), "transformer_train",
                     transformer_setup(V, D, L, T, n_tok, True), {"V": V, "D": D, "L": L, "T": T})
        fpt = transformer_flops_per_token(V, D, L, T)
        for steps, batch in [(10, 32), (50, 8), (50, 64), (100, 16), (200, 32), (400, 8)]:
            t.add(f"steps{steps}_b{batch}", f"""
batch = {batch}
for it in range({steps}):
    ix = torch.randint(0, data.numel() - T - 1, (batch,), device="cuda")
    chunk = data[ix[:, None] + torch.arange(T + 1, device="cuda")]
    logits = head(enc(emb(chunk[:, :-1]), mask=mask, is_causal=True))
    loss = F.cross_entropy(logits.reshape(-1, V), chunk[:, 1:].reshape(-1))
    opt.zero_grad()
    loss.backward()
    opt.step()
print(f"loss {{loss.item():.3f}}")
""", {"steps": steps, "batch": batch}, _est(3 * fpt * batch * T * steps, steps))
        out.append(t)
    return out


def fam_rnn_train() -> list:
    out = []
    grid = [(5000, 50, 128, 1), (5000, 100, 256, 1), (10000, 50, 256, 2), (5000, 100, 512, 2),
            (20000, 25, 128, 2), (8000, 75, 384, 1)]
    for i, (nseq, T, h, layers) in enumerate(grid):
        setup = f"""
torch.manual_seed(0)
NSEQ, T, F_IN = {nseq}, {T}, 64
Xs = torch.randn(NSEQ, T, F_IN, device="cuda")
ys = torch.randn(NSEQ, 1, device="cuda")
rnn = nn.LSTM(F_IN, {h}, num_layers={layers}, batch_first=True).cuda()
reg = nn.Linear({h}, 1).cuda()
opt = torch.optim.Adam([*rnn.parameters(), *reg.parameters()], lr=1e-3)
"""
        t = Template(_tid("rnn_train", i), "rnn_train", setup, {"nseq": nseq, "T": T, "h": h, "layers": layers})
        f_seq = 0.0
        cin = 64
        for _ in range(layers):
            f_seq += 2 * 4 * h * (cin + h) * T
            cin = h
        for steps, batch in [(20, 32), (100, 32), (400, 32), (20, 128), (100, 128), (300, 128)]:
            t.add(f"steps{steps}_b{batch}", f"""
for step in range({steps}):
    idx = torch.randint(0, NSEQ, ({batch},), device="cuda")
    out, _ = rnn(Xs[idx])
    loss = F.mse_loss(reg(out[:, -1]), ys[idx])
    opt.zero_grad()
    loss.backward()
    opt.step()
print(loss.item())
""", {"steps": steps, "batch": batch}, _est(3 * f_seq * batch * steps * 2.0, steps))
        out.append(t)
    return out


def fam_helper_train() -> list:
    """Training through a helper whose inner trip count is not static."""
    out = []
    grid = [(20000, 784, 512, 2), (50000, 784, 1024, 2), (40000, 512, 2048, 2), (100000, 256, 512, 3)]
    for i, (n, d_in, w, depth) in enumerate(grid):
        t = Template(_tid("helper_train", i), "helper_train", mlp_setup(n, d_in, w, depth),
                     {"n": n, "d_in": d_in, "width": w, "depth": depth})
        p = mlp_params(d_in, w, depth)
        for epochs, batch in [(1, 128), (2, 128), (4, 128), (1, 1024), (3, 1024), (6, 1024)]:
            iters = epochs * -(-n // batch)
            t.add(f"epochs{epochs}_b{batch}", f"""
def train_one_epoch(model, X, y, bs):
    perm = torch.randperm(X.shape[0], device="cuda")
    total = 0.0
    for i in range(0, X.shape[0], bs):
        idx = perm[i:i + bs]
        loss = F.cross_entropy(model(X[idx]), y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.detach()
    return total

for epoch in range({epochs}):
    total = train_one_epoch(model, X, y, {batch})
    print(epoch, total.item())
""", {"epochs": epochs, "batch": batch}, _est(6 * p * n * epochs, iters))
        out.append(t)
    return out


# ----------------------------------------------------------------------
# inference families
# ----------------------------------------------------------------------
def fam_inference() -> list:
    out = []
    configs = [
        ("mlp", {"n": 20000, "d_in": 784, "width": 1024}),
        ("mlp", {"n": 50000, "d_in": 1024, "width": 2048}),
        ("cnn", {"n": 5000, "c": 32, "blocks": 3}),
        ("cnn", {"n": 5000, "c": 64, "blocks": 2}),
        ("tfm", {"V": 2000, "D": 128, "L": 2, "T": 64}),
        ("tfm", {"V": 4000, "D": 256, "L": 4, "T": 128}),
    ]
    for i, (kind, cfg) in enumerate(configs):
        if kind == "mlp":
            setup = f"""
torch.manual_seed(0)
Xtest = torch.randn({cfg['n']}, {cfg['d_in']}, device="cuda")
model = nn.Sequential(nn.Linear({cfg['d_in']}, {cfg['width']}), nn.ReLU(), nn.Linear({cfg['width']}, {cfg['width']}),
                      nn.ReLU(), nn.Linear({cfg['width']}, 10)).cuda().eval()
"""
            f_item = 2 * (cfg["d_in"] * cfg["width"] + cfg["width"] ** 2 + cfg["width"] * 10)
            body = "logits = model(xb)"
            sample = 'Xtest[torch.randint(0, Xtest.shape[0], ({b},), device="cuda")]'
            grid = [(10, 256), (50, 1024), (200, 256), (200, 1024), (1000, 64), (500, 1024)]
        elif kind == "cnn":
            c, blocks = cfg["c"], cfg["blocks"]
            setup = f"""
torch.manual_seed(0)
Xtest = torch.randn({cfg['n']}, 3, 32, 32, device="cuda")
def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(), nn.MaxPool2d(2))
chans = [3] + [{c} * 2 ** k for k in range({blocks})]
model = nn.Sequential(*[block(a, b) for a, b in zip(chans, chans[1:])], nn.Flatten(), nn.LazyLinear(10)).cuda()
model(Xtest[:2])
model.eval()
"""
            f_item, hw, cin = 0.0, 1024, 3
            for k in range(blocks):
                cout = c * 2 ** k
                f_item += hw * cin * cout * 9 * 2
                hw //= 4
                cin = cout
            body = "logits = model(xb)"
            sample = 'Xtest[torch.randint(0, Xtest.shape[0], ({b},), device="cuda")]'
            grid = [(10, 64), (50, 256), (200, 64), (200, 256), (1000, 32), (500, 128)]
        else:
            V, D, L, T = cfg["V"], cfg["D"], cfg["L"], cfg["T"]
            setup = transformer_setup(V, D, L, T, 100000, False) + 'cls_head = nn.Linear(D, 10).cuda().eval()\n'
            f_item = transformer_flops_per_token(V, D, L, T) * T
            body = "logits = cls_head(enc(emb(xb)).mean(1))"
            sample = 'data[torch.randint(0, data.numel() - T, ({b},), device="cuda")[:, None] + torch.arange(T, device="cuda")]'
            grid = [(10, 16), (50, 64), (200, 16), (200, 64), (1000, 8), (300, 32)]
        t = Template(_tid("inference", i), "inference", setup, dict(cfg, kind=kind))
        for nb, b in grid:
            t.add(f"nb{nb}_b{b}", f"""
preds = []
with torch.no_grad():
    for i in range({nb}):
        xb = {sample.format(b=b)}
        {body}
        preds.append(logits.argmax(1))
preds = torch.cat(preds)
print(preds.bincount(minlength=10).tolist())
""", {"n_batches": nb, "batch": b}, _est(f_item * b * nb, nb))
        out.append(t)
    return out


def fam_lm_generate() -> list:
    out = []
    grid = [(1000, 128, 2, 64), (4000, 256, 4, 128), (2000, 192, 3, 96), (8000, 256, 2, 128)]
    for i, (V, D, L, T) in enumerate(grid):
        t = Template(_tid("lm_generate", i), "lm_generate", transformer_setup(V, D, L, T, 100000, False),
                     {"V": V, "D": D, "L": L, "T": T})
        fpt = transformer_flops_per_token(V, D, L, T)
        for new_tokens, batch in [(20, 1), (100, 1), (300, 1), (20, 32), (100, 8), (300, 32)]:
            ctx = sum(min(8 + k, T) for k in range(new_tokens))
            t.add(f"tok{new_tokens}_b{batch}", f"""
with torch.no_grad():
    seq = torch.randint(0, V, ({batch}, 8), device="cuda")
    for t in range({new_tokens}):
        ctx = seq[:, -T:]
        logits = head(enc(emb(ctx)))[:, -1]
        nxt = torch.multinomial(F.softmax(logits / 0.8, dim=-1), 1)
        seq = torch.cat([seq, nxt], dim=1)
print(seq.shape)
""", {"new_tokens": new_tokens, "batch": batch}, _est(fpt * batch * ctx, new_tokens * 3))
        out.append(t)
    return out


def fam_eval_metrics() -> list:
    out = []
    grid = [(20000, 784, 512), (50000, 784, 1024), (100000, 256, 512), (50000, 1024, 2048),
            (200000, 128, 256), (100000, 784, 1024)]
    for i, (n, d_in, w) in enumerate(grid):
        setup = f"""
torch.manual_seed(0)
N, D_IN = {n}, {d_in}
Xval = torch.randn(N, D_IN, device="cuda")
yval = torch.randint(0, 10, (N,), device="cuda")
model = nn.Sequential(nn.Linear(D_IN, {w}), nn.ReLU(), nn.Linear({w}, {w}), nn.ReLU(), nn.Linear({w}, 10)).cuda().eval()
"""
        t = Template(_tid("eval_metrics", i), "eval_metrics", setup, {"n": n, "d_in": d_in, "width": w})
        f_item = 2 * (d_in * w + w * w + w * 10)
        for passes, bs in [(1, 256), (3, 256), (10, 256), (1, 2048), (3, 2048), (10, 2048)]:
            iters = passes * -(-n // bs)
            t.add(f"p{passes}_bs{bs}", f"""
BS = {bs}
cm = torch.zeros(10, 10, dtype=torch.long, device="cuda")
correct = 0
with torch.no_grad():
    for _ in range({passes}):
        for i in range(0, N, BS):
            pred = model(Xval[i:i + BS]).argmax(1)
            correct += (pred == yval[i:i + BS]).sum().item()
            cm += torch.bincount(yval[i:i + BS] * 10 + pred, minlength=100).view(10, 10)
print(correct / (N * {passes}))
""", {"passes": passes, "batch": bs}, _est(f_item * n * passes, iters * 2))
        out.append(t)
    return out


def fam_kmeans() -> list:
    out = []
    grid = [(20000, 32), (50000, 64), (100000, 64), (200000, 16), (50000, 256), (100000, 128)]
    for i, (n, d) in enumerate(grid):
        setup = f"""
torch.manual_seed(0)
E = torch.randn({n}, {d}, device="cuda")
"""
        t = Template(_tid("kmeans", i), "kmeans", setup, {"n": n, "d": d})
        for k, iters in [(8, 5), (8, 20), (8, 50), (32, 5), (32, 20), (32, 50)]:
            t.add(f"k{k}_it{iters}", f"""
K = {k}
C = E[torch.randperm(E.shape[0], device="cuda")[:K]].clone()
for it in range({iters}):
    assign = torch.cdist(E, C).argmin(1)
    C = torch.stack([E[assign == j].mean(0) for j in range(K)])
inertia = (E - C[assign]).pow(2).sum().item()
print(inertia)
""", {"k": k, "iters": iters}, _est(3 * n * d * k * iters, iters * k * 2))
        out.append(t)
    return out


# ----------------------------------------------------------------------
# "other" families
# ----------------------------------------------------------------------
def fam_matmul() -> list:
    out = []
    grid = [(512, "float32"), (1024, "float32"), (2048, "float32"), (4096, "float32"),
            (2048, "float16"), (4096, "float16")]
    for i, (n, dtype) in enumerate(grid):
        t = Template(_tid("matmul", i), "matmul", "", {"n": n, "dtype": dtype})
        rate = 2.0 if dtype == "float16" else 1.0
        for reps in [5, 25, 100, 400]:
            t.add(f"r{reps}", f"""
N = {n}
A = torch.randn(N, N, device="cuda", dtype=torch.{dtype})
B = torch.randn(N, N, device="cuda", dtype=torch.{dtype})
for _ in range({reps}):
    C = A @ B
torch.cuda.synchronize()
print(C.float().norm().item())
""", {"reps": reps}, _est(2 * n ** 3 * reps / rate, reps))
        out.append(t)
    return out


def fam_linalg() -> list:
    out = []
    # rough single-call seconds on a GTX 1650-class GPU, for the estimator only
    grid = [("svd", 512, 0.15), ("svd", 1024, 0.6), ("eigh", 1024, 0.25), ("eigh", 2048, 1.2),
            ("qr", 2048, 0.25), ("inv", 2048, 0.12)]
    for i, (op, n, one) in enumerate(grid):
        t = Template(_tid("linalg", i), "linalg", "", {"op": op, "n": n})
        for reps in [1, 3, 10]:
            t.add(f"r{reps}", f"""
M = torch.randn({n}, {n}, device="cuda")
S = M @ M.T + {n} * torch.eye({n}, device="cuda")
for _ in range({reps}):
    out = torch.linalg.{op}(S)
torch.cuda.synchronize()
print(type(out).__name__)
""", {"reps": reps}, one * reps)
        out.append(t)
    return out


def fam_preprocess() -> list:
    out = []
    grid = [(200000, 16), (500000, 32), (1000000, 16), (1000000, 32), (250000, 64), (2000000, 8)]
    for i, (rows, cols) in enumerate(grid):
        setup = f"""
torch.manual_seed(0)
raw = torch.randn({rows}, {cols}, device="cuda") * 3 + 1
"""
        t = Template(_tid("preprocess", i), "preprocess", setup, {"rows": rows, "cols": cols})
        elems = rows * cols
        for reps in [5, 20, 80]:
            t.add(f"sort_r{reps}", f"""
for _ in range({reps}):
    mu = raw.mean(0, keepdim=True)
    sd = raw.std(0, keepdim=True)
    z = ((raw - mu) / (sd + 1e-6)).clamp_(-3, 3)
    srt, order = torch.sort(z, dim=0)
    q = srt[[int(0.05 * {rows}), int(0.5 * {rows}), int(0.95 * {rows})]]
print(q.shape)
""", {"reps": reps, "style": "sort"}, _est(elems * 60 * reps, reps * 8))
            t.add(f"fft_r{reps}", f"""
for _ in range({reps}):
    spec = torch.fft.rfft(raw, dim=0)
    spec[{rows // 20}:] = 0
    smooth = torch.fft.irfft(spec, n=raw.shape[0], dim=0)
    resid = (raw - smooth).pow(2).mean().item()
print(resid)
""", {"reps": reps, "style": "fft"}, _est(elems * 40 * reps, reps * 6))
        out.append(t)
    return out


FAMILIES = {
    "mlp_train": fam_mlp_train, "cnn_train": fam_cnn_train, "transformer_train": fam_transformer_train,
    "rnn_train": fam_rnn_train, "helper_train": fam_helper_train, "inference": fam_inference,
    "lm_generate": fam_lm_generate, "eval_metrics": fam_eval_metrics, "kmeans": fam_kmeans,
    "matmul": fam_matmul, "linalg": fam_linalg, "preprocess": fam_preprocess,
}


def build() -> list:
    out = []
    for fn in FAMILIES.values():
        for t in fn():
            if t.variants:
                t.setup = PRELUDE + t.setup.strip() + "\n"
                out.append(t)
    return out


LONG_FAMILIES = ("mlp_train", "cnn_train", "transformer_train", "rnn_train", "helper_train",
                 "lm_generate", "inference")
# where each loop parameter appears literally in a variant's code
_LOOP_PATTERNS = {
    "steps": ["range({v})", "while step < {v}"],
    "epochs": ["EPOCHS = {v}\n", "EPOCHS, BATCH = {v}, ", "for epoch in range({v})"],
    "new_tokens": ["range({v})"],
    "n_batches": ["range({v})"],
}


def long_variants(corpus_path: str, cells_path: str, lo_s: float = 15.0, hi_s: float = 60.0,
                  seed: int = 0) -> list:
    """One long variant per template of the long-running families: the
    template's longest measured variant with its main loop constant scaled
    so the cell should run ``lo_s``–``hi_s`` seconds (log-uniform target)."""
    import math
    import random
    rng = random.Random(seed)
    measured = {}
    for ln in open(cells_path):
        if ln.strip():
            r = json.loads(ln)
            if not r.get("error") and r.get("exec_s"):
                measured[r["cell_id"]] = r["exec_s"]
    out = []
    for ln in open(corpus_path):
        t = json.loads(ln)
        if t["family"] not in LONG_FAMILIES:
            continue
        cands = [v for v in t["variants"] if v["variant_id"] in measured
                 and any(k in v["params"] for k in _LOOP_PATTERNS) and measured[v["variant_id"]] > 0.05]
        if not cands:
            continue
        v = max(cands, key=lambda v: measured[v["variant_id"]])
        key = next(k for k in _LOOP_PATTERNS if k in v["params"])
        old = int(v["params"][key])
        target = math.exp(rng.uniform(math.log(lo_s), math.log(hi_s)))
        new = max(old + 1, int(round(old * target / measured[v["variant_id"]])))
        code = None
        for pat in _LOOP_PATTERNS[key]:
            a = pat.format(v=old)
            if a in v["code"]:
                code = v["code"].replace(a, pat.format(v=new), 1)
                break
        if code is None:
            continue
        params = dict(v["params"], **{key: new, "long": True})
        variant = Variant(f"{t['template_id']}/long_{key}{new}", code, params, round(target, 2))
        out.append(Template(t["template_id"], t["family"], t["setup"], t["params"], [variant]))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/corpus.jsonl")
    ap.add_argument("--long-from", default=None,
                    help="measured cells.jsonl: write long variants of the corpus at --corpus instead")
    ap.add_argument("--corpus", default="data/corpus.jsonl")
    args = ap.parse_args(argv)
    if args.long_from:
        templates = long_variants(args.corpus, args.long_from)
        with open(args.out, "w") as fh:
            for t in templates:
                fh.write(json.dumps(asdict(t)) + "\n")
        est = sum(v.est_s for t in templates for v in t.variants)
        print(f"{len(templates)} long variants, ~{est / 60:.0f} min of GPU time -> {args.out}")
        return 0
    templates = build()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        for t in templates:
            fh.write(json.dumps(asdict(t)) + "\n")
    n = sum(len(t.variants) for t in templates)
    est = sum(v.est_s for t in templates for v in t.variants)
    fams = {}
    for t in templates:
        fams[t.family] = fams.get(t.family, 0) + len(t.variants)
    print(f"{len(templates)} templates, {n} cells, estimated {est / 60:.0f} min of GPU time per pass")
    for f, k in fams.items():
        print(f"  {f:18s} {k}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
