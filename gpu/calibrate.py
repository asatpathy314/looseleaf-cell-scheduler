"""Calibrate the simulator's CostModel on the local GPU.

Microbenchmarks, each run in fresh subprocesses where process state
matters:

  import_s          cold ``import torch`` in a new interpreter
  cuda_init_s       first CUDA op after import (context creation), and the
                    context's device-memory footprint (NVML)
  restore           bytes -> GPU throughput for three paths, fitted as
                    ``t = overhead + bytes / bw``:
                      pinned    pinned host buffer, async H2D (LooseLeaf's
                                arena-to-GPU path)
                      pageable  ordinary host tensor .to("cuda")
                      file      torch.load(map_location="cuda") from a warm
                                page cache (the testbed's checkpoint store)
  save              torch.save of GPU tensors to the store (checkpoint cost)
  evict             dropping a worker's state: del + gc + empty_cache
  reset             a testbed slot switching sessions with small state
  gpu_share         aggregate throughput of n processes time-sharing the
                    GPU (n = 1..N), as speedup s(n) = n * t1 / t_n

Output: ``data/calibration.json`` with the raw numbers and two cost
models: ``cost_model`` (the testbed's file-backed restore path, used for
calibrated simulations and the testbed comparison) and
``cost_model_pinned`` (an arena-like pinned path). The fork part of a
zygote spawn cannot be measured on Windows; it is a documented constant.

    python -m gpu.calibrate --out data/calibration.json
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import statistics
import subprocess
import sys
import tempfile
import time

FORK_OVERHEAD_S = 0.05      # zygote fork + worker app init (not measurable here; see notes)
RPC_S = 0.01                # /evict HTTP round trip on one host
REMOTE_BW = 1.0e9           # emulated cross-host pull: ~10 GbE effective


def _py(code: str) -> str:
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    if out.returncode != 0:
        raise RuntimeError(out.stderr[-2000:])
    return out.stdout.strip().splitlines()[-1]


def bench_import(n: int) -> dict:
    code = "import time; t=time.perf_counter(); import torch; print(time.perf_counter()-t)"
    vals = [float(_py(code)) for _ in range(n)]
    return {"runs": vals, "median_s": statistics.median(vals)}


def bench_cuda_init(n: int) -> dict:
    code = (
        "import time, torch, pynvml\n"
        "pynvml.nvmlInit(); h = pynvml.nvmlDeviceGetHandleByIndex(0)\n"
        "m0 = pynvml.nvmlDeviceGetMemoryInfo(h).used\n"
        "t = time.perf_counter(); torch.zeros(1, device='cuda'); torch.cuda.synchronize()\n"
        "dt = time.perf_counter() - t\n"
        "m1 = pynvml.nvmlDeviceGetMemoryInfo(h).used\n"
        "a = torch.randn(256, 256, device='cuda'); (a @ a).sum().item()\n"
        "m2 = pynvml.nvmlDeviceGetMemoryInfo(h).used\n"
        "print(dt, m1 - m0, m2 - m0)"
    )
    runs = []
    for _ in range(n):
        dt, ctx, ctx_blas = _py(code).split()
        runs.append((float(dt), int(ctx), int(ctx_blas)))
    return {"runs_s": [r[0] for r in runs], "median_s": statistics.median(r[0] for r in runs),
            "context_mb": statistics.median(r[1] for r in runs) / 2**20,
            "context_with_cublas_mb": statistics.median(r[2] for r in runs) / 2**20}


def _fit(points: list) -> dict:
    """Least squares t = a + b * bytes  ->  overhead a, bandwidth 1/b."""
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    a = my - b * mx
    return {"overhead_s": max(0.0, a), "bw_Bps": 1.0 / b if b > 0 else None,
            "points": [{"bytes": x, "s": y} for x, y in points]}


def bench_restore(sizes_mb: list, reps: int) -> dict:
    import torch
    torch.zeros(1, device="cuda")
    torch.cuda.synchronize()
    out = {"pinned": [], "pageable": [], "file": [], "save": []}
    tmp = tempfile.mkdtemp(prefix="ll_cal_")
    for mb in sizes_mb:
        nbytes = int(mb * 2**20)
        cpu = torch.empty(nbytes // 4, dtype=torch.float32).normal_()
        pinned = cpu.pin_memory()
        path = os.path.join(tmp, f"x{mb}.pt")
        gpu = cpu.to("cuda")
        for name, fn in (
            ("pinned", lambda src=pinned: src.to("cuda", non_blocking=True)),
            ("pageable", lambda src=cpu: src.to("cuda")),
        ):
            fn()
            torch.cuda.synchronize()
            ts = []
            for _ in range(reps):
                t = time.perf_counter()
                y = fn()
                torch.cuda.synchronize()
                ts.append(time.perf_counter() - t)
                del y
            out[name].append((nbytes, statistics.median(ts)))
        ts = []
        for _ in range(reps):
            t = time.perf_counter()
            torch.save({"x": gpu}, path)
            ts.append(time.perf_counter() - t)
        out["save"].append((nbytes, statistics.median(ts)))
        torch.load(path, map_location="cuda", weights_only=True)      # warm the page cache
        ts = []
        for _ in range(reps):
            t = time.perf_counter()
            y = torch.load(path, map_location="cuda", weights_only=True)
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t)
            del y
        out["file"].append((nbytes, statistics.median(ts)))
        del cpu, pinned, gpu
        torch.cuda.empty_cache()
        os.remove(path)
    os.rmdir(tmp)
    return {k: _fit(v) for k, v in out.items()}


def bench_evict(mb_list: list, reps: int) -> dict:
    import gc
    import torch
    torch.zeros(1, device="cuda")
    res = []
    for mb in mb_list:
        ts = []
        for _ in range(reps):
            ns = {f"t{i}": torch.empty(int(mb * 2**20) // 4 // 8, device="cuda") for i in range(8)}
            ns["model"] = torch.nn.Sequential(torch.nn.Linear(512, 512), torch.nn.Linear(512, 10)).cuda()
            torch.cuda.synchronize()
            t = time.perf_counter()
            ns.clear()
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t)
        res.append({"mb": mb, "median_s": statistics.median(ts)})
    return {"points": res, "median_s": statistics.median(p["median_s"] for p in res)}


def _share_worker(kind: str, barrier, q, seconds: float) -> None:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    torch.manual_seed(0)
    if kind == "train":
        model = nn.Sequential(nn.Linear(784, 1024), nn.ReLU(), nn.Linear(1024, 1024), nn.ReLU(),
                              nn.Linear(1024, 10)).cuda()
        opt = torch.optim.Adam(model.parameters())
        X = torch.randn(20000, 784, device="cuda")
        y = torch.randint(0, 10, (20000,), device="cuda")

        def step():
            idx = torch.randint(0, 20000, (256,), device="cuda")
            loss = F.cross_entropy(model(X[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    else:
        A = torch.randn(2048, 2048, device="cuda")

        def step():
            A.matmul(A)
    for _ in range(20):
        step()
    torch.cuda.synchronize()
    # calibrate a fixed amount of work: as many steps as fit in `seconds` alone
    t = time.perf_counter()
    n = 0
    while time.perf_counter() - t < 0.5:
        step()
        n += 1
    torch.cuda.synchronize()
    per = (time.perf_counter() - t) / n
    steps = max(10, int(seconds / per))
    barrier.wait()
    t = time.perf_counter()
    for _ in range(steps):
        step()
    torch.cuda.synchronize()
    q.put((steps, time.perf_counter() - t, per))


def bench_gpu_share(n_max: int, seconds: float) -> dict:
    ctx = mp.get_context("spawn")
    out = {}
    for kind in ("train", "matmul"):
        base_rate = None
        curve = []
        for n in range(1, n_max + 1):
            barrier = ctx.Barrier(n)
            q = ctx.Queue()
            procs = [ctx.Process(target=_share_worker, args=(kind, barrier, q, seconds)) for _ in range(n)]
            for p in procs:
                p.start()
            res = [q.get(timeout=600) for _ in range(n)]
            for p in procs:
                p.join(60)
            # aggregate steps per second of all n processes, relative to one alone
            rate = sum(st / dt for st, dt, _ in res)
            if base_rate is None:
                base_rate = rate
            curve.append({"n": n, "aggregate_steps_per_s": rate, "speedup": rate / base_rate,
                          "per_process_slowdown": n * base_rate / rate})
        out[kind] = curve
    n = len(out["train"])
    out["speedup"] = [round(statistics.mean(out[k][i]["speedup"] for k in ("train", "matmul")), 3)
                      for i in range(n)]
    return out


def bench_reset(reps: int) -> dict:
    import gc
    import torch
    torch.zeros(1, device="cuda")
    ts = []
    for _ in range(reps):
        ns = {"x": torch.randn(1000, 1000, device="cuda"), "m": torch.nn.Linear(100, 100).cuda()}
        exec("y = x.sum()", ns)
        torch.cuda.synchronize()
        t = time.perf_counter()
        ns.clear()
        gc.collect()
        torch.cuda.empty_cache()
        ns = {"__name__": "__notebook__"}
        exec("import torch\nimport torch.nn as nn\nimport torch.nn.functional as F", ns)
        ts.append(time.perf_counter() - t)
    return {"median_s": statistics.median(ts)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/calibration.json")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--share-max", type=int, default=4, help="max concurrent processes for gpu_share")
    ap.add_argument("--share-seconds", type=float, default=6.0)
    args = ap.parse_args(argv)

    import torch
    m = {"device": torch.cuda.get_device_name(0), "torch": torch.__version__, "python": sys.version.split()[0],
         "date": time.strftime("%Y-%m-%dT%H:%M:%S")}
    print("import ...", flush=True)
    m["import"] = bench_import(3)
    print(f"  import torch {m['import']['median_s']:.2f}s", flush=True)
    m["cuda_init"] = bench_cuda_init(3)
    print(f"  cuda init {m['cuda_init']['median_s']:.3f}s, context {m['cuda_init']['context_with_cublas_mb']:.0f} MB",
          flush=True)
    print("restore ...", flush=True)
    m["restore"] = bench_restore([1, 4, 16, 64, 256, 512], args.reps)
    for k, v in m["restore"].items():
        print(f"  {k:9s} overhead {v['overhead_s'] * 1e3:6.2f} ms  bw {v['bw_Bps'] / 1e9:6.2f} GB/s", flush=True)
    m["evict"] = bench_evict([16, 128, 512], args.reps)
    m["reset"] = bench_reset(args.reps)
    print(f"  evict {m['evict']['median_s'] * 1e3:.1f} ms, reset {m['reset']['median_s'] * 1e3:.1f} ms", flush=True)
    print("gpu share ...", flush=True)
    m["gpu_share"] = bench_gpu_share(args.share_max, args.share_seconds)
    print(f"  speedup s(n) = {m['gpu_share']['speedup']}", flush=True)

    spawn = FORK_OVERHEAD_S + m["cuda_init"]["median_s"]
    evict = RPC_S + m["evict"]["median_s"]
    f, p = m["restore"]["file"], m["restore"]["pinned"]
    out = {
        "measured": m,
        "cost_model": {
            "spawn_s": round(spawn, 4), "evict_s": round(evict, 4),
            "restore_bw_local": f["bw_Bps"], "restore_bw_remote": min(REMOTE_BW, f["bw_Bps"]),
            "restore_overhead_s": round(f["overhead_s"], 4), "warm_resident_frac": 0.7,
            "reserved_ttl_s": 600.0,
        },
        "cost_model_pinned": {
            "spawn_s": round(spawn, 4), "evict_s": round(evict, 4),
            "restore_bw_local": p["bw_Bps"], "restore_bw_remote": min(REMOTE_BW, p["bw_Bps"]),
            "restore_overhead_s": round(p["overhead_s"], 4), "warm_resident_frac": 0.7,
            "reserved_ttl_s": 600.0,
        },
        "gpu_share_speedup": m["gpu_share"]["speedup"],
        "import_s": round(m["import"]["median_s"], 3),
        "notes": {
            "spawn_s": f"CUDA context init measured ({m['cuda_init']['median_s']:.3f}s) + {FORK_OVERHEAD_S}s assumed for "
                       "the zygote fork and worker app init, which Windows cannot measure (no fork).",
            "evict_s": f"state teardown measured + {RPC_S}s assumed /evict round trip.",
            "restore_bw_local": "torch.load(map_location='cuda') from a warm page cache: the testbed's store.",
            "restore_bw_remote": f"emulated: min(local, {REMOTE_BW / 1e9:.1f} GB/s ~ 10 GbE). Single host, not measured.",
            "warm_resident_frac": "placeholder for cells without a state key; corpus cells track residency per template.",
            "import_s": "cold `import torch` in a fresh interpreter; used for cells whose packages miss the import cache.",
        },
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    pinned_path = os.path.join(os.path.dirname(args.out) or ".", "calibration_pinned.json")
    with open(pinned_path, "w") as fh:
        json.dump({"cost_model": out["cost_model_pinned"], "gpu_share_speedup": out["gpu_share_speedup"],
                   "notes": "pinned arena-like restore path; see calibration.json"}, fh, indent=2)
    print(f"wrote {args.out} and {pinned_path}")
    print(json.dumps(out["cost_model"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
