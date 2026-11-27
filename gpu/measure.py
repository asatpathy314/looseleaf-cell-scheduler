"""Measure every corpus cell on the local GPU.

The parent process never imports torch. It feeds templates to one worker
subprocess (``multiprocessing`` spawn), which runs a template's setup
cell, warms up on its cheapest variant, then times each variant between
``torch.cuda.synchronize()`` calls:

* 3 runs when the first takes under 1 s, 2 under 8 s, otherwise 1;
  ``exec_s`` is the median;
* peak GPU memory (``max_memory_allocated``) and its delta over the
  memory held before the cell;
* ``restore_bytes``: bytes of the setup state the cell references
  (tensor storages de-duplicated; modules count parameters and buffers,
  optimizers their state) — what a cold worker must restore;
* ``defs_bytes``: bytes of the names the cell (re)binds.

A variant that runs past ``--timeout`` kills the worker; the parent
restarts it and continues with the remaining variants. Results are
appended to ``--out`` as they arrive, so an interrupted run resumes
where it stopped. Features (``looseleaf_sim.features``) are computed in
the parent from the code, the setup context and ``restore_bytes``.

    python -m gpu.measure --corpus data/corpus.jsonl --out data/cells.jsonl
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import platform
import statistics
import sys
import time

from looseleaf_sim.features import FEATURE_NAMES, classify, extract, vector


# ----------------------------------------------------------------------
# worker side (imports torch)
# ----------------------------------------------------------------------
def _obj_bytes(obj, seen: set, depth: int = 0) -> int:
    import torch
    if depth > 3:
        return 0
    if isinstance(obj, torch.Tensor):
        try:
            st = obj.untyped_storage()
            key = (st.data_ptr(), obj.device.type)
            if key in seen:
                return 0
            seen.add(key)
            return int(st.nbytes())
        except Exception:
            return int(obj.numel() * obj.element_size())
    if isinstance(obj, torch.nn.Module):
        return sum(_obj_bytes(t, seen, depth + 1) for t in list(obj.parameters()) + list(obj.buffers()))
    if isinstance(obj, torch.optim.Optimizer):
        n = 0
        for st in obj.state.values():
            for v in st.values():
                n += _obj_bytes(v, seen, depth + 1)
        return n
    if isinstance(obj, (list, tuple, set)):
        return sum(_obj_bytes(v, seen, depth + 1) for v in list(obj)[:10000])
    if isinstance(obj, dict):
        return sum(_obj_bytes(v, seen, depth + 1) for v in list(obj.values())[:10000])
    return 0


def _is_state(obj) -> bool:
    import types
    return not isinstance(obj, (types.ModuleType, types.FunctionType, types.BuiltinFunctionType, type))


def _loaded_names(code: str) -> set:
    import ast
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return set()
    return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}


def worker_main(conn) -> None:
    import contextlib
    import gc
    import io
    import warnings

    import torch
    warnings.filterwarnings("ignore")
    torch.backends.cudnn.benchmark = False
    torch.zeros(1, device="cuda")
    torch.cuda.synchronize()
    conn.send({"ready": True, "device": torch.cuda.get_device_name(0), "torch": torch.__version__})

    def run(code: str, ns: dict) -> float:
        buf = io.StringIO()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with contextlib.redirect_stdout(buf):
            exec(compile(code, "<cell>", "exec"), ns)
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    while True:
        msg = conn.recv()
        if msg is None:
            break
        tmpl, variants = msg["template"], msg["variants"]
        ns: dict = {"__name__": "__notebook__"}
        try:
            setup_s = run(tmpl["setup"], ns)
        except Exception as exc:                       # noqa: BLE001
            conn.send({"template_id": tmpl["template_id"], "setup_error": repr(exc)})
            del ns
            gc.collect()
            torch.cuda.empty_cache()
            continue
        state_names = {k for k, v in ns.items() if not k.startswith("__") and _is_state(v)}
        # warm up on the cheapest variant (allocator growth, cuBLAS/cuDNN handles);
        # long cells skip it, since one-time effects vanish next to their runtime
        if variants[0].get("est_s", 0.0) <= 10.0:
            try:
                run(variants[0]["code"], ns)
            except Exception:                          # noqa: BLE001
                pass
        for v in variants:
            rec = {"variant_id": v["variant_id"], "template_id": tmpl["template_id"], "setup_s": setup_s}
            try:
                refs = sorted(_loaded_names(v["code"]) & state_names)
                seen: set = set()
                rec["refs"] = refs
                rec["restore_bytes"] = sum(_obj_bytes(ns[r], seen) for r in refs if r in ns)
                before = {k: id(val) for k, val in ns.items()}
                torch.cuda.reset_peak_memory_stats()
                base_mem = torch.cuda.memory_allocated()
                t1 = run(v["code"], ns)
                rec["peak_mb"] = torch.cuda.max_memory_allocated() / 2**20
                rec["peak_delta_mb"] = (torch.cuda.max_memory_allocated() - base_mem) / 2**20
                defs = [k for k, val in ns.items()
                        if not k.startswith("__") and _is_state(val) and before.get(k) != id(val)]
                rec["defs"] = sorted(defs)
                rec["defs_bytes"] = sum(_obj_bytes(ns[k], set()) for k in defs)
                runs = [t1]
                extra = 2 if t1 < 1.0 else (1 if t1 < 8.0 else 0)
                for _ in range(extra):
                    runs.append(run(v["code"], ns))
                rec["exec_runs"] = runs
                rec["exec_s"] = statistics.median(runs)
            except Exception as exc:                   # noqa: BLE001
                rec["error"] = repr(exc)[:500]
                gc.collect()
                torch.cuda.empty_cache()
            conn.send(rec)
        conn.send({"template_done": tmpl["template_id"]})
        # drop the notebook's state before the next template
        ns.clear()
        del ns
        gc.collect()
        torch.cuda.empty_cache()


# ----------------------------------------------------------------------
# parent side
# ----------------------------------------------------------------------
class Worker:
    def __init__(self) -> None:
        ctx = mp.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=worker_main, args=(child,), daemon=True)
        self.proc.start()
        if not self.conn.poll(180):
            raise RuntimeError("GPU worker did not start")
        self.info = self.conn.recv()

    def kill(self) -> None:
        try:
            self.proc.kill()
            self.proc.join(10)
        except Exception:                              # noqa: BLE001
            pass

    def close(self) -> None:
        try:
            self.conn.send(None)
            self.proc.join(30)
        except Exception:                              # noqa: BLE001
            self.kill()


def _final_record(tmpl: dict, variant: dict, rec: dict, info: dict) -> dict:
    code = variant["code"]
    raw = extract(code, rec.get("restore_bytes", 0), context=tmpl["setup"])
    return {
        "cell_id": variant["variant_id"],
        "template_id": tmpl["template_id"],
        "family": tmpl["family"],
        "template_params": tmpl["params"],
        "params": variant["params"],
        "code": code,
        "cls": classify(code),
        "exec_s": rec.get("exec_s"),
        "exec_runs": rec.get("exec_runs"),
        "est_s": variant["est_s"],
        "setup_s": rec.get("setup_s"),
        "restore_bytes": rec.get("restore_bytes", 0),
        "defs_bytes": rec.get("defs_bytes", 0),
        "refs": rec.get("refs", []),
        "defs": rec.get("defs", []),
        "peak_mb": rec.get("peak_mb"),
        "peak_delta_mb": rec.get("peak_delta_mb"),
        "iter_total": raw["iter_total"],
        "features": list(vector(raw)),
        "error": rec.get("error"),
        "device": info.get("device"),
        "torch": info.get("torch"),
    }


def measure(corpus: str, out: str, timeout: float, families: set | None, limit: int | None) -> int:
    templates = [json.loads(ln) for ln in open(corpus) if ln.strip()]
    if families:
        templates = [t for t in templates if t["family"] in families]
    done = set()
    if os.path.exists(out):
        for ln in open(out):
            if ln.strip():
                done.add(json.loads(ln)["cell_id"])
    todo = []
    for t in templates:
        vs = sorted((v for v in t["variants"] if v["variant_id"] not in done), key=lambda v: v["est_s"])
        if vs:
            todo.append((t, vs))
    if limit:
        todo = todo[:limit]
    n_cells = sum(len(vs) for _, vs in todo)
    print(f"{len(done)} cells already measured; {n_cells} to go in {len(todo)} templates", flush=True)
    if not todo:
        return 0
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    w = Worker()
    print(f"worker up on {w.info['device']} (torch {w.info['torch']})", flush=True)
    meta_path = os.path.join(os.path.dirname(out) or ".", "measure_meta.json")
    with open(meta_path, "w") as fh:
        json.dump({"device": w.info["device"], "torch": w.info["torch"], "python": sys.version,
                   "platform": platform.platform(), "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
                   "feature_names": list(FEATURE_NAMES)}, fh, indent=2)
    t_start = time.time()
    n_done = 0
    with open(out, "a") as fh:
        for tmpl, variants in todo:
            pending = list(variants)
            while pending:
                w.conn.send({"template": tmpl, "variants": pending})
                by_id = {v["variant_id"]: v for v in pending}
                restart = False
                while True:
                    # setup + warm-up + one variant's runs must finish within the timeout
                    if not w.conn.poll(timeout + 60):
                        stuck = pending[0]
                        print(f"  TIMEOUT {stuck['variant_id']} — restarting worker", flush=True)
                        rec = {"variant_id": stuck["variant_id"], "error": f"timeout>{timeout}s"}
                        fh.write(json.dumps(_final_record(tmpl, stuck, rec, w.info)) + "\n")
                        fh.flush()
                        pending = pending[1:]
                        w.kill()
                        w = Worker()
                        restart = True
                        break
                    msg = w.conn.recv()
                    if "template_done" in msg:
                        pending = []
                        break
                    if "setup_error" in msg:
                        print(f"  setup failed for {tmpl['template_id']}: {msg['setup_error']}", flush=True)
                        for v in pending:
                            rec = {"variant_id": v["variant_id"], "error": "setup: " + msg["setup_error"][:400]}
                            fh.write(json.dumps(_final_record(tmpl, v, rec, w.info)) + "\n")
                        fh.flush()
                        pending = []
                        break
                    v = by_id[msg["variant_id"]]
                    fh.write(json.dumps(_final_record(tmpl, v, msg, w.info)) + "\n")
                    fh.flush()
                    pending = [p for p in pending if p["variant_id"] != msg["variant_id"]]
                    n_done += 1
                    el = time.time() - t_start
                    status = f"{msg['exec_s']:.3f}s" if "exec_s" in msg else f"ERROR {msg.get('error', '')[:80]}"
                    print(f"[{n_done}/{n_cells} {el / 60:.1f}m] {v['variant_id']:42s} est {v['est_s']:7.2f}s "
                          f"-> {status}  peak {msg.get('peak_mb', 0):.0f}MB", flush=True)
                if restart:
                    continue
    w.close()
    print(f"done in {(time.time() - t_start) / 60:.1f} min -> {out}", flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", default="data/corpus.jsonl")
    ap.add_argument("--out", default="data/cells.jsonl")
    ap.add_argument("--timeout", type=float, default=150.0, help="seconds allowed per variant")
    ap.add_argument("--families", default=None, help="comma list to restrict to")
    ap.add_argument("--limit", type=int, default=None, help="measure at most this many templates")
    args = ap.parse_args(argv)
    fams = set(args.families.split(",")) if args.families else None
    return measure(args.corpus, args.out, args.timeout, fams, args.limit)


if __name__ == "__main__":
    raise SystemExit(main())
