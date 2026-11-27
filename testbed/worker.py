"""Slot worker: one process = one GPU slot, holding a CUDA context for its
whole life (a context costs ~0.1 GB and 0.16 s to create on the GTX 1650).

The worker serves one session at a time. Session state lives in
per-template namespaces (``spaces[state_key]``): a user's notebook cells
come from different corpus templates whose setup cells reuse names such
as ``model`` and ``X``, so each template's state gets its own namespace.
Each template's state is checkpointed as one ``torch.save`` file, which
keeps shared references (an optimizer's parameters are the model's)
intact on restore.

Commands (tuples over a Pipe), each answered with a dict:

  ("prepare", key, setup_code, path)   run a setup cell, checkpoint its state
  ("assign", sid, extra_s)             reset for a new session (+ emulated
                                       fork / CUDA-init delay)
  ("restore", key, path, import_s)     load a template's state onto the GPU
                                       (+ emulated cold-import delay)
  ("exec", key, code)                  run a cell between cuda.synchronize()
  ("evict",)                           drop every namespace, free GPU memory
  ("quit",)
"""
from __future__ import annotations

import contextlib
import gc
import io
import time
import traceback

PRELUDE = "import math\nimport torch\nimport torch.nn as nn\nimport torch.nn.functional as F\n"


def _state_items(ns: dict) -> dict:
    import types
    return {k: v for k, v in ns.items()
            if not k.startswith("__") and not isinstance(v, (types.ModuleType, types.FunctionType, type))}


def worker_main(conn, slot: int) -> None:
    import warnings
    import torch
    warnings.filterwarnings("ignore")
    torch.zeros(1, device="cuda")
    torch.cuda.synchronize()
    spaces: dict = {}
    conn.send({"ready": True, "slot": slot})

    def fresh() -> dict:
        ns = {"__name__": "__notebook__"}
        exec(PRELUDE, ns)
        return ns

    def free_all() -> None:
        spaces.clear()
        gc.collect()
        torch.cuda.empty_cache()

    while True:
        cmd = conn.recv()
        op = cmd[0]
        t0 = time.perf_counter()
        try:
            if op == "quit":
                conn.send({"ok": True})
                break
            if op == "prepare":
                _, key, setup, path = cmd
                ns = fresh()
                with contextlib.redirect_stdout(io.StringIO()):
                    exec(compile(setup, "<setup>", "exec"), ns)
                torch.cuda.synchronize()
                state = _state_items(ns)
                torch.save(state, path)
                nbytes = 0
                seen = set()
                for v in state.values():
                    for t in (v.parameters() if isinstance(v, torch.nn.Module) else
                              [v] if isinstance(v, torch.Tensor) else []):
                        st = t.untyped_storage()
                        if st.data_ptr() not in seen:
                            seen.add(st.data_ptr())
                            nbytes += st.nbytes()
                del ns, state
                free_all()
                conn.send({"ok": True, "s": time.perf_counter() - t0, "bytes": nbytes})
            elif op == "assign":
                _, sid, extra_s = cmd
                free_all()
                if extra_s > 0:
                    time.sleep(extra_s)
                conn.send({"ok": True, "s": time.perf_counter() - t0})
            elif op == "restore":
                _, key, path, import_s = cmd
                if import_s > 0:
                    time.sleep(import_s)              # emulated import-cache miss
                ns = fresh()
                ns.update(torch.load(path, map_location="cuda", weights_only=False))
                torch.cuda.synchronize()
                spaces[key] = ns
                conn.send({"ok": True, "s": time.perf_counter() - t0})
            elif op == "exec":
                _, key, code = cmd
                extra = 0.0
                ns = spaces.get(key)
                if ns is None:                        # should not happen: the scheduler restores first
                    ns = spaces[key] = fresh()
                    extra = -1.0
                buf = io.StringIO()
                err = None
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                try:
                    with contextlib.redirect_stdout(buf):
                        exec(compile(code, "<cell>", "exec"), ns)
                    torch.cuda.synchronize()
                except torch.cuda.OutOfMemoryError:
                    err = "OOM"
                    gc.collect()
                    torch.cuda.empty_cache()
                except Exception as exc:                        # noqa: BLE001
                    err = repr(exc)[:300]
                exec_s = time.perf_counter() - t1
                conn.send({"ok": err is None, "s": exec_s, "error": err, "missing_state": extra < 0,
                           "mem_mb": torch.cuda.memory_allocated() / 2**20})
            elif op == "evict":
                free_all()
                conn.send({"ok": True, "s": time.perf_counter() - t0})
            else:
                conn.send({"ok": False, "error": f"unknown op {op}"})
        except Exception:                                       # noqa: BLE001
            conn.send({"ok": False, "error": traceback.format_exc()[-800:], "s": time.perf_counter() - t0})
