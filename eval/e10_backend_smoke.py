"""E10: the backend admission queue end to end (correctness, not performance).

Drives the real ``looseleaf_backend.admission.AdmissionQueue`` and the real
policies in asyncio against an in-memory GPU pool with 2 devices that
enforces capacity (``acquire_fn`` raises the dispatcher's exhaustion
``DispatchError`` when both are held). A scripted burst of runs from 6
users — short inference cells and long training cells, durations scaled
down 1:20 — arrives over 3 s. For each policy we record what users see:

  default   today's path: no queue; exhaustion is a DispatchError, the
            user re-runs after 0.25 s (scaled 5 s), up to 20 times
  fifo      queued in arrival order
  sjf       queued, shortest predicted first (predictor warmed with one
            observation per cell, as after one run of each)

and check the invariant that at most 2 runs ever hold a device.

    python eval/e10_backend_smoke.py   -> results/e10_backend.csv
"""
from __future__ import annotations

import asyncio
import csv
import os
import random
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "sim", "src"))
sys.path.insert(0, os.path.join(ROOT, "backend"))
os.environ.setdefault("LOOSELEAF_HOST_ID", "local")

from looseleaf_backend.admission import AdmissionQueue, cell_from_run   # noqa: E402
from looseleaf_backend.dispatcher import DispatchError, RunRequest      # noqa: E402
from looseleaf_sim.model import BUSY                                    # noqa: E402
from looseleaf_sim.policies import make_policy                          # noqa: E402
from looseleaf_sim.predictor import EwmaCellPredictor                   # noqa: E402

SCALE = 1 / 20.0
RETRY_S = 5.0 * SCALE
SLOTS = 2


class Pool:
    def __init__(self) -> None:
        self.held: dict = {}
        self.max_held = 0

    def hosts(self):
        return ["h0"]

    def free(self, h):
        return SLOTS - len(self.held)

    def sessions(self, h):
        return list(self.held)

    def status(self, h, sid):
        return self.held.get(sid, "none")

    def L(self, h, sid):
        return 0.0

    def last_access(self, h, sid):
        return 0.0

    def has_warm_worker(self, sid):
        return False

    def acquirer(self, sid):
        async def go():
            if len(self.held) >= SLOTS:
                raise DispatchError("No GPU containers available")
            self.held[sid] = BUSY
            self.max_held = max(self.max_held, len(self.held))
            return sid
        return go


def script(seed: int = 0) -> list:
    rng = random.Random(seed)
    items = []
    for i in range(24):
        user = f"u{i % 6}"
        long_ = rng.random() < 0.3
        exec_s = rng.uniform(20, 60) if long_ else rng.uniform(0.5, 3.0)
        code = (f"for step in range({int(exec_s * 100)}):\n    train_step()\n" if long_
                else f"y = model(x[:{int(exec_s * 64)}])\n")
        items.append((rng.uniform(0, 60) * SCALE, user, f"{user}-c{i}", code, exec_s))
    return sorted(items)


async def run_policy(name: str, seed: int) -> dict:
    pool = Pool()
    policy = make_policy("fifo" if name == "default" else name)
    pred = EwmaCellPredictor()
    q = AdmissionQueue(policy, pred, pool, poll_s=0.005, timeout_s=600)
    items = script(seed)
    for _, user, cid, code, exec_s in items:                       # one prior observation per cell
        r = RunRequest(session_id=f"s-{cid}", code=code, cell_id=cid, target="gpu", user=user)
        pred.observe(cell_from_run(r), user, r.session_id, exec_s)
    loop = asyncio.get_running_loop()
    t0 = loop.time()
    out = []

    async def one(at, user, cid, code, exec_s):
        await asyncio.sleep(max(0.0, at - (loop.time() - t0)))
        r = RunRequest(session_id=f"s-{cid}", code=code, cell_id=cid, target="gpu", user=user)
        arrived = loop.time() - t0
        errors = 0
        while True:
            try:
                if name == "default":
                    await pool.acquirer(r.session_id)()
                else:
                    await q.acquire(r, pool.acquirer(r.session_id))
                break
            except DispatchError:
                errors += 1                                       # the user sees an error and re-runs
                if errors > 20:
                    out.append({"user": user, "wait": None, "errors": errors, "long": exec_s > 10})
                    return
                await asyncio.sleep(RETRY_S)
        started = loop.time() - t0
        await asyncio.sleep(exec_s * SCALE)
        pool.held.pop(r.session_id, None)
        q.notify()
        out.append({"user": user, "wait": (started - arrived) / SCALE, "errors": errors, "long": exec_s > 10})

    await asyncio.gather(*(one(*it) for it in items))
    waits = [o["wait"] for o in out if o["wait"] is not None]
    short = [o["wait"] for o in out if o["wait"] is not None and not o["long"]]
    return {"policy": name, "seed": seed, "runs": len(out), "dispatch_errors_seen": sum(o["errors"] for o in out),
            "runs_with_error": sum(1 for o in out if o["errors"]), "gave_up": sum(1 for o in out if o["wait"] is None),
            "wait_mean_s": statistics.mean(waits), "wait_p95_s": sorted(waits)[int(0.95 * (len(waits) - 1))],
            "short_wait_mean_s": statistics.mean(short) if short else None,
            "max_devices_held": pool.max_held, "granted": q.granted, "requeued": q.requeued}


def main() -> int:
    rows = []
    for seed in range(3):
        for name in ("default", "fifo", "sjf"):
            rows.append(asyncio.run(run_policy(name, seed)))
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    path = os.path.join(ROOT, "results", "e10_backend.csv")
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})
    assert all(r["max_devices_held"] <= SLOTS for r in rows), "capacity exceeded"
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
