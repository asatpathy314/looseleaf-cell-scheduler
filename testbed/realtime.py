"""The simulator's engine, run in real time against real slot workers.

``RealTimeSimulator`` subclasses ``looseleaf_sim.engine.Simulator`` and
keeps its whole state machine: queueing, the policy calls, GreedyDual
eviction and clock, the prefetch mailbox, runs attaching to in-flight
transitions, reserved TTLs, retries. Only the four cost-bearing
transitions change: instead of scheduling a completion ``cost`` seconds
ahead, they send a command to a slot worker and the worker's reply drives
the completion callback.

  _spawn  -> ("assign", ...)   reset a free slot worker for the session
  _warm   -> ("restore", ...)  load the cell's template state on the GPU
  _exec   -> ("exec", ...)     run the cell's real code
  _evict  -> ("evict",)        free the victim's GPU state

Time is wall-clock seconds since the run started. Timed events (arrivals,
retries, TTLs, monitor samples) sit on the engine's heap; worker replies
arrive on a queue filled by one thread per worker. All engine state is
touched only by the main thread.
"""
from __future__ import annotations

import heapq
import multiprocessing as mp
import queue
import threading
import time
from dataclasses import replace
from typing import Any, Callable, Optional

from looseleaf_sim.engine import SimConfig, SimResult, Simulator
from looseleaf_sim.model import BUSY, EVICTING, STARTING, WARMING, HostState, Request, SessionState

from testbed.worker import worker_main


class WorkerPool:
    """K slot-worker processes, each fed by its own command thread."""

    def __init__(self, k: int, done_q: "queue.Queue") -> None:
        ctx = mp.get_context("spawn")
        self.done_q = done_q
        self.conns, self.procs, self.qs, self.threads = [], [], [], []
        for i in range(k):
            conn, child = ctx.Pipe()
            p = ctx.Process(target=worker_main, args=(child, i), daemon=True)
            p.start()
            self.conns.append(conn)
            self.procs.append(p)
        for i, conn in enumerate(self.conns):
            if not conn.poll(240):
                raise RuntimeError(f"slot worker {i} did not start")
            conn.recv()
            q: queue.Queue = queue.Queue()
            t = threading.Thread(target=self._pump, args=(conn, q), daemon=True)
            t.start()
            self.qs.append(q)
            self.threads.append(t)

    def _pump(self, conn, q) -> None:
        while True:
            item = q.get()
            if item is None:
                return
            cmd, cb, args, reply_q = item
            conn.send(cmd)
            reply = conn.recv()
            if reply_q is not None:
                reply_q.put(reply)
            else:
                self.done_q.put((cb, (reply,) + args))

    def submit(self, w: int, cmd: tuple, cb: Callable, *args: Any) -> None:
        self.qs[w].put((cmd, cb, args, None))

    def call(self, w: int, cmd: tuple) -> "queue.Queue":
        """Asynchronous call outside the event loop; returns a queue that
        receives the reply (used by the prepare phase)."""
        rq: queue.Queue = queue.Queue()
        self.qs[w].put((cmd, None, (), rq))
        return rq

    def close(self) -> None:
        for w in range(len(self.qs)):
            rq = self.call(w, ("quit",))
            try:
                rq.get(timeout=30)
            except queue.Empty:
                pass
            self.qs[w].put(None)
        for p in self.procs:
            p.join(10)
            if p.is_alive():
                p.kill()


class NvmlSampler(threading.Thread):
    def __init__(self, t0: float, period: float = 0.25) -> None:
        super().__init__(daemon=True)
        self.t0, self.period, self.rows, self._stop = t0, period, [], threading.Event()

    def run(self) -> None:
        try:
            import pynvml
            pynvml.nvmlInit()
            h = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:                                   # noqa: BLE001
            return
        while not self._stop.is_set():
            try:
                u = pynvml.nvmlDeviceGetUtilizationRates(h)
                m = pynvml.nvmlDeviceGetMemoryInfo(h)
                self.rows.append({"t": time.perf_counter() - self.t0, "gpu_util": u.gpu,
                                  "mem_util": u.memory, "mem_used_mb": m.used / 2**20})
            except Exception:                               # noqa: BLE001
                pass
            self._stop.wait(self.period)

    def stop(self) -> None:
        self._stop.set()


class RealTimeSimulator(Simulator):
    def __init__(self, cfg: SimConfig, policy, workload, predictor, *, pool: WorkerPool,
                 done_q: "queue.Queue", store_path: Callable[[str], str], code_of: Callable[[str], str],
                 spawn_extra_s: float = 0.0) -> None:
        assert cfg.slots_per_gpu == 1, "the real GPU shares itself; keep slots_per_gpu=1 here"
        super().__init__(cfg, policy, workload, predictor)
        self.pool = pool
        self.done_q = done_q
        self.store_path = store_path
        self.code_of = code_of
        self.spawn_extra_s = spawn_extra_s
        k = sum(n for _, n in cfg.hosts)
        assert k == len(pool.qs), "one worker per slot"
        self.free_workers = list(range(k - 1, -1, -1))
        self.worker_of: dict = {}            # sid -> worker index
        self.worker_keys: dict = {w: set() for w in range(k)}
        self._cold: set = set()              # sessions whose next restore follows a fresh assign
        self.t0: Optional[float] = None
        self.errors: list = []
        self.nvml: Optional[NvmlSampler] = None

    def wall(self) -> float:
        return time.perf_counter() - self.t0

    # -- real transitions -------------------------------------------------
    def _spawn(self, s: SessionState, req: Request, host: HostState) -> None:
        self._slot_take(host, s.sid)
        s.status = STARTING
        s.worker_host = host.host_id
        self._inflight[s.sid] = req
        w = self.free_workers.pop()
        self.worker_of[s.sid] = w
        self.worker_keys[w].clear()
        self.pool.submit(w, ("assign", s.sid, self.spawn_extra_s), self._spawn_reply, s, req)

    def _spawn_reply(self, reply: dict, s: SessionState, req: Request) -> None:
        req.spawn_measured_s = reply.get("s")
        self._cold.add(s.sid)
        self._spawn_done(s, req)              # engine picks the target (mailbox / attached run), calls _warm

    def _warm(self, s: SessionState, req: Request, cost_s: float, nbytes: int) -> None:
        s.status = WARMING
        req.restore_bytes += nbytes
        self._inflight[s.sid] = req
        w = self.worker_of[s.sid]
        key = req.cell.state_key
        imp = req.cell.import_s if s.sid in self._cold else 0.0
        self._cold.discard(s.sid)
        if key not in self.worker_keys[w] or imp > 0:
            self.pool.submit(w, ("restore", key, self.store_path(key), imp), self._warm_reply, s, req, nbytes, w, key)
        else:
            self.done_q.put((self._warm_reply, ({"ok": True, "s": 0.0}, s, req, nbytes, w, key)))

    def _warm_reply(self, reply: dict, s: SessionState, req: Request, nbytes: int, w: int, key: str) -> None:
        if not reply.get("ok"):
            self.errors.append(("restore", req.rid, reply.get("error")))
        req.restore_s += float(reply.get("s") or 0.0)
        if self.worker_of.get(s.sid) == w:
            self.worker_keys[w].add(key)
        self._warm_done(s, req, nbytes)

    def _exec(self, s: SessionState, req: Request) -> None:
        assert req.started is None, f"request {req.rid} executed twice"
        s.status = BUSY
        s.prefetched_cell = None
        s.reserved_at = None
        s.last_access = self.now
        req.started = self.now
        w = self.worker_of[s.sid]
        self.pool.submit(w, ("exec", req.cell.state_key, self.code_of(req.cell.code_hash)), self._exec_reply, s, req)

    def _exec_reply(self, reply: dict, s: SessionState, req: Request) -> None:
        measured = float(reply.get("s") or 0.0)
        req.exec_isolated_s = req.cell.exec_s
        req.exec_measured_s = measured
        if not reply.get("ok"):
            req.exec_error = reply.get("error")
            self.errors.append(("exec", req.rid, reply.get("error")))
        req.cell = replace(req.cell, exec_s=max(measured, 1e-6))   # usage + predictor see what ran
        self._exec_done(s, req)

    def _evict(self, v: SessionState, host: HostState, then=None) -> None:
        self.evictions += 1
        v.status = EVICTING
        host.clock = v.L
        self._slot_give(host, v.sid)
        host.claimed += 1
        w = self.worker_of.pop(v.sid)
        self.pool.submit(w, ("evict",), self._evict_reply, v, host, then, w)

    def _evict_reply(self, reply: dict, v: SessionState, host: HostState, then, w: int) -> None:
        self.worker_keys[w].clear()
        self.free_workers.append(w)
        self._evict_done(v, host, then)

    # -- real-time loop ---------------------------------------------------
    def run(self) -> SimResult:
        self.t0 = time.perf_counter()
        self.nvml = NvmlSampler(self.t0)
        self.nvml.start()
        self.workload.start(self)
        if self.cfg.monitor_interval_s:
            self.schedule_at(0.0, self._sample)
        while True:
            now = self.wall()
            if now >= self.cfg.duration_s:
                break
            nxt = self._heap[0][0] if self._heap else now + 0.2
            try:
                fn, args = self.done_q.get(timeout=max(0.0, min(nxt - now, 0.2)))
                self.now = self.wall()
                fn(*args)
                self.events += 1
            except queue.Empty:
                pass
            self.now = self.wall()
            while self._heap and self._heap[0][0] <= self.now:
                _, _, fn, args = heapq.heappop(self._heap)
                fn(*args)
                self.events += 1
            if self.cfg.check_invariants:
                self._check()
        self.nvml.stop()
        self.now = self.cfg.duration_s
        self._occ_update()
        users = sorted({r.user for r in self.requests})
        return SimResult(config=self.cfg, policy=self.policy.name,
                         predictor=getattr(self.predictor, "name", "?"), requests=self.requests,
                         sessions=self.sessions, hosts=self.hosts, occupancy_slot_s=self._occ,
                         evictions=self.evictions, prefetch_skipped=self.prefetch_skipped,
                         end_time=self.now, events=self.events, users=users, timeseries=self.timeseries,
                         holds=self.holds, hold_hits=self.hold_hits, hold_slot_s=self.hold_slot_s,
                         runahead_warms=self.runahead_warms)
