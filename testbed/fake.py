"""A worker pool that sleeps instead of using a GPU.

Stands in for ``testbed.realtime.WorkerPool`` in the tests and in
``python -m testbed.run --dry-run``: the real-time engine, the workload,
the policy and the output files are all the real ones, only the four
worker commands are replaced by sleeps of the modelled durations. Use it
to check a run configuration end to end before paying for a GPU.
"""
from __future__ import annotations

import queue
import threading
import time
from typing import Callable, Optional


class FakePool:
    """Replies after a sleep: assign ``assign_s`` (plus the emulated fork /
    CUDA-init delay the command carries), restore ``restore_s(key)`` (plus
    the emulated import miss), exec ``exec_s[code]``, evict ``evict_s``.
    One command at a time per worker, like a real slot process.
    ``speed`` > 1 shrinks every sleep (exec included) by that factor."""

    def __init__(self, k: int, done_q: "queue.Queue", exec_s: dict, *, assign_s: float = 0.01,
                 restore_s: Optional[Callable[[str], float]] = None, evict_s: float = 0.01,
                 speed: float = 1.0) -> None:
        self.qs = [queue.Queue() for _ in range(k)]
        self.done_q = done_q
        self.exec_s = exec_s
        self.assign_s, self.evict_s, self.speed = assign_s, evict_s, speed
        self.restore_s = restore_s or (lambda key: 0.02)
        self.log: list = []
        self.busy = [0] * k
        for w in range(k):
            threading.Thread(target=self._pump, args=(w,), daemon=True).start()

    def _duration(self, cmd: tuple) -> float:
        op = cmd[0]
        if op == "assign":
            return self.assign_s + (cmd[2] if len(cmd) > 2 else 0.0)
        if op == "restore":
            return self.restore_s(cmd[1]) + (cmd[3] if len(cmd) > 3 else 0.0)
        if op == "exec":
            return self.exec_s[cmd[2]]
        if op == "evict":
            return self.evict_s
        return 0.0

    def _pump(self, w: int) -> None:
        while True:
            item = self.qs[w].get()
            if item is None:
                return
            cmd, cb, args, reply_q = item
            self.busy[w] += 1
            assert self.busy[w] == 1, "two commands at once on one worker"
            dt = self._duration(cmd) / self.speed
            time.sleep(dt)
            self.log.append((w, cmd[0]))
            self.busy[w] -= 1
            reply = {"ok": True, "s": dt}
            if reply_q is not None:
                reply_q.put(reply)
            else:
                self.done_q.put((cb, (reply,) + args))

    def submit(self, w: int, cmd: tuple, cb: Callable, *args) -> None:
        self.qs[w].put((cmd, cb, args, None))

    def call(self, w: int, cmd: tuple) -> "queue.Queue":
        rq: queue.Queue = queue.Queue()
        self.qs[w].put((cmd, None, (), rq))
        return rq

    def close(self) -> None:
        for q in self.qs:
            q.put(None)
