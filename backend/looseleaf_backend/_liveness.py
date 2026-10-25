# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""Worker liveness lease (Batch 2 Phase A — review 13·D1/15·D1, INV-F15).

Every Redis marker a worker writes ("I am ready", "I hold device 0",
"I am BUSY") is a *claim*, and a claim with no expiry outlives its
claimant: a SIGKILL'd / OOM-killed worker leaves the control plane
believing a dead process still owns its device, port and session —
forever. The lease answer: a claim must be continuously re-asserted;
silence for TTL seconds means presumed-dead, resources reclaimable.

``LivenessLease`` renews the worker's ``ready_flag`` (and, via
``renew_also``, any other lease-shaped keys — Phase C hooks BUSY /
reserved markers here) from a daemon thread:

- clean exit: the shutdown path deletes the flag as it always did; the
  renewal thread notices (``EXPIRE`` on a missing key returns 0) and
  stops itself.
- unclean exit (SIGKILL, OOM-kill, ``docker rm -f``): the thread dies
  with the process, renewal stops, the flag expires after TTL, and the
  server's ``recover_leaked_devices`` sweep — which already keys death
  on flag absence — reclaims the device/port within one recovery
  interval. This is the bottom net covering every death mode a signal
  handler cannot.

Note the death signal is *silence*, never *duration*: a two-hour
training cell renews its leases the whole time and is untouchable; only
a worker that stopped renewing is presumed dead.

Renewal uses ``EXPIRE`` (never ``SET``) so the thread can only extend a
claim that still exists — it can never resurrect a flag the clean
shutdown path (or an operator) deliberately removed.
"""
from __future__ import annotations

import logging
import os
import threading
from typing import Any

LOGGER = logging.getLogger("looseleaf.liveness")

# Lease length: how long the control plane keeps believing in a silent
# worker. Renewal runs every TTL/4, so a worker survives ~3 missed
# renewals (GIL stalls, Redis blips) before being presumed dead.
TTL_SECONDS = int(os.getenv("LOOSELEAF_WORKER_LIVENESS_TTL_SECONDS", "90"))
RENEW_SECONDS = max(TTL_SECONDS // 4, 5)


class LivenessLease:
    """Owns one worker's liveness renewal thread.

    ``start`` sets the flag with the lease TTL and spawns the renewal
    thread; ``renew_also(key, ttl)`` registers additional lease keys
    renewed on the same cadence (Phase C: BUSY/reserved markers);
    ``stop`` halts renewal without touching the keys (the shutdown path
    deletes them explicitly).
    """

    def __init__(self, client: Any, flag_key: str) -> None:
        self._client = client
        self._flag_key = flag_key
        self._extra: dict[str, int] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._client.set(self._flag_key, "1", ex=TTL_SECONDS)
        self._thread = threading.Thread(
            target=self._run,
            name="looseleaf-liveness",
            daemon=True,
        )
        self._thread.start()

    def renew_also(self, key: str, ttl: int) -> None:
        """Register an extra lease key (renewed until dropped/stopped)."""
        with self._lock:
            self._extra[key] = int(ttl)

    def drop(self, key: str) -> None:
        with self._lock:
            self._extra.pop(key, None)

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        while not self._stop.wait(RENEW_SECONDS):
            try:
                alive = self._client.expire(self._flag_key, TTL_SECONDS)
            except Exception as exc:
                # A Redis blip must not kill the lease — the TTL gives
                # ~3 retries of slack before presumed-dead.
                LOGGER.warning("liveness renewal failed: %s", exc)
                continue
            if not alive:
                # Flag gone: clean shutdown deleted it (or an operator
                # did). Never resurrect it — just stop.
                LOGGER.info(
                    "liveness flag %s gone; renewal thread exiting",
                    self._flag_key,
                )
                return
            with self._lock:
                extra = dict(self._extra)
            for key, ttl in extra.items():
                try:
                    if not self._client.expire(key, ttl):
                        # Marker released by its owner — stop renewing.
                        self.drop(key)
                except Exception:
                    pass


__all__ = ["LivenessLease", "TTL_SECONDS", "RENEW_SECONDS"]
