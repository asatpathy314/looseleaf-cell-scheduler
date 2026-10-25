# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""Idle-session reaper (Batch 2 Phase F — simple disconnect semantics).

The research-prototype contract the frontend implements: closing the
page IS closing the session. Detection is layered:

1. ``pagehide`` beacon → ``POST /sessions/{sid}/close`` — the fast
   path, fires on close / navigate / refresh.
2. While the page is open, the kernel pings ``POST /sessions/{sid}/
   ping`` every 60s, refreshing ``looseleaf:session:{sid}:last_seen``
   (any /run, /prefetch, or connect also refreshes it). So "idle"
   here means *the page is gone*, not *the user is thinking* — an open
   tab never goes idle.
3. This reaper is the bottom net for the beacon's failure modes
   (browser crash, network loss, laptop lid): any session whose
   last_seen is older than ``LOOSELEAF_SESSION_IDLE_CLOSE_SECONDS``
   (default 300; 0 disables) and whose worker is not BUSY is closed
   via the same ``close_session`` fan-out the beacon takes.

BUSY exemption: a long training cell keeps its GPU worker's
transitioning marker renewed (Phase C), and the reaper skips BUSY
sessions — the cell finishes and durably saves first; the *next* sweep
closes the session. On any uncertainty (Redis error) the session is
treated as BUSY and skipped.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any, Optional

LOGGER = logging.getLogger(__name__)

LAST_SEEN_KEY = "looseleaf:session:{sid}:last_seen"
# Dust guard only: with any sane DDL the reaper (or close_session)
# deletes the key long before this. Never shorter than the DDL, or the
# evidence would expire before the reaper can act on it.
LAST_SEEN_TTL_SECONDS = 7 * 24 * 3600


def touch_session(client: Any, sid: str) -> None:
    """Refresh the session's liveness timestamp. Best-effort."""
    try:
        client.set(
            LAST_SEEN_KEY.format(sid=sid),
            str(time.time()),
            ex=LAST_SEEN_TTL_SECONDS,
        )
    except Exception:
        LOGGER.debug("touch_session failed sid=%s", sid, exc_info=True)


def delete_last_seen(client: Any, sid: str) -> None:
    try:
        client.delete(LAST_SEEN_KEY.format(sid=sid))
    except Exception:
        pass


def _session_busy(sid: str) -> bool:
    """True iff any host's GPU worker for this session is BUSY.

    Conservative: any error means "can't tell", and a session we can't
    read must not be closed under a possibly-running cell.
    """
    try:
        from looseleaf_backend import host_registry

        registry = host_registry.get_gpu_registry()
        for host_id in registry.all_hosts():
            pool = registry.for_host(host_id)
            container_id = pool.get_session_container(sid)
            if container_id is None:
                continue
            name = pool.get_container_name(container_id)
            if name and pool.is_busy(name):
                return True
        return False
    except Exception:
        LOGGER.warning(
            "reaper: busy check failed sid=%s — skipping this sweep",
            sid, exc_info=True,
        )
        return True


def reap_idle_sessions(client: Any, *, ddl_seconds: int) -> int:
    """One sweep: close every non-BUSY session idle past the DDL.

    Returns the number of sessions closed.
    """
    now = time.time()
    closed = 0
    for raw_key in client.scan_iter("looseleaf:session:*:last_seen"):
        key = raw_key.decode() if isinstance(raw_key, bytes) else raw_key
        sid = key.split(":")[2]
        try:
            raw = client.get(key)
            last_seen = float(raw) if raw else 0.0
        except Exception:
            continue
        age = now - last_seen
        if age < ddl_seconds:
            continue
        if _session_busy(sid):
            LOGGER.info(
                "reaper: sid=%s idle %.0fs but BUSY — deferred", sid, age,
            )
            continue
        LOGGER.info(
            "reaper: closing idle session sid=%s (last seen %.0fs ago)",
            sid, age,
        )
        try:
            # Import here: server imports this module at startup.
            from looseleaf_backend.server import close_session

            close_session(sid)
            closed += 1
        except Exception:
            LOGGER.exception("reaper: close_session failed sid=%s", sid)
            continue
        delete_last_seen(client, sid)
    return closed


_reaper_thread: Optional[threading.Thread] = None
_reaper_lock = threading.Lock()


def start_session_reaper_thread() -> bool:
    """Start the cluster-wide idle-session reaper (idempotent).

    Runs on the placement server only. Returns True when the thread is
    running (started now or earlier), False when disabled by env.
    """
    global _reaper_thread
    ddl = int(os.getenv("LOOSELEAF_SESSION_IDLE_CLOSE_SECONDS", "300"))
    if ddl <= 0:
        LOGGER.info("session reaper disabled (DDL <= 0)")
        return False
    with _reaper_lock:
        if _reaper_thread is not None and _reaper_thread.is_alive():
            return True

        def _loop() -> None:
            from looseleaf_backend import host_registry

            interval = max(min(ddl // 2, 60), 5)
            while True:
                time.sleep(interval)
                try:
                    client = host_registry._shared_redis_client()
                    if client is None:
                        continue
                    reap_idle_sessions(client, ddl_seconds=ddl)
                except Exception:
                    LOGGER.exception("session reaper sweep failed")

        _reaper_thread = threading.Thread(
            target=_loop, name="looseleaf-session-reaper", daemon=True,
        )
        _reaper_thread.start()
        LOGGER.info("session reaper started (DDL=%ds)", ddl)
        return True
