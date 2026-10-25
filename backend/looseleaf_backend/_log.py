# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""Structured tree-form logging for serverless data + control planes.

Companion to ``logging.getLogger(__name__)`` (stdlib logging) — that one is
used for warnings / errors / control-flow info that goes through the
standard logging pipeline. THIS module is for the high-frequency
performance-tagged events (cell exec breakdown, restore / save
per-unit timing, arena DMA, fork timing) that the serverless code
historically emitted via ``print(...)`` straight to stdout.

Five things it adds over plain ``print``:

1. **Verbosity gating** — ``LOOSELEAF_LOG_DEBUG=0/1/2`` controls whether
   each line is emitted. L0 = phase summaries only, L1 = + per-unit
   detail, L2 = + sub-step internals (find_class_slow, gc counters,
   per-device DMA breakdown). Default 0.

2. **Tree-form indentation** — every line carries a ``depth`` (0..3,
   2 spaces / depth) so a reader can see the parent / child hierarchy
   at a glance. Convention: depth 0 = phase boundary
   (``[CELL] start``, ``[RESTORE] start``); depth 1 = child phase
   (``[UNIT]``, ``[ARENA-LOAD]``); depth 2 = sub-step
   (``[UNPICKLE-DETAIL]``, ``[FIND-CLASS-SLOW]``, ``[ARENA-DMA-DEV]``).

3. **Relative timestamp** — ``cell_start()`` resets the per-thread
   ``t+0ms`` reference so each line shows ``[t+Xms]`` since the most
   recent cell boundary. Lets you eyeball "what happened in the first
   2 seconds of cell 6b" without subtracting absolute timestamps.

4. **PID prefix** — every line is prefixed with ``pid=N`` so the
   reader can tell which process emitted it when zygote root, base
   node, tree-grow children, and gpu workers all share the same sink.
   Without it, ``[t+0ms] [CELL]`` from PID 29 immediately followed by
   ``[t+103.9s] [TREE]`` from PID 1 looks chaotic; with it, the
   process boundaries are obvious.

5. **Tag-based plane routing** — each line's ``tag`` (``CELL``,
   ``UNIT``, ``NODE``, ``FORK``, ...) maps to one of two physical
   sinks: a data-plane file (cell exec, save/restore, arena, pickle)
   or a control-plane file (zygote tree, fork, worker pool). When
   ``LOOSELEAF_LOG_DIR`` is set the routing produces ``data.log`` /
   ``control.log`` side by side; when unset both fall back to
   ``sys.__stdout__`` to preserve the legacy single-sink behavior in
   dev. ``ContextRoutingHandler`` (in ``_log_handler.py``) reuses the
   same fds for stdlib-logging records that don't carry a tag.

Output goes to ``sys.__stdout__`` (the *original* stdout fd) rather
than ``sys.stdout`` so the gpu_worker per-cell sink stream
override (for user code) does not steal these lines — system logs
stay separated from the user's cell console at the file-descriptor
level.
"""
from __future__ import annotations

import os
import sys
import threading
import time
from typing import Optional, TextIO

# Read once at import — process-lifetime constant. Setting via
# subsequent ``os.environ[...]`` writes does NOT change LEVEL: callers
# wanting dynamic control should call ``set_level()``.
LEVEL: int = int(os.environ.get("LOOSELEAF_LOG_DEBUG", "0") or "0")

# Width to which the bracketed tag is padded so the message column
# lines up across lines at the same depth. Increase if a longer tag
# (e.g. ``[UNPICKLE-DETAIL]``) appears at depth 0 — at depth >=1 the
# extra leading indent makes the tag column shift anyway and that's
# fine.
_TAG_COL_WIDTH = 18

# Width of the ``[pid=N t+Xms]`` prefix column. PIDs in containerized
# zygotes start small (1, 29, 98) but in non-container dev can be 7
# digits; pad enough that 6-digit PIDs + ``t+1234.5s`` still fit
# without pushing the tag column right.
_PREFIX_COL_WIDTH = 22

# Per-cell start time. Process-global (NOT thread-local) because
# each worker process serves one session and runs one cell at a
# time — the architecture guarantees there is at most one active
# cell whose t+0 is "current". A process-global is the simplest
# representation of that constraint.
#
# Why not threading.local: the cell triggers work across many
# threads (asyncio worker pool, background arena pin thread,
# deferred save thread), and a thread-local set in the /drain
# handler thread would not be visible to any of them, leaving
# every cross-thread dlog showing ``[t+?]`` instead of the actual
# elapsed time. Module-global sidesteps the propagation problem.
#
# Why not contextvars: would still require ``copy_context()``
# plumbing in every spot that crosses to a thread or fork. The
# global is correct because the constraint (one cell per process
# at a time) is enforced upstream — there is nothing to isolate.
#
# Initialize at module import time so events that fire BEFORE the
# first ``cell_start()`` (zygote container startup: BASE-CUDA-DEBUG,
# SPAWN, FORK, WORKER lifecycle) show time-since-process-start
# instead of ``[t+?]``. After fork, ``os.register_at_fork`` resets
# the child's reference so its post-fork events anchor to fork time
# (not the parent zygote's startup time).
_t0: Optional[float] = time.perf_counter()

_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Plane routing — every dlog line goes to one of two file descriptors
# selected by tag. The same fds are used by ``ContextRoutingHandler`` in
# ``_log_handler.py`` for stdlib logging records.
# ---------------------------------------------------------------------------

# Resolved at import time + on each fork. ``None`` means "use the
# fallback (sys.__stdout__)" which preserves legacy behavior when
# ``LOOSELEAF_LOG_DIR`` is unset.
_DATA_FD: Optional[TextIO] = None
_CTRL_FD: Optional[TextIO] = None

# Tags that describe the data plane: cell exec breakdown,
# save / restore, arena DMA, pickle internals, manifest, fetch,
# imports binding. Sourced from an exhaustive grep of dlog call sites
# in ``looseleaf_backend/``. New tags default to control plane;
# add them here when they describe per-cell data-path work.
_DATA_PLANE_TAGS = frozenset({
    # Cell exec lifecycle
    "CELL", "EXEC", "EXEC-WARMUP", "DRAIN", "CLEANUP",
    # Warmup
    "WARMUP", "WARMUP-FETCH", "WARMUP-WAIT", "WARMUP-DEBUG",
    # Restore / save
    "RESTORE", "RESTORE-SU", "SAVE", "SAVE-PIPELINE",
    # Manifest / imports
    "MANIFEST", "MANIFEST-WIRING", "IMPORT", "IMPORTS",
    # Serialization internals
    "UNIT", "UNIT-BLOB-ARRIVED",
    "PICKLE-DETAIL", "PICKLE-PREP", "REPICKLE-DETAIL",
    "UNPICKLE-DETAIL", "PREIMPORT-DETAIL", "FIND-CLASS-SLOW",
    "CI-BUILD",
    # Arena / DMA — ARENA-INCR remains (test-only path:
    # _checkpoint_arena_incremental). ARENA-WARMUP / ARENA-WARMUP-JOIN
    # / ARENA-PULL were removed with warmup_arena (Phase 5: pool path
    # replaces per-session arena warmup).
    "ARENA-LOAD", "ARENA-DMA-DEV", "ARENA-INCR",
    # ARENA_POOL_DESIGN Phase 3 — host-pool orchestrator + write/load
    "POOL-SAVE", "POOL-WRITE", "POOL-OOB", "POOL-LOAD",
    # ARENA_POOL_DESIGN Phase 4 — cross-host pool region transport
    "POOL-PULL", "POOL-PREFETCH", "POOL-RELEASE-SRC", "POOL-BLOB-PULL",
    # Fetch / OOB. OOB-GATE was removed with the legacy session-wide
    # oob_arena_layout load (Phase 5: per-unit pool slices via
    # entry.oob_layout). OOB-UNIT-GATE remains as the per-unit gate.
    "FETCH", "FETCH-VERSIONS",
    "OOB-UNIT-GATE",
    # Misc data-path
    "FEEDBACK", "BASELINE",
    # Post-exec gpu_used + gpu_mem_bytes per cell. L2 only.
    "GPU-USED",
})

# Tags that describe the control plane: zygote tree decisions, fork
# lifecycle, worker pool, mount setup. Reasonably stable — process
# lifecycle events are a small set.
_CTRL_PLANE_TAGS = frozenset({
    "WORKER", "SPAWN", "FORK", "FORK-CUDA-DEBUG",
    "BASE-CUDA-DEBUG", "FORK-STATS",
    "TREE", "NODE", "MOUNT",
})


def _open_plane_fds() -> None:
    """Open (or reopen) the data / control plane log files based on
    the ``LOOSELEAF_LOG_DIR`` env var. Idempotent and safe to call again
    from a forked child (the previous fds, if any, were inherited
    from the parent and should be replaced — both because line-buffer
    state is parent-shared and because we want the child to flush
    independently).

    Files are opened with ``buffering=1`` (line buffered) so a
    ``tail -f data.log`` shows lines without an explicit ``flush()``
    on every dlog call.
    """
    global _DATA_FD, _CTRL_FD
    log_dir = os.environ.get("LOOSELEAF_LOG_DIR")
    # Close stale fds left over from before a fork. We do this
    # unconditionally because even when the env var is unset the
    # previously-set values may have been real files in the parent.
    for prev in (_DATA_FD, _CTRL_FD):
        if prev is not None and prev is not sys.__stdout__:
            try:
                prev.close()
            except Exception:
                pass
    if not log_dir:
        # Legacy fallback: both planes share the original stdout fd.
        _DATA_FD = None
        _CTRL_FD = None
        return
    try:
        os.makedirs(log_dir, exist_ok=True)
        _DATA_FD = open(  # noqa: SIM115 — long-lived process fd
            os.path.join(log_dir, "data.log"),
            mode="a",
            buffering=1,
            encoding="utf-8",
        )
        _CTRL_FD = open(  # noqa: SIM115
            os.path.join(log_dir, "control.log"),
            mode="a",
            buffering=1,
            encoding="utf-8",
        )
    except Exception:
        # If we can't open the files (read-only fs, full disk, ...)
        # fall back to legacy single-sink behavior so the worker
        # doesn't crash just because logging setup failed.
        _DATA_FD = None
        _CTRL_FD = None


def _route_for_tag(tag: str) -> TextIO:
    """Return the file descriptor a given dlog tag should write to.

    Unknown tags go to control plane: tag inventory is curated, and
    a missed tag should be visible (in control.log) rather than
    silently buried in a more interesting data.log."""
    if tag in _DATA_PLANE_TAGS:
        return _DATA_FD if _DATA_FD is not None else (sys.__stdout__ or sys.stdout)
    return _CTRL_FD if _CTRL_FD is not None else (sys.__stdout__ or sys.stdout)


def _route_for_context(ctx: str) -> TextIO:
    """Used by ``ContextRoutingHandler`` for stdlib logging records.
    ``user_cell`` is handled separately by the handler (queue.put);
    this only resolves the file-backed planes."""
    if ctx == "data_plane":
        return _DATA_FD if _DATA_FD is not None else (sys.__stdout__ or sys.stdout)
    return _CTRL_FD if _CTRL_FD is not None else (sys.__stdout__ or sys.stdout)


def _reset_after_fork() -> None:
    """Called automatically in the child process right after fork.

    Without this, the GPU worker (forked from zygote) would keep its
    parent's ``_t0`` and emit nonsensical ``[t+45.3s]`` for events
    that happened a few ms after fork. With this, post-fork events
    show ``[t+Xms]`` since fork (until ``cell_start()`` resets again
    when the first /drain arrives).

    Also reopens the per-plane fds: even though ``open(..., 'a')`` is
    safe to share across forks at the OS level, Python's TextIO buffer
    and the line-buffer state are NOT shared cleanly — interleaved
    writes from parent and child would mangle output. Reopening in
    the child gives it its own independent buffer.
    """
    global _t0
    _t0 = time.perf_counter()
    _open_plane_fds()


# Hook only registers if os.register_at_fork is available (Python
# 3.7+, POSIX). Forks happen exactly once per worker spawn so cost
# is negligible.
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_after_fork)


def set_level(level: int) -> None:
    """Override the verbosity level mid-run (e.g. tests, /debug toggle)."""
    global LEVEL
    LEVEL = max(0, min(2, int(level)))


def cell_start() -> None:
    """Reset the ``t+0ms`` reference. Call once at the start of each
    cell — typically from the /drain handler when a new ``cell_id``
    arrives — so subsequent ``dlog`` timestamps in any thread show
    elapsed time since that cell's start.
    """
    global _t0
    _t0 = time.perf_counter()


def _ts_inner() -> str:
    """Relative timestamp body without surrounding brackets, e.g.
    ``t+45ms`` or ``t+1.2s`` or ``t+?``."""
    if _t0 is None:
        return "t+?"
    elapsed_s = time.perf_counter() - _t0
    if elapsed_s < 1.0:
        return f"t+{int(elapsed_s * 1000)}ms"
    return f"t+{elapsed_s:.1f}s"


def _format_line(*, pid: int, tag: str, depth: int, msg: str) -> str:
    """Build the canonical line that both ``dlog`` and
    ``ContextRoutingHandler`` emit. Format is:

        [pid=N t+Xms] {indent}[{TAG}] {msg}

    The ``pid=`` prefix disambiguates multi-process interleave
    (zygote root + base node + tree-grow children + gpu workers all
    share the same physical sink in single-fd mode). The bracketed
    tag column is padded so messages at the same depth line up. The
    full prefix ``[pid=… t+…]`` is itself padded so the tag column
    aligns across pids of different digit counts.
    """
    indent = "  " * max(0, depth)
    tag_str = f"[{tag}]"
    tag_padded = tag_str.ljust(_TAG_COL_WIDTH)
    prefix = f"[pid={pid} {_ts_inner()}]".ljust(_PREFIX_COL_WIDTH)
    return f"{prefix} {indent}{tag_padded} {msg}"


def _emit(line: str, fd: TextIO) -> None:
    """Write a fully-formatted line to the given file descriptor.

    The lock serializes concurrent writers within one process. Across
    processes, line-buffered ``open(..., 'a')`` on POSIX gives atomic
    appends for writes ≤ ``PIPE_BUF`` (4096 bytes on Linux) — log
    lines stay well under that, so cross-process interleave at the
    line level is fine without an inter-process mutex."""
    with _lock:
        try:
            fd.write(line + "\n")
            fd.flush()
        except Exception:
            # Last-resort: never let logging crash a worker.
            pass


def dlog(level: int, depth: int, tag: str, msg: str = "") -> None:
    """Emit a structured tree-form log line.

    Args:
        level: 0 / 1 / 2 — line is emitted only if ``LEVEL >= level``.
            L0 = always (phase summaries), L1 = per-unit / per-step
            (default off), L2 = sub-step internals (default off).
        depth: 0 / 1 / 2 / 3 — indentation depth (2 spaces / depth).
            Use 0 for top-level phase boundaries, 1 for that phase's
            children, etc.
        tag: short uppercase identifier wrapped in brackets, e.g.
            ``"CELL"``, ``"UNIT"``, ``"ARENA-LOAD"``. The brackets
            are added by this function — pass without them. Tag
            membership in ``_DATA_PLANE_TAGS`` / ``_CTRL_PLANE_TAGS``
            decides which sink the line writes to.
        msg: free-form ``key=value key=value`` content. Keep it under
            ~120 chars so the line stays readable.
    """
    if level > LEVEL:
        return
    line = _format_line(pid=os.getpid(), tag=tag, depth=depth, msg=msg)
    _emit(line, _route_for_tag(tag))


def dlog_phase_start(level: int, depth: int, tag: str, msg: str = "") -> None:
    """Convenience: emit ``[TAG] start <msg>``. Sugar for
    ``dlog(level, depth, tag, "start " + msg)``."""
    dlog(level, depth, tag, f"start {msg}".rstrip())


def dlog_phase_end(level: int, depth: int, tag: str, msg: str = "") -> None:
    """Convenience: emit ``[TAG] end <msg>``."""
    dlog(level, depth, tag, f"end {msg}".rstrip())


# Open plane fds at import time so the very first dlog call already
# routes correctly (e.g. ``BASE-CUDA-DEBUG`` emitted during zygote
# import, before any explicit bootstrap call).
_open_plane_fds()


__all__ = [
    "LEVEL",
    "set_level",
    "cell_start",
    "dlog",
    "dlog_phase_start",
    "dlog_phase_end",
    "_format_line",
    "_route_for_context",
    "_lock",
]
