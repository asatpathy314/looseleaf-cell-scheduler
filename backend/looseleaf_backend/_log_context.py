# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""Per-process log routing context for serverless processes.

Companion to ``_log.py`` (dlog, tag-based routing) and
``_log_handler.py`` (stdlib logging → context-based routing).

The ContextVar held here drives where stdlib ``logging`` records emitted
by third-party libraries (httpx, transformers, uvicorn, ray ...) land:

  - ``user_cell``   → the active cell's stdout queue → SSE → FE console.
                      Set transiently by ``execute_cell`` via the
                      ``enter_user_cell()`` context manager.
  - ``data_plane``  → ``$LOOSELEAF_LOG_DIR/data.log``. Default for
                      gpu_worker, cpu_worker.
  - ``control_plane`` → ``$LOOSELEAF_LOG_DIR/control.log``. Default for
                      zygote root, zygote tree-grow children, host_agent.

Why a ContextVar (not a thread-local or module-global): asyncio's
``create_task`` automatically copies the parent's context, so any task
spawned during ``execute_cell`` inherits ``user_cell`` without manual
plumbing. The ``Thread`` boundary does NOT propagate — accepted
trade-off (e.g. tokenizer parallel threads will fall back to the
process default, which is data_plane for gpu_worker — a misroute, but
not a wrong-process or wrong-machine misroute).

Why default ``control_plane``: a log line emitted before any
``set_role()`` call (e.g. import-time errors) is more useful surfaced
in control.log than buried in data.log, since startup faults are a
control-plane concern.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator, Literal

LogContext = Literal["user_cell", "data_plane", "control_plane"]

_log_ctx: ContextVar[LogContext] = ContextVar(
    "looseleaf_log_context", default="control_plane"
)


def set_role(ctx: LogContext) -> None:
    """Set the process default log context. Call once at bootstrap.

    Subsequent ``ContextVar.set`` calls inside ``enter_user_cell``
    create temporary overrides that ``reset`` back to whatever role
    was last set here.
    """
    _log_ctx.set(ctx)


def get_context() -> LogContext:
    return _log_ctx.get()


@contextmanager
def enter_user_cell() -> Iterator[None]:
    """Temporarily switch the log context to ``user_cell``.

    Used by ``gpu_worker.execute_cell`` around the actual
    user-code ``exec_cell`` call so that stdlib logging emitted from
    within user code (e.g. ``httpx`` HTTP requests triggered by
    ``AutoModelForCausalLM.from_pretrained``) routes to the cell's
    SSE-streamed stdout queue rather than to the system data.log.

    On exit the previous context (typically ``data_plane`` for the
    gpu_worker process) is restored.
    """
    token = _log_ctx.set("user_cell")
    try:
        yield
    finally:
        _log_ctx.reset(token)


__all__ = [
    "LogContext",
    "set_role",
    "get_context",
    "enter_user_cell",
]
