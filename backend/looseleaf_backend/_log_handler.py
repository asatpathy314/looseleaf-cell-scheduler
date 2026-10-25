# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""Stdlib-logging handler that routes records by ``_log_ctx`` ContextVar.

Third-party libraries (httpx, transformers, huggingface_hub, uvicorn,
ray, fastapi, ...) and marimo's own ``logging.getLogger(...)`` calls
emit records via the stdlib logging tree. Without intervention they
all end up wherever the root logger's handlers point — historically
that was a single ``logging.basicConfig`` configured StreamHandler in
zygote.py, mixing third-party noise with marimo's own logs and giving
no way to separate user-cell-triggered logs from internal logs.

This handler reads the per-context ``_log_ctx`` ContextVar (set by
``set_role()`` at process bootstrap, temporarily overridden to
``user_cell`` by ``execute_cell``) and routes each record to one of
three sinks:

  - ``user_cell``    → the active cell's stdout queue
                       (``gpu_worker._current_stdout_queue``), so
                       e.g. ``httpx`` HTTP requests issued by user
                       code in ``AutoModelForCausalLM.from_pretrained``
                       appear in the FE cell console alongside the
                       user's own ``print()`` output. If no queue is
                       active (handler fires outside a cell), falls
                       through to ``data_plane`` since the gpu_worker
                       process default is data plane.
  - ``data_plane``   → ``$LOOSELEAF_LOG_DIR/data.log`` via
                       ``_log._DATA_FD``.
  - ``control_plane`` → ``$LOOSELEAF_LOG_DIR/control.log`` via
                       ``_log._CTRL_FD``.

Routing is by **call context, not by logger name** — the same
``httpx`` call lands in three different sinks depending on who
triggered the underlying HTTP request.

Format aligns with ``_log.dlog``: ``[pid=N t+Xms] [STDLIB-{LOGGER}]
{message}``. dlog and stdlib lines in the same file therefore look
visually consistent and grep-friendly.
"""
from __future__ import annotations

import logging
import os

from looseleaf_backend import _log
from looseleaf_backend._log_context import _log_ctx


# Stdlib loggers are tagged ``STDLIB-{TOP_MODULE}`` where TOP_MODULE
# is the first dotted component of ``record.name`` uppercased — e.g.
# ``huggingface_hub.file_download`` → ``STDLIB-HUGGINGFACE_HUB``,
# ``uvicorn.access`` → ``STDLIB-UVICORN``. Sub-module detail lives in
# ``record.name`` itself which can be added to the message if a future
# user wants finer granularity, but for the tag column the top-level
# is enough — it identifies the source library at a glance and keeps
# the column aligned with dlog tags (which are also short).


def _stdlib_tag_for(record: logging.LogRecord) -> str:
    name = (record.name or "ROOT")
    top = name.split(".", 1)[0]
    return f"STDLIB-{top.upper()}"


def _user_cell_line(record: logging.LogRecord) -> str:
    """Format a log record for the user's cell console.

    The user is reading their cell output panel, not a system log —
    they expect lines that look like a normal library print, not
    structured ``[pid=N t+Xms] [STDLIB-HTTPX]`` system format. Drops
    the PID/t+ prefix and the STDLIB tag; keeps a tiny ``[logger]``
    hint so the user can tell that the line came from a third-party
    library (e.g. ``[httpx]``) rather than their own ``print()``.
    """
    name = (record.name or "").split(".", 1)[0].lower()
    if not name or name == "root":
        return record.getMessage()
    return f"[{name}] {record.getMessage()}"


class ContextRoutingHandler(logging.Handler):
    """Single root handler that routes by ``_log_ctx`` ContextVar.

    Format depends on the destination:
      - ``user_cell``    → bare ``[logger] message`` so it visually
                           merges with the user's own ``print()``
                           output in the cell console.
      - ``data_plane``   → ``[pid=N t+Xms] [STDLIB-XXX] message`` so
                           the line interleaves cleanly with dlog
                           output in ``data.log``.
      - ``control_plane`` → same structured format, in ``control.log``.
    """

    def emit(self, record: logging.LogRecord) -> None:  # noqa: D401
        try:
            ctx = _log_ctx.get()
            if ctx == "user_cell":
                # Late import — gpu_worker imports back from this
                # module's package transitively, so we keep the
                # reference inside emit() to avoid an import cycle
                # at module load time.
                from looseleaf_backend import gpu_worker
                queue = getattr(gpu_worker, "_current_stdout_queue", None)
                if queue is not None:
                    try:
                        queue.put(_user_cell_line(record) + "\n")
                        return
                    except Exception:
                        # Queue might be closed between cells; fall
                        # through to data plane sink with the
                        # structured format.
                        pass
                # No active cell exec — degrade to data plane (the
                # gpu_worker process default; better than control).
                ctx_for_fd = "data_plane"
            else:
                ctx_for_fd = ctx
            line = _log._format_line(
                pid=os.getpid(),
                tag=_stdlib_tag_for(record),
                depth=0,
                msg=record.getMessage(),
            )
            _log._emit(line, _log._route_for_context(ctx_for_fd))
        except Exception:
            # logging.Handler convention — never raise from emit().
            self.handleError(record)


def install(root: logging.Logger | None = None) -> None:
    """Replace the root logger's handlers with a single
    ``ContextRoutingHandler``.

    Idempotent: calling this twice (e.g. once at import time, once at
    FastAPI startup) results in exactly one handler installed. The
    log level is set to ``INFO`` to match the previous
    ``logging.basicConfig`` default; raise it externally if desired.
    """
    if root is None:
        root = logging.getLogger()
    # Remove any existing handlers (basicConfig handlers, prior
    # installations of this handler, etc.).
    for existing in list(root.handlers):
        try:
            root.removeHandler(existing)
            existing.close()
        except Exception:
            pass
    root.addHandler(ContextRoutingHandler())
    root.setLevel(logging.INFO)


__all__ = ["ContextRoutingHandler", "install"]
