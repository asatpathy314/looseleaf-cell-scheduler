"""The run-stream SSE contract between server and kernel adapter.

One POST /api/run produces one SSE stream:

    event: status          data: {"state": "busy"}
    event: stream          data: {"name": "stdout"|"stderr", "text": str}    (0..n)
    event: display_data    data: {"data": mimebundle, "metadata": {},
                                  "transient": {"display_id"?}, "update": bool} (0..n)
    event: clear_output    data: {"wait": bool}                                (0..n)
    event: execute_result  data: {"execution_count": int|null, "data": mimebundle,
                                  "metadata": {}}                              (0..1)
    event: error           data: {"ename": str, "evalue": str,
                                  "traceback": [str]}                          (0..1)
    event: done            data: {"status": "ok"|"error"}

Event names are Jupyter's iopub message types; the browser-side kernel
adapter maps them 1:1 (status→busy/idle, stream, display_data /
update_display_data, clear_output, execute_result, error). ``done`` is
emitted only once the cell's state is durable on the backend
(docs/design/06 §3.1) and closes the execute_request reply with the
matching status. Same contract as ``looseleaf_backend.jupyter_exec``;
in prod this server is a passthrough proxy for it.
"""

from __future__ import annotations

import json
from typing import Any


def sse_event(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def parse_sse(body: str) -> list[tuple[str, dict[str, Any]]]:
    """Inverse of sse_event, for tests and simple clients."""
    events: list[tuple[str, dict[str, Any]]] = []
    for block in body.split("\n\n"):
        event, data = None, None
        for line in block.split("\n"):
            if line.startswith("event: "):
                event = line[len("event: "):]
            elif line.startswith("data: "):
                data = json.loads(line[len("data: "):])
        if event is not None and data is not None:
            events.append((event, data))
    return events
