"""LooseLeaf ↔ Jupyter control-plane adapter.

Replaces the marimo-server coupling on the run path: where LooseLeaf's
dispatcher used to synthesize marimo CellOps into a marimo WebSocket
session (``dispatcher.py:1584-1634``), Jupyter frontends instead
consume a plain SSE stream defined here (:mod:`.protocol`) and the
browser-side kernel adapter translates it to iopub messages.

Two executor backends:

- ``dev`` — in-process execution with per-session namespaces, adapted
  from the GPU worker's ``gpu_exec.py`` with Jupyter mimebundle output.
  Lets the whole frontend stack be developed and tested on a laptop
  with no GPU cluster, Redis, or Ray.
- ``looseleaf`` — forwards to a real LooseLeaf deployment
  (``LOOSELEAF_BACKEND_URL``): ``/api/prefetch`` proxies to
  ``/serverless/prefetch``, ``/api/run`` proxies the GPU worker's SSE.
  Requires the (planned) direct-SSE run endpoint on the LooseLeaf
  server; see PORTING.md.
"""

from looseleaf_jupyter_server.app import create_app

__all__ = ["create_app"]
