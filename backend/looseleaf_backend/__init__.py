"""looseleaf_backend — the LooseLeaf serverless GPU notebook runtime,
standalone (Jupyter edition).

Ported from ``marimo/_server/serverless`` in the LooseLeaf-on-marimo repo.
The runtime core (zygote import-cache tree, variable-granularity checkpoint
into a host-wide arena pool, GreedyDual worker cache, cross-host
MSG_ZEROCOPY transfer, edit-window prefetch) is unchanged; the execution
and I/O faces are Jupyter's: IPython cells, mimebundle output, an SSE run
contract, and a standalone Starlette server (``looseleaf_backend.server``).

Import lazily — most modules pull torch/ray/redis; the package root must
stay light so ``python -m looseleaf_backend.zygote`` and friends do not
pay for what they do not use.
"""

__all__ = ["__version__"]
__version__ = "0.1.0"
