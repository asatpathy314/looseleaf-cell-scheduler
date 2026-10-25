"""Jupyter-semantics DAG analysis for LooseLeaf.

This package re-homes the LooseLeaf DAG daemon (previously
``marimo/_pyodide/bootstrap.py``'s ``_KernelDagDaemon``) for imperative
Jupyter notebooks:

- Per-cell facts (defs / refs / imports / variable_data) come from
  marimo's AST visitor via ``marimo._ast.compiler.compile_cell`` —
  reused verbatim.
- Cross-cell closures reuse ``marimo._runtime.dataflow.DirectedGraph``.
  The graph's ``definitions`` map is ``name -> set[CellId]``; multiple
  definitions of one name — an error in marimo, the *normal case* in
  Jupyter — resolve through the last-executed definer
  (``executionCount``), mirroring how restore resolves refs by name
  against the session manifest (last-write-wins). Never-executed
  definers contribute nothing. Correctness is unaffected by
  construction: the closures feed only prefetch/warmup/routing.
- IPython constructs (%magics, !shell, ? help) are rewritten to
  analyzable Python by :mod:`looseleaf_dag.transform` before
  compilation.

The public surface is :class:`looseleaf_dag.daemon.NotebookDagDaemon`,
whose ``get_min_deps`` output matches the frontend ``DagMinDepsResult``
contract (camelCase keys) byte-for-byte with the marimo-wasm daemon.
"""

from looseleaf_dag.daemon import NotebookDagDaemon
from looseleaf_dag.transform import transform_cell_source

__all__ = ["NotebookDagDaemon", "transform_cell_source"]
