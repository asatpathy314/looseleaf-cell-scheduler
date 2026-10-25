"""Notebook-level DAG daemon for Jupyter semantics.

Port of ``marimo/_pyodide/bootstrap.py``'s ``_KernelDagDaemon`` with the
marimo ``Kernel`` removed: cells are compiled and registered into a
``DirectedGraph`` directly, so no runtime context, no execution, and no
single-definition validation — multiple cells defining the same name is
the normal case here; closures resolve each name through its
last-executed definer (docs/design/03 §2).

Contract: ``get_min_deps`` returns per-cell dicts shaped exactly like
the frontend's ``DagMinDepsResult`` (``types.ts``): minVars,
minImports, refImports, effectiveImports, defs, isImportBlock.
``get_variables`` feeds the dependency-graph panel (declaredBy /
usedBy per variable name).

Self-contained since the vendoring pass: per-cell analysis comes from
``looseleaf_dag._ast`` (marimo's visitor vendored with SQL stubbed,
run with ``ignore_local=True``) and the graph from
``looseleaf_dag._dataflow``. Two deliberate improvements over the
marimo-backed version:

- leading-underscore names are ordinary globals (Jupyter semantics),
  so cross-cell ``_private`` deps resolve — the blind spot LooseLeaf's
  backend papered over with ``cumul_imports`` does not exist here;
- no msgspec/narwhals/packaging runtime deps (they entered only
  through marimo's CellImpl serialization machinery).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional

from looseleaf_dag._ast import BUILTINS, compile_cell
from looseleaf_dag._dataflow import NotebookGraph


@dataclass
class CellRecord:
    code: str
    registered: bool
    error: Optional[str] = None


EMPTY_DEPS: dict[str, Any] = {
    "minVars": [],
    "minImports": [],
    "refImports": [],
    "effectiveImports": [],
    "defs": [],
    "isImportBlock": False,
}


@dataclass
class NotebookDagDaemon:
    """Incremental static-analysis daemon over one notebook."""

    _graph: Any = None
    _cells: dict[str, CellRecord] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self._graph is None:
            self._graph = NotebookGraph()

    # ── sync ──────────────────────────────────────────────────────────

    def sync(
        self,
        cells: dict[str, str],
        run_ids: list[str],
        delete_ids: list[str],
        execution_counts: Optional[dict[str, Optional[int]]] = None,
    ) -> dict[str, str]:
        """Mirror the marimo daemon's sync_graph without execution.

        ``cells`` is the full current notebook (id -> source),
        ``run_ids`` the cells whose code changed, ``delete_ids`` the
        removed cells. Cells present in the graph but absent from
        ``cells`` are treated as deleted (orphan sweep, same as
        ``bootstrap.sync_graph``).

        ``execution_counts`` (cell_id -> Jupyter execution counter or
        None) may change with no code change (a run), so it is applied
        to every registered cell it names, not only to ``run_ids``.

        Returns cell_id -> error string for cells whose new source
        failed to compile; those keep their previous registration so
        transiently-invalid code while typing does not drop deps.
        """
        orphaned = set(self._cells.keys()) - set(cells.keys())
        for cell_id in set(delete_ids) | orphaned:
            self._delete(cell_id)

        errors: dict[str, str] = {}
        for cell_id in run_ids:
            if cell_id not in cells:
                continue
            raw = cells[cell_id]
            prev = self._cells.get(cell_id)
            if prev is not None and prev.code == raw and prev.registered:
                continue

            from looseleaf_dag.transform import transform_cell_source

            transformed = transform_cell_source(raw)
            try:
                cell = compile_cell(
                    transformed.code, cell_id=cell_id
                )
            except SyntaxError as exc:
                errors[cell_id] = str(exc)
                record = self._cells.setdefault(
                    cell_id, CellRecord(code=raw, registered=False)
                )
                record.error = str(exc)
                # Keep the previous registration (record.code stays at
                # the last successfully-compiled source when registered).
                continue

            if prev is not None and prev.registered:
                self._graph.delete_cell(cell_id)
            self._graph.register_cell(cell_id, cell)
            self._cells[cell_id] = CellRecord(code=raw, registered=True)

        if execution_counts:
            for cell_id, count in execution_counts.items():
                cell = self._graph.cells.get(cell_id)
                if cell is not None:
                    cell.execution_count = count
        return errors

    def _delete(self, cell_id: str) -> None:
        record = self._cells.pop(cell_id, None)
        if record is not None and record.registered:
            self._graph.delete_cell(cell_id)

    # ── queries ───────────────────────────────────────────────────────

    def get_min_deps(self, cell_ids: list[str]) -> dict[str, Any]:
        """Per-cell speculation inputs, DagMinDepsResult-shaped.

        Faithful port of ``_KernelDagDaemon.get_min_deps``
        (bootstrap.py:348-419); see that docstring for what each field
        means and why refImports vs minImports differ.
        """
        results: dict[str, Any] = {}
        for cell_id in cell_ids:
            cid = cell_id
            if cid not in self._graph.cells:
                results[cell_id] = dict(EMPTY_DEPS)
                continue
            cell = self._graph.cells[cid]
            # Closures under the last-executed-definer rule (closures.py);
            # routing evidence via the unified walk (routing.py).
            from looseleaf_dag import closures

            min_vars = sorted(closures.min_vars(self._graph, cid) - BUILTINS)
            defs = sorted(cell.defs)

            ref_imports = closures.min_imports(self._graph, cid)
            from looseleaf_dag import routing

            effective_imports = routing.effective_imports(self._graph, cid)
            cell_imports = self._graph.get_imports(cid)
            min_imports = {**effective_imports, **cell_imports}

            results[cell_id] = {
                "minVars": min_vars,
                "minImports": [
                    asdict(min_imports[name])
                    for name in sorted(min_imports.keys())
                ],
                "refImports": [
                    asdict(ref_imports[name])
                    for name in sorted(ref_imports.keys())
                ],
                "effectiveImports": [
                    asdict(effective_imports[name])
                    for name in sorted(effective_imports.keys())
                ],
                "defs": defs,
                "isImportBlock": cell.import_workspace.is_import_block,
            }
        return results

    def get_variables(self) -> list[dict[str, Any]]:
        """Variable table for the dependency-graph panel.

        ``declaredBy`` may contain several cells — multi-def is data
        here, not an error; the panel renders it (and the frontend can
        badge it).
        """
        out = []
        for name, declared_by in sorted(self._graph.definitions.items()):
            is_import = any(
                datum.kind == "import"
                for cid in declared_by
                if (cell := self._graph.cells.get(cid)) is not None
                for datum in cell.variable_data.get(name, [])
            )
            out.append(
                {
                    "name": name,
                    "declaredBy": sorted(declared_by),
                    "usedBy": sorted(
                        self._graph.get_referring_cells(
                            name, language="python"
                        )
                    ),
                    # Lets the panel de-emphasize import edges (torch
                    # et al. fan out to every cell and drown variable
                    # flow — marimo special-cases `mo` the same way).
                    "isImport": is_import,
                }
            )
        return out

    def cell_error(self, cell_id: str) -> Optional[str]:
        record = self._cells.get(cell_id)
        return record.error if record else None
