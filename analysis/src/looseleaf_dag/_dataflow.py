"""Notebook graph, trimmed to what Jupyter analysis actually needs.

marimo's ``DirectedGraph`` (1432 lines) additionally maintains
children/parents/siblings edge sets, cycle detection, disabled-cell
propagation, SQL hierarchical matching, and a mutation lock — all in
service of *reactive re-execution*, which Jupyter deliberately does
not have (cells run when the user runs them; cross-cell "cycles" are
legal because execution order resolves them). What survives:

- ``cells`` / ``definitions`` — the two indexes every closure walks
  (``definitions`` is name → set of defining cells; multi-def is data
  here, not an error);
- ``get_referring_cells`` — the Python branch only;
- ``get_imports`` — bound name → ImportData, resolved through the
  last-executed definer (docs/design/03 §2, 04 §2): under Jupyter the
  same alias may be bound to different modules in different cells, and
  the one to replay is the one that ran last. Import bindings do not go
  through the store, so the value layer cannot decide this — the graph
  does, with the same rule the closures use.
- ``effective_definers`` — the single home of that rule.

The transitive-refs walkers live in ``closures.py``; the routing walk
(effective imports) in ``routing.py``. Nothing from marimo's
``dataflow.py`` is vendored anymore.
"""

from __future__ import annotations

from typing import Optional

from looseleaf_dag._ast.cell import CellData
from looseleaf_dag._ast.visitor import ImportData

Name = str
CellId = str


class NotebookGraph:
    def __init__(self) -> None:
        self.cells: dict[CellId, CellData] = {}
        self.definitions: dict[Name, set[CellId]] = {}

    def register_cell(self, cell_id: CellId, cell: CellData) -> None:
        assert cell_id not in self.cells, f"cell {cell_id} already registered"
        self.cells[cell_id] = cell
        for name in set(cell.defs) | set(cell.variable_data.keys()):
            self.definitions.setdefault(name, set()).add(cell_id)

    def delete_cell(self, cell_id: CellId) -> None:
        cell = self.cells.pop(cell_id, None)
        if cell is None:
            return
        for name in set(cell.defs) | set(cell.variable_data.keys()):
            definers = self.definitions.get(name)
            if definers is None:
                continue
            definers.discard(cell_id)
            if not definers:
                del self.definitions[name]

    def effective_definers(self, name: Name) -> set[CellId]:
        """Definers of ``name`` that the closures should follow.

        The single place the last-executed-definer rule lives
        (docs/design/03 §2): among the cells defining ``name``, those
        with an ``execution_count`` are candidates; the one with the
        highest count wins (exact ties — impossible in a real Jupyter
        session — keep all tied cells, deterministic and safe). If no
        definer has executed, the name does not exist in the store and
        nothing is followed: returns an empty set.

        Callers that need the walk's *origin* cell (the target cell,
        which is about to run and may itself be unexecuted) resolve its
        own names against itself, not through this method.
        """
        definers = self.definitions.get(name)
        if not definers:
            return set()
        best: Optional[int] = None
        chosen: set[CellId] = set()
        for cid in definers:
            cell = self.cells.get(cid)
            if cell is None or cell.execution_count is None:
                continue
            count = cell.execution_count
            if best is None or count > best:
                best = count
                chosen = {cid}
            elif count == best:
                chosen.add(cid)
        return chosen

    def get_imports(
        self, cell_id: Optional[CellId] = None
    ) -> dict[Name, ImportData]:
        """Bound import name → ImportData.

        With ``cell_id``: that cell's own import bindings (all of them —
        it is the walk's origin). Without: the notebook-wide binding for
        each name, chosen from the last-executed definer of that name;
        a name whose import-defining cells never ran is not bound
        (03 §2). If several definers tie on count (impossible in a real
        session), the last-registered wins, deterministically.
        """
        imports: dict[Name, ImportData] = {}
        if cell_id is not None:
            for imported in self.cells[cell_id].imports:
                imports[imported.definition] = imported
            return imports

        for name, definers in self.definitions.items():
            effective = self.effective_definers(name)
            if not effective:
                continue
            chosen: Optional[ImportData] = None
            # Iterate in registration order so a tie resolves to the
            # last-registered cell (previous behavior).
            for cid in self.cells:
                if cid not in effective:
                    continue
                for datum in self.cells[cid].variable_data.get(name, []):
                    if datum.kind == "import" and datum.import_data is not None:
                        chosen = datum.import_data
            if chosen is not None:
                imports[name] = chosen
        return imports

    def get_referring_cells(
        self, name: Name, language: str = "python"
    ) -> set[CellId]:
        """Cells that reference ``name`` (marimo's Python branch)."""
        del language  # python-only environment
        return {
            cid for cid, cell in self.cells.items() if name in cell.refs
        }
