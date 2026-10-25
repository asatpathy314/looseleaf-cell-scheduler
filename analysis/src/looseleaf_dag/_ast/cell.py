"""Light cell record — replaces marimo's CellImpl for analysis-only use.

marimo's ``CellImpl`` is an msgspec Struct carrying compiled code
objects, run state, and serialization hooks (the transitive source of
the msgspec + narwhals dependencies). The DAG daemon only ever reads
the static-analysis fields, so this dataclass carries exactly those.
Field names match ``CellImpl``'s so the graph code is unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional

from looseleaf_dag._ast.visitor import ImportData, VariableData

Name = str


@dataclass
class ImportWorkspace:
    """Mirror of marimo._ast.cell.ImportWorkspace."""

    is_import_block: bool = False
    imported_defs: set[Name] = field(default_factory=set)


@dataclass
class CellData:
    """Static-analysis view of one notebook cell."""

    cell_id: str
    code: str
    defs: set[Name]
    refs: set[Name]
    variable_data: dict[Name, list[VariableData]]
    used_own_defs: set[Name]
    deleted_refs: set[Name]
    import_workspace: ImportWorkspace
    # Python-only environment; kept for graph-code compatibility.
    language: str = "python"
    sql_refs: dict[Name, object] = field(default_factory=dict)
    # Jupyter execution counter for this cell (None = never executed).
    # Drives the last-executed-definer rule (docs/design/03 §2): a name
    # is resolved through the definer with the highest count among those
    # that ran; never-executed definers contribute nothing.
    execution_count: Optional[int] = None

    @property
    def imports(self) -> Iterable[ImportData]:
        """Import bindings of this cell (CellImpl.imports, verbatim)."""
        import_data: list[ImportData] = []
        for data in self.variable_data.values():
            import_data.extend(
                [
                    datum.import_data
                    for datum in data
                    if datum.import_data is not None
                ]
            )
        return import_data
