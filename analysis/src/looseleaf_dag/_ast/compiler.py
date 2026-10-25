"""Minimal compile_cell — parse + scoped visit + assemble.

marimo's ``compile_cell`` (617-line module) additionally produces
compiled code objects, linecache entries, pytest assertion rewrites,
markdown/SQL detection, and setup-cell handling — all execution-side
concerns. Analysis needs none of it; this keeps the three steps that
matter and nothing else.

Deliberate semantic change vs marimo: the visitor runs with
``ignore_local=True``, so leading-underscore names are ordinary
globals (Jupyter semantics) instead of cell-local mangled names
(marimo semantics). This removes the ``_private`` cross-cell blind
spot that LooseLeaf's backend compensated for with cumul_imports.
"""

from __future__ import annotations

import ast

from looseleaf_dag._ast.cell import CellData, ImportWorkspace
from looseleaf_dag._ast.visitor import ScopedVisitor


def compile_cell(code: str, cell_id: str) -> CellData:
    # Non-breaking spaces arrive from some frontends and are syntax
    # errors to the parser (same normalization as marimo).
    code = code.replace("\u00a0", " ")
    module = ast.parse(code)

    if not module.body:
        return CellData(
            cell_id=cell_id,
            code=code,
            defs=set(),
            refs=set(),
            variable_data={},
            used_own_defs=set(),
            deleted_refs=set(),
            import_workspace=ImportWorkspace(is_import_block=False),
        )

    is_import_block = all(
        isinstance(stmt, (ast.Import, ast.ImportFrom))
        for stmt in module.body
    )

    # ignore_local=True: no underscore mangling (see module docstring).
    v = ScopedVisitor(ignore_local=True)
    v.visit(module)

    return CellData(
        cell_id=cell_id,
        code=code,
        defs=v.defs,
        refs=v.refs,
        variable_data=v.variable_data,
        used_own_defs=v.used_own_defs,
        deleted_refs=v.deleted_refs,
        import_workspace=ImportWorkspace(is_import_block=is_import_block),
    )
