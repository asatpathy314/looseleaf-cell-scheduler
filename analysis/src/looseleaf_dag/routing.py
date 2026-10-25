"""GPU routing evidence: the effective import set of a cell.

Answers "will running this cell touch a package on the GPU list?" —
a different question from S_c/I_c ("what does the cell need"), see
docs/design/01 §4 and 04 §1.

Replaces the vendored ``get_effective_imports``, whose two walks (a
variable walk that skipped functions, and a function walk that neither
traced body variables to their producers nor counted body-internal
imports) left the real-world A5/A6/A7 shapes invisible (docs/design/02).

One BFS over names, starting from what the target cell's top level
executes, following every kind of name to the end (04 §1.2):

- an import name (used)            → evidence
- a variable                       → follow its RHS references
- a function/class/lambda          → follow its body references and
                                     count its body-internal imports
- ``a.b()`` method calls           → not resolved (``a`` itself is
                                     followed — that is what covers A6)

Execution gate: only at the *start*. A callable merely defined at top
level and never referenced by an executed statement contributes
nothing; anything reached *through* the walk is followed. Upstream
names resolve through ``graph.effective_definers`` (last-executed
definer, 03 §2); the target cell is the walk's origin regardless of its
own execution count and resolves its own defs against itself.

Width: as wide as I_c's walk (through variables) — deliberately wider
than S_c's callable-only walk. Routing restores nothing, so width costs
nothing and misses cost crashes.
"""

from __future__ import annotations

from typing import Any

from looseleaf_dag._ast.visitor import ImportData

Name = str

_LAMBDA = "_lambda"


def _is_lambda(datum: Any) -> bool:
    return datum.kind == "variable" and _LAMBDA in (datum.required_refs or set())


def _is_callable(datum: Any) -> bool:
    return datum.kind in ("function", "class") or _is_lambda(datum)


def _start_names(cell: Any) -> set[Name]:
    """Names the target cell's top level executes (04 §1.2 start set).

    Mirrors what the vendored walk treated as immediate, unified:
    - every top-level variable assignment's RHS refs (all entries per
      name — same-cell multiple assignment / branches → union);
    - top-level bare expressions (cell.refs not accounted for by
      variable_data and not deferred inside bodies);
    - decorators/defaults/base classes of top-level defs (unbounded);
    - class attribute refs (execute at class-definition time);
    - own defs used at top level (``used_own_defs``): imports and
      callables the cell itself defines and then uses.
    """
    start: set[Name] = set()
    deferred: set[Name] = set()
    accounted: set[Name] = set()

    for name, data_list in cell.variable_data.items():
        for data in data_list:
            required = set(data.required_refs or set())
            unbounded = set(data.unbounded_refs or set())
            accounted |= required | unbounded
            if data.kind in ("function", "class"):
                deferred |= set(data.deferred_imports or set())
                start |= unbounded  # decorators, defaults, bases
                if data.kind == "class":
                    # class attribute refs execute at definition time
                    start |= required - set(data.deferred_imports or set())
            elif data.kind == "variable":
                if _LAMBDA in required:
                    deferred |= required - {_LAMBDA}
                else:
                    start |= required
            # kind == "import": binding only; counted if used (below)

    toplevel_bare = set(cell.refs) - accounted - deferred
    start |= toplevel_bare

    # Own defs referenced at top level: cell.refs excludes self-defs, so
    # ``import torch; print(torch.x)`` or ``def f(): ...; f()`` surface
    # only through used_own_defs.
    start |= set(getattr(cell, "used_own_defs", set()) or set())

    start.discard(_LAMBDA)
    return start


def effective_imports(graph: Any, cell_id: str) -> dict[Name, ImportData]:
    """The target cell's effective import set (see module docstring)."""
    if cell_id not in graph.cells:
        raise ValueError(f"Cell {cell_id} not in graph.")
    target = graph.cells[cell_id]

    all_imports: dict[Name, ImportData] = graph.get_imports()
    evidence: dict[Name, ImportData] = {}
    seen: set[Name] = set()
    queue: list[Name] = list(_start_names(target))

    def definers_of(name: Name) -> list[Any]:
        # The target cell resolves its own defs against itself; upstream
        # names go through the last-executed-definer rule.
        cells: list[Any] = []
        if name in target.variable_data:
            cells.append(target)
        for cid in graph.effective_definers(name):
            if cid == cell_id:
                continue
            c = graph.cells.get(cid)
            if c is not None:
                cells.append(c)
        return cells

    while queue:
        name = queue.pop()
        if name in seen:
            continue
        seen.add(name)

        if name in all_imports:
            evidence.setdefault(name, all_imports[name])
            continue

        for cell in definers_of(name):
            for datum in cell.variable_data.get(name, []):
                if datum.kind == "import":
                    if datum.import_data is not None:
                        evidence.setdefault(name, datum.import_data)
                elif datum.kind == "variable" and not _is_lambda(datum):
                    queue.extend(
                        r for r in (datum.required_refs or set()) if r not in seen
                    )
                elif _is_callable(datum):
                    refs = set(datum.required_refs or set()) - {_LAMBDA}
                    refs |= set(datum.unbounded_refs or set())
                    queue.extend(r for r in refs if r not in seen)
                    for imp in getattr(datum, "body_imports", []) or []:
                        # Body imports are function-local: keyed by their
                        # bound name; a top-level binding of the same
                        # name (already in evidence) wins.
                        evidence.setdefault(imp.definition, imp)

    return evidence
