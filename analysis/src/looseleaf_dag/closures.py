"""Transitive closures (S_c, I_c) over a multi-def graph.

marimo's ``DirectedGraph`` walkers (``_get_full_transitive_references``,
``_get_transitive_references_with_unbounded``) dequeue a name as soon as
the *first* defining cell in set-iteration order is processed. Under
marimo semantics that is unreachable (single definer per name); under
Jupyter semantics it makes closures depend on ``PYTHONHASHSEED``.

These reimplementations resolve every name through
``graph.effective_definers`` — the **last-executed definer** rule of
docs/design/03 §2: the definer with the highest ``executionCount``
among those that ran; never-executed definers contribute nothing (the
name does not exist in the store). This mirrors restore's
last-write-wins exactly, so the closure is precise for the current
store state, with no inflation and no order dependence. A definer flip
(the user re-runs another definer) is an execution event; the closure
follows on the next query, and the worker's version check guards the
value in the meantime.

Semantics preserved from the originals:
- Only names present in ``graph.definitions`` enter the walk (builtins
  and out-of-notebook names drop out).
- ``callable_only=True`` mirrors ``_get_transitive_references_with_
  unbounded``: recursion continues only through functions/classes/
  lambdas (they do runtime global lookups); a plain variable is included
  but its own inputs are not (``model = get_peft_model(base)`` needs
  ``model``, not ``base``).
"""

from __future__ import annotations

from typing import Any


def _datum_refs(datum: Any) -> set[str]:
    return (datum.required_refs or set()) | (datum.unbounded_refs or set())


def _is_lambda(datum: Any) -> bool:
    return datum.kind == "variable" and "_lambda" in (
        datum.required_refs or set()
    )


def transitive_refs(
    graph: Any, refs: set[str], *, callable_only: bool
) -> set[str]:
    """All names reachable from ``refs`` through definition sites.

    Each name is expanded through its *effective* definer(s) — the
    last-executed one (03 §2). A name whose definers never ran is kept
    (it was referenced) but not expanded: it does not exist in the
    store, so there is nothing behind it to prepare. With
    ``callable_only`` the walk recurses only past function/class/lambda
    definitions; without it, past everything — the ``get_min_imports``
    behavior of following imports hidden in variable right-hand sides.
    """
    defined = graph.definitions.keys()
    processed: set[str] = set()
    queue: set[str] = set(refs) & defined

    while queue:
        name = queue.pop()
        if name in processed:
            continue
        processed.add(name)
        for cell_id in graph.effective_definers(name):
            cell = graph.cells.get(cell_id)
            if cell is None:
                continue
            for datum in cell.variable_data.get(name, []):
                if (
                    callable_only
                    and datum.kind not in ("function", "class")
                    and not _is_lambda(datum)
                ):
                    continue
                queue.update(
                    (_datum_refs(datum) - processed) & defined
                )
    return processed


def min_vars(graph: Any, cell_id: Any) -> set[str]:
    """``DirectedGraph.get_min_vars`` under the last-executed-definer rule."""
    cell = graph.cells[cell_id]
    required = transitive_refs(
        graph, set(cell.refs), callable_only=True
    )
    return required - set(cell.defs)


def min_imports(graph: Any, cell_id: Any) -> dict[str, Any]:
    """``DirectedGraph.get_min_imports`` under the last-executed-definer rule."""
    cell = graph.cells[cell_id]
    required = transitive_refs(
        graph, set(cell.refs), callable_only=False
    )
    return {
        name: imported
        for name, imported in graph.get_imports().items()
        if name in required
    }
