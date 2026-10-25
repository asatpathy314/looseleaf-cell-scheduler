"""Daemon behavior under Jupyter (imperative, multi-def) semantics."""

from looseleaf_dag.daemon import NotebookDagDaemon


def make(
    cells: dict[str, str],
    counts: dict[str, int | None] | None = None,
) -> NotebookDagDaemon:
    """Register ``cells``; by default every cell has executed, in
    notebook order (counts 1..n). Pass ``counts`` to model unexecuted
    or out-of-order cells (docs/design/03 §2 rule)."""
    daemon = NotebookDagDaemon()
    if counts is None:
        counts = {cid: i + 1 for i, cid in enumerate(cells)}
    errors = daemon.sync(
        cells,
        run_ids=list(cells.keys()),
        delete_ids=[],
        execution_counts=counts,
    )
    assert errors == {}
    return daemon


def test_basic_ref_closure():
    daemon = make(
        {
            "c1": "import torch\nmodel = torch.nn.Linear(2, 2)",
            "c2": "out = model(x)",
        }
    )
    deps = daemon.get_min_deps(["c2"])["c2"]
    assert "model" in deps["minVars"]
    ref_import_defs = {e["definition"] for e in deps["refImports"]}
    assert "torch" in ref_import_defs
    assert deps["defs"] == ["out"]


MULTI_DEF = {
    "c1": "import pandas as pd\ndata = pd.DataFrame()",
    "c2": "data = [1, 2, 3]",
    "c3": "n = len(data)",
}


def test_multi_def_expands_last_executed_definer():
    # ``data`` defined by two cells; only c1 pulls pandas. The closure
    # follows the definer that ran last — the value restore will read.
    d = make(MULTI_DEF, counts={"c1": 3, "c2": 7, "c3": None})
    deps = d.get_min_deps(["c3"])["c3"]
    assert deps["minVars"] == ["data"]
    assert deps["refImports"] == []  # c2's list needs no pandas
    # Flip: re-run c1 after c2 → pandas comes back.
    d.sync(MULTI_DEF, [], [], execution_counts={"c1": 8, "c2": 7, "c3": None})
    deps = d.get_min_deps(["c3"])["c3"]
    assert "pd" in {e["definition"] for e in deps["refImports"]}


def test_multi_def_is_registration_order_independent():
    # Same notebook and counts, both registration orders → same closure.
    counts = {"c1": 8, "c2": 7, "c3": None}
    results = []
    for order in (["c1", "c2", "c3"], ["c2", "c1", "c3"]):
        d = NotebookDagDaemon()
        d.sync(MULTI_DEF, run_ids=order, delete_ids=[], execution_counts=counts)
        deps = d.get_min_deps(["c3"])["c3"]
        results.append((deps["minVars"], sorted(e["definition"] for e in deps["refImports"])))
    assert results[0] == results[1] == (["data"], ["pd"])


def test_never_executed_definer_contributes_nothing():
    # The name is still a direct ref (kept in S_c; restore finds nothing
    # and skips), but nothing behind it is expanded.
    d = make(
        {"c1": "import pandas as pd\ndata = pd.DataFrame()", "c2": "n = len(data)"},
        counts={"c1": None, "c2": None},
    )
    deps = d.get_min_deps(["c2"])["c2"]
    assert deps["minVars"] == ["data"]
    assert deps["refImports"] == []


def test_no_execution_anywhere_yields_empty_closures():
    # Fresh notebook, nothing ran: direct refs only, no imports, no
    # transitive deps — there is nothing in the store to speculate on.
    d = make(
        {
            "c1": "import torch\nmodel = torch.nn.Linear(1, 1)",
            "c2": "def step():\n    return model(x)",
            "c3": "loss = step()",
        },
        counts={"c1": None, "c2": None, "c3": None},
    )
    deps = d.get_min_deps(["c3"])["c3"]
    assert deps["minVars"] == ["step"]          # direct ref kept
    assert deps["refImports"] == []             # nothing bound
    assert deps["effectiveImports"] == []       # routing has no evidence


def test_multi_def_variables_table():
    daemon = make(
        {
            "c1": "x = 1",
            "c2": "x = 2",
            "c3": "y = x",
        }
    )
    table = {v["name"]: v for v in daemon.get_variables()}
    assert sorted(table["x"]["declaredBy"]) == ["c1", "c2"]
    assert table["x"]["usedBy"] == ["c3"]
    assert table["x"]["isImport"] is False


def test_variables_table_marks_imports():
    daemon = make({"c1": "import torch", "c2": "y = torch.zeros(1)"})
    table = {v["name"]: v for v in daemon.get_variables()}
    assert table["torch"]["isImport"] is True
    assert table["y"]["isImport"] is False


def test_import_block_detection():
    daemon = make({"c1": "import os\nimport sys"})
    assert daemon.get_min_deps(["c1"])["c1"]["isImportBlock"] is True


def test_redefinition_replaces_registration():
    daemon = make({"c1": "import torch\nmodel = torch.nn.Linear(2, 2)"})
    daemon.sync(
        {"c1": "model = 42"}, run_ids=["c1"], delete_ids=[]
    )
    # torch import is gone from the graph now.
    daemon.sync(
        {"c1": "model = 42", "c2": "y = model"},
        run_ids=["c2"],
        delete_ids=[],
    )
    deps = daemon.get_min_deps(["c2"])["c2"]
    assert deps["refImports"] == []
    assert "model" in deps["minVars"]


def test_syntax_error_keeps_previous_registration():
    daemon = make({"c1": "import numpy as np\narr = np.zeros(3)"})
    errors = daemon.sync(
        {"c1": "import numpy as np\narr = np.zeros(3\n"},  # typing...
        run_ids=["c1"],
        delete_ids=[],
    )
    assert "c1" in errors
    daemon.sync(
        {"c1": "import numpy as np\narr = np.zeros(3\n", "c2": "s = arr.sum()"},
        run_ids=["c2"],
        delete_ids=[],
    )
    deps = daemon.get_min_deps(["c2"])["c2"]
    # Previous good registration still answers.
    assert "arr" in deps["minVars"]
    assert "np" in {e["definition"] for e in deps["refImports"]}


def test_delete_and_orphan_sweep():
    daemon = make({"c1": "x = 1", "c2": "y = x"})
    # c1 disappears from the notebook without an explicit delete.
    daemon.sync({"c2": "y = x"}, run_ids=[], delete_ids=[])
    deps = daemon.get_min_deps(["c2"])["c2"]
    assert deps["minVars"] == []  # x no longer defined anywhere
    assert daemon.get_min_deps(["c1"])["c1"]["defs"] == []


def test_magics_cell_flows_through():
    daemon = make(
        {
            "c1": "%matplotlib inline\nimport matplotlib.pyplot as plt",
            "c2": "plt.plot([1, 2])",
        }
    )
    deps = daemon.get_min_deps(["c2"])["c2"]
    assert "plt" in {e["definition"] for e in deps["refImports"]}


def test_effective_imports_for_gpu_classification():
    # Deferred import usage (inside a function def) must not classify;
    # calling it must.
    daemon = make(
        {
            "c1": "import torch",
            "c2": "def train():\n    return torch.zeros(3)",
            "c3": "result = train()",
        }
    )
    c2 = daemon.get_min_deps(["c2"])["c2"]
    assert "torch" not in {e["definition"] for e in c2["effectiveImports"]}
    c3 = daemon.get_min_deps(["c3"])["c3"]
    assert "torch" in {e["definition"] for e in c3["effectiveImports"]}


def test_min_deps_shape_matches_frontend_contract():
    daemon = make({"c1": "x = 1"})
    deps = daemon.get_min_deps(["c1", "missing"])
    for entry in deps.values():
        assert set(entry.keys()) == {
            "minVars",
            "minImports",
            "refImports",
            "effectiveImports",
            "defs",
            "isImportBlock",
        }
    import_entries = daemon.get_min_deps(["c1"])["c1"]["minImports"]
    for e in import_entries:
        assert {"module", "definition"} <= set(e.keys())


def test_cell_level_cycles_terminate():
    # Legal Jupyter idiom (fixpoint iteration): c1 and c2 reference
    # each other's defs — a cell-level cycle, no multi-def needed.
    daemon = make(
        {
            "c1": "b = a + 1",
            "c2": "a = b * 2",
            "c3": "result = a + b",
        }
    )
    deps = daemon.get_min_deps(["c3"])["c3"]
    assert set(deps["minVars"]) == {"a", "b"}


def test_multi_def_self_reference_cycle():
    # data = sorted(data): the cell both refs and defs the name, with
    # another definer upstream — the tightest multi-def "cycle". The
    # walk terminates, and follows the last-executed definer only.
    cells = {
        "c1": "import json\ndata = json.loads(raw)",
        "c2": "data = sorted(data)",
        "c3": "top = data[0]",
    }
    daemon = make(cells)  # ran in order: c2 (count 2) is last for `data`
    deps = daemon.get_min_deps(["c3"])["c3"]
    assert "data" in deps["minVars"]
    assert "json" not in {e["definition"] for e in deps["refImports"]}
    # If c1 re-ran last, json is needed again.
    daemon.sync(cells, [], [], execution_counts={"c1": 9})
    deps = daemon.get_min_deps(["c3"])["c3"]
    assert "json" in {e["definition"] for e in deps["refImports"]}


# ── Stage 0: executionCount plumbing ────────────────────────────────


def test_sync_accepts_execution_counts_and_updates_without_code_change():
    daemon = make({"c1": "x = 1", "c2": "y = x"}, counts={"c1": 3, "c2": None})
    g = daemon._graph
    assert g.cells["c1"].execution_count == 3
    assert g.cells["c2"].execution_count is None
    # A run changes counts with no code change: empty run_ids, counts only.
    daemon.sync(
        {"c1": "x = 1", "c2": "y = x"},
        run_ids=[],
        delete_ids=[],
        execution_counts={"c1": 3, "c2": 4},
    )
    assert g.cells["c2"].execution_count == 4
    # And a later re-run of c1 bumps it past c2.
    daemon.sync(
        {"c1": "x = 1", "c2": "y = x"},
        run_ids=[],
        delete_ids=[],
        execution_counts={"c1": 5},
    )
    assert g.cells["c1"].execution_count == 5
    assert g.cells["c2"].execution_count == 4  # untouched


def test_effective_definers_rule():
    daemon = make(
        {"a": "x = 1", "b": "x = 2", "c": "x = 3"},
        counts={"a": None, "b": 3, "c": 7},
    )
    g = daemon._graph
    assert g.effective_definers("x") == {"c"}
    # Only one ran → that one.
    daemon.sync(
        {"a": "x = 1", "b": "x = 2", "c": "x = 3"},
        run_ids=[], delete_ids=[],
        execution_counts={"a": None, "b": 3, "c": None},
    )
    assert g.effective_definers("x") == {"b"}
    # None ran → nothing.
    daemon.sync(
        {"a": "x = 1", "b": "x = 2", "c": "x = 3"},
        run_ids=[], delete_ids=[],
        execution_counts={"a": None, "b": None, "c": None},
    )
    assert g.effective_definers("x") == set()
    # Single definer: with count → itself; without → nothing.
    d2 = make({"only": "y = 1"}, counts={"only": 1})
    assert d2._graph.effective_definers("y") == {"only"}
    d3 = make({"only": "y = 1"}, counts={"only": None})
    assert d3._graph.effective_definers("y") == set()
    # Unknown name.
    assert d3._graph.effective_definers("nope") == set()


# ── Stage 3: import bindings under multi-def (04 §2) ────────────────


def test_import_alias_rebound_picks_last_executed():
    cells = {
        "c1": "import numpy as np",
        "c2": "import numpy.ma as np",
        "c3": "arr = np.zeros(3)",
    }
    d = make(cells, counts={"c1": 2, "c2": 5, "c3": None})
    ri = {e["definition"]: e["module"] for e in d.get_min_deps(["c3"])["c3"]["refImports"]}
    assert ri == {"np": "numpy.ma"}
    # Re-run c1 later → numpy again.
    d.sync(cells, [], [], execution_counts={"c1": 6})
    ri = {e["definition"]: e["module"] for e in d.get_min_deps(["c3"])["c3"]["refImports"]}
    assert ri == {"np": "numpy"}


def test_import_shadowed_by_variable_follows_last_executed():
    cells = {
        "c1": "import numpy as np",
        "c2": "np = 'hello'",
        "c3": "y = np",
    }
    # Variable definer ran last → the import is not the effective
    # binding; refImports carries nothing for np (restore will bring the
    # string from the store).
    d = make(cells, counts={"c1": 1, "c2": 2, "c3": None})
    assert d.get_min_deps(["c3"])["c3"]["refImports"] == []
    assert "np" in d.get_min_deps(["c3"])["c3"]["minVars"]
    # Import re-run last → binding replayed.
    d.sync(cells, [], [], execution_counts={"c1": 3})
    ri = {e["definition"]: e["module"] for e in d.get_min_deps(["c3"])["c3"]["refImports"]}
    assert ri == {"np": "numpy"}


def test_duplicate_import_dedups():
    d = make({"c1": "import torch", "c2": "import torch", "c3": "t = torch.zeros(1)"})
    ri = [e["definition"] for e in d.get_min_deps(["c3"])["c3"]["refImports"]]
    assert ri == ["torch"]


def test_never_executed_import_is_not_bound():
    d = make({"c1": "import torch", "c2": "t = torch.zeros(1)"}, counts={"c1": None, "c2": None})
    assert d.get_min_deps(["c2"])["c2"]["refImports"] == []
    assert d._graph.get_imports() == {}
    # Per-cell view is unaffected by execution (origin cell semantics).
    assert list(d._graph.get_imports("c1")) == ["torch"]
