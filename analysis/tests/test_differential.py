"""Differential harness: vendored analysis vs marimo-backed reference.

The vendored visitor must produce the same defs/refs/imports facts as
marimo's original on non-underscore code (the vendoring changed only
the import header plus ``ignore_local=True``). marimo is only present
via conftest's sys.path insertion; skip cleanly when absent.

Known intentional difference, asserted separately: leading-underscore
names — marimo mangles them cell-local, we treat them as globals.
"""

import pytest

from looseleaf_dag._ast import compile_cell as ours_compile

marimo_compile = None
try:
    from marimo._ast.compiler import compile_cell as marimo_compile
except Exception:
    pass

requires_marimo = pytest.mark.skipif(
    marimo_compile is None, reason="marimo reference not on sys.path"
)

CORPUS = [
    "import torch\nmodel = torch.nn.Linear(2, 2)",
    "from transformers import AutoModel\nm = AutoModel.from_pretrained('x')",
    "def f(a, b=default):\n    return helper(a) + b",
    "class Trainer(Base):\n    lr = LR\n    def step(self):\n        return opt(self.lr)",
    "result = [g(x) for x in items if pred(x)]",
    "squares = {k: v**2 for k, v in mapping.items()}",
    "fn = lambda x: x + offset",
    "(y := compute(x))",
    "with open(path) as f:\n    content = f.read()",
    "try:\n    out = risky()\nexcept ValueError as e:\n    out = fallback(e)",
    "async def fetch():\n    return await client.get(url)",
    "for i, (a, b) in enumerate(pairs):\n    total += a * b",
    "match point:\n    case (0, y):\n        r = y\n    case _:\n        r = 0",
    "@decorator(arg)\ndef wrapped():\n    return inner()",
    "global_config['key'] = value\nprint(global_config)",
    "x, *rest = seq\nfirst = x",
    "import numpy as np\nimport pandas as pd\narr = np.zeros(3)",
    "del temporary\nkeep = other",
]


@requires_marimo
@pytest.mark.parametrize("code", CORPUS)
def test_per_cell_facts_match_marimo(code):
    ours = ours_compile(code, cell_id="c1")
    theirs = marimo_compile(code, cell_id="c1")
    assert ours.defs == set(theirs.defs), code
    assert ours.refs == set(theirs.refs), code
    ours_imports = {
        (i.module, i.definition, i.imported_symbol) for i in ours.imports
    }
    theirs_imports = {
        (i.module, i.definition, i.imported_symbol) for i in theirs.imports
    }
    assert ours_imports == theirs_imports, code
    # variable kinds drive effective-import classification
    ours_kinds = {
        name: [d.kind for d in data]
        for name, data in ours.variable_data.items()
    }
    theirs_kinds = {
        name: [d.kind for d in data]
        for name, data in theirs.variable_data.items()
    }
    assert ours_kinds == theirs_kinds, code


@requires_marimo
def test_underscore_divergence_is_intentional():
    code = "_embs = embed(docs)"
    ours = ours_compile(code, cell_id="c1")
    theirs = marimo_compile(code, cell_id="c1")
    assert ours.defs == {"_embs"}  # plain global (Jupyter semantics)
    assert "_embs" not in theirs.defs  # marimo mangles it cell-local


def test_underscore_cross_cell_dep_resolves():
    # The lksy blind spot from LOOSELEAF.md: vectordb built from _embs
    # used to lose the langchain closure. With ignore_local=True the
    # dep chain is visible.
    from looseleaf_dag.daemon import NotebookDagDaemon

    daemon = NotebookDagDaemon()
    daemon.sync(
        {
            "c1": "import langchain\n_embs = langchain.embed(docs)",
            "c2": "vectordb = {'embeddings': _embs}",
            "c3": "hits = vectordb['embeddings']",
        },
        run_ids=["c1", "c2", "c3"],
        delete_ids=[],
        execution_counts={"c1": 1, "c2": 2, "c3": None},
    )
    deps = daemon.get_min_deps(["c3"])["c3"]
    assert "vectordb" in deps["minVars"]
    assert "langchain" in {e["definition"] for e in deps["refImports"]}
