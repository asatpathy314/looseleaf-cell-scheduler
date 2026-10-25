"""Routing evidence (effective import set) — docs/design/04 §1.

The three real-world failures A5/A6/A7 (docs/design/02) and the shapes
around them. ``eff`` returns the bound names in the effective import
set; module names are asserted where the binding is an alias.
"""

from looseleaf_dag.daemon import NotebookDagDaemon


def make(cells, counts=None):
    d = NotebookDagDaemon()
    if counts is None:
        counts = {cid: i + 1 for i, cid in enumerate(cells)}
    assert d.sync(cells, list(cells), [], execution_counts=counts) == {}
    return d


def eff(cells, target, counts=None):
    d = make(cells, counts)
    r = d.get_min_deps([target])[target]
    return {e["definition"]: e["module"] for e in r["effectiveImports"]}


# ── A7: body-internal import + same-cell top-level call ───────────────


def test_a7_factory_function_body_import_same_cell_call():
    ei = eff({
        "c0": (
            "def _make_model_cls():\n"
            "    from torch import nn\n"
            "    class Model(nn.Module):\n"
            "        def __init__(self):\n"
            "            import timm\n"
            "    return Model\n"
            "Model = _make_model_cls()\n"
            "model = Model().to('cuda')"
        ),
    }, "c0")
    assert ei.get("nn") == "torch"
    assert ei.get("timm") == "timm"


def test_body_import_called_from_another_cell():
    # Q3 shape: import lives in the body, call happens downstream.
    ei = eff({
        "c0": "def mk():\n    import torch\n    return torch.zeros(1)",
        "c1": "m = mk()",
    }, "c1")
    assert ei.get("torch") == "torch"


def test_body_import_not_counted_when_only_defined():
    ei = eff({"c0": "def mk():\n    import torch\n    return torch.zeros(1)"}, "c0")
    assert "torch" not in ei


# ── A5: called function whose body uses GPU-valued globals ────────────


A5 = {
    "c0": (
        "import torch\n"
        "from transformers import AutoTokenizer, AutoModel\n"
        "tokenizer_1 = AutoTokenizer.from_pretrained('x')\n"
        "embed_model = AutoModel.from_pretrained('x').cuda()"
    ),
    "c1": (
        "def generate_embeddings(texts):\n"
        "    inputs = tokenizer_1(texts).to('cuda:0')\n"
        "    return embed_model(**inputs)"
    ),
    "c2": "result = generate_embeddings(some_texts)",
}


def test_a5_calling_cell_traces_body_variables_to_their_imports():
    ei = eff(A5, "c2")
    assert ei.get("AutoTokenizer") == "transformers"
    assert ei.get("AutoModel") == "transformers"
    # `torch` is imported in c0 but never *named* on the chain
    # (`.cuda()` is a method call) — correctly not evidence; transformers
    # is what routes this cell to the GPU.
    assert "torch" not in ei


def test_a5_def_only_cell_has_no_evidence():
    # Defining the function executes nothing GPU-related.
    assert eff(A5, "c1") == {}


# ── A6: callable hidden inside a plain variable's value ───────────────


A6 = {
    "c0": (
        "import torch\n"
        "from langchain import HuggingFaceEmbeddings\n"
        "embeddings = HuggingFaceEmbeddings(model_kwargs={'device': 'cuda'})"
    ),
    "c1": (
        "from types import SimpleNamespace\n"
        "def qa_run(q):\n"
        "    return embeddings.embed_query(q)\n"
        "qa = SimpleNamespace(run=qa_run)"
    ),
    "c2": "qa.run('question')",
}


def test_a6_follows_variable_rhs_into_function_into_globals():
    ei = eff(A6, "c2")
    assert ei.get("HuggingFaceEmbeddings") == "langchain"
    # SimpleNamespace is on the chain too (qa's RHS) — harmless.
    assert ei.get("SimpleNamespace") == "types"


def test_a6_defining_cell_sees_embeddings_chain():
    # c1 constructs qa at top level → qa_run → embeddings → langchain.
    ei = eff(A6, "c1")
    assert ei.get("HuggingFaceEmbeddings") == "langchain"


# ── Regressions / edges ───────────────────────────────────────────────


def test_import_only_cell_is_no_evidence():
    assert eff({"c0": "import torch\nimport pandas as pd"}, "c0") == {}


def test_used_own_import_counts():
    ei = eff({"c0": "import torch\nx = torch.zeros(1)"}, "c0")
    assert ei.get("torch") == "torch"


def test_deferred_vs_called_upstream_function():
    cells = {
        "c1": "import torch",
        "c2": "def train():\n    return torch.zeros(3)",
        "c3": "result = train()",
    }
    assert "torch" not in eff(cells, "c2")
    assert eff(cells, "c3").get("torch") == "torch"


def test_class_with_method_body_import_instantiated():
    ei = eff({
        "c0": (
            "class Model:\n"
            "    def __init__(self):\n"
            "        import torch\n"
            "        self.w = torch.zeros(1)\n"
            "m = Model()"
        ),
    }, "c0")
    assert ei.get("torch") == "torch"


def test_class_defined_but_not_instantiated_still_counts_class_body_only():
    # Class body executes at definition; method bodies do not — but by
    # 04 §1.2 all method bodies attach to the class and count once the
    # class is *executed* (defined at top level counts as executed for
    # the class body). We follow the class only when it's referenced by
    # an executed statement; a bare `class` with no reference is a def.
    ei = eff({"c0": "class K:\n    def run(self):\n        import torch"}, "c0")
    assert "torch" not in ei


def test_same_cell_multiple_assignment_unions():
    ei = eff({"c0": "import torch\nx = 1\nx = torch.zeros(3)\ny = x"}, "c0")
    assert ei.get("torch") == "torch"


def test_branch_assignment_unions():
    ei = eff({
        "c0": "import torch\nimport numpy as np",
        "c1": "if flag:\n    x = torch.zeros(3)\nelse:\n    x = np.zeros(3)",
        "c2": "y = x + 1",
    }, "c2")
    assert ei.get("torch") == "torch"
    assert ei.get("np") == "numpy"


def test_call_argument_traced_to_gpu_package():
    # `f(x)` where f's body has no clue but the argument's chain does.
    ei = eff({
        "c0": "import torch\nsome_tensor = torch.zeros(3)",
        "c1": "def f(x):\n    return x.to('cuda')",
        "c2": "out = f(some_tensor)",
    }, "c2")
    assert ei.get("torch") == "torch"


# ── Execution-order rule (03 §2) applied to routing ───────────────────


def test_never_executed_upstream_definer_is_not_followed():
    cells = {
        "c0": "import torch\nx = torch.zeros(1)",
        "c1": "y = x + 1",
    }
    # c0 never ran → x does not exist → nothing to follow.
    assert eff(cells, "c1", counts={"c0": None, "c1": None}) == {}
    # c0 ran → followed.
    assert eff(cells, "c1", counts={"c0": 1, "c1": None}).get("torch") == "torch"


def test_last_executed_definer_wins_for_routing():
    cells = {
        "a": "import torch\nx = torch.zeros(1)",
        "b": "x = [1, 2, 3]",
        "c": "y = x",
    }
    assert "torch" not in eff(cells, "c", counts={"a": 1, "b": 2, "c": None})
    assert eff(cells, "c", counts={"a": 3, "b": 2, "c": None}).get("torch") == "torch"


def test_target_cell_is_origin_regardless_of_its_own_count():
    ei = eff({"c0": "import torch\nx = torch.zeros(1)"}, "c0", counts={"c0": None})
    assert ei.get("torch") == "torch"
