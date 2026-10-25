import os
import sys
from pathlib import Path

# The marimo fork (LooseLeaf) provides the AST visitor and graph.
# Point LOOSELEAF_REPO at a checkout; defaults to the sibling directory.
_REPO = Path(
    os.environ.get(
        "LOOSELEAF_REPO",
        Path(__file__).resolve().parents[3] / "looseleaf",
    )
)
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

os.environ.setdefault("MARIMO_DAG_ONLY", "1")
