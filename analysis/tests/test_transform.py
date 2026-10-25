import ast

from looseleaf_dag.transform import _fallback_transform, transform_cell_source


def test_plain_python_untouched():
    code = "x = 1\ny = x + 2"
    result = transform_cell_source(code)
    assert result.code == code
    assert result.transformer == "none"


def test_line_magic_stripped():
    result = transform_cell_source("%matplotlib inline\nimport numpy as np")
    tree = ast.parse(result.code)
    names = {
        n.names[0].name for n in ast.walk(tree) if isinstance(n, ast.Import)
    }
    assert "numpy" in names


def test_shell_assignment_keeps_def():
    result = _fallback_transform("files = !ls -la\nprint(files)")
    tree = ast.parse(result.code)
    targets = {
        t.id
        for n in ast.walk(tree)
        if isinstance(n, ast.Assign)
        for t in n.targets
        if isinstance(t, ast.Name)
    }
    assert "files" in targets


def test_bare_shell_stripped():
    result = _fallback_transform("!pip install torch\nimport torch")
    tree = ast.parse(result.code)
    assert "torch" in result.code
    assert not any("pip" in line for line in result.code.split("\n") if line)
    assert tree is not None


def test_opaque_cell_magic():
    result = _fallback_transform("%%bash\necho hello")
    assert result.is_opaque
    ast.parse(result.code)


def test_python_cell_magic_body_analyzed():
    result = _fallback_transform("%%time\nmodel = train()")
    tree = ast.parse(result.code)
    assert not result.is_opaque
    targets = {
        t.id
        for n in ast.walk(tree)
        if isinstance(n, ast.Assign)
        for t in n.targets
        if isinstance(t, ast.Name)
    }
    assert "model" in targets


def test_help_suffix_stripped():
    result = _fallback_transform("torch.nn.Linear?")
    ast.parse(result.code)
