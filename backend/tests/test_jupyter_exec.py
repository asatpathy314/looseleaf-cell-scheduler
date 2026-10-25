"""IPython executor (Stage C/D): the Jupyter contract into a Sink.

Runs on the IPython in the test venv (ipython==8.39.0, the package-pool
version). Skips if IPython is absent.
"""
from __future__ import annotations

import base64

import pytest

pytest.importorskip("IPython")

from looseleaf_backend.jupyter_exec import (
    IPythonExecutor,
    Sink,
    is_reserved_name,
    make_executor,
    new_main_namespace,
)


def _run(ex, code):
    sink = Sink()
    outcome = ex.run(code, sink)
    return outcome, sink.events


@pytest.fixture()
def ex():
    return IPythonExecutor(new_main_namespace())


def test_make_executor_returns_ipython():
    assert isinstance(make_executor(), IPythonExecutor)


def test_last_expr_result(ex):
    out, ev = _run(ex, "a = 21\na * 2")
    assert out.ok
    (kind, data), = [e for e in ev if e[0] == "execute_result"]
    assert data["data"]["text/plain"] == "42"
    assert data["execution_count"] == out.execution_count


def test_semicolon_suppresses(ex):
    out, ev = _run(ex, "1 + 1;")
    assert out.ok and not any(k == "execute_result" for k, _ in ev)


def test_print_streams(ex):
    out, ev = _run(ex, "print('hi', 5)")
    text = "".join(d["text"] for k, d in ev if k == "stream" and d["name"] == "stdout")
    assert text == "hi 5\n"


def test_runtime_error(ex):
    out, ev = _run(ex, "1/0")
    assert not out.ok and out.ename == "ZeroDivisionError"
    (k, d), = [e for e in ev if e[0] == "error"]
    assert d["ename"] == "ZeroDivisionError" and "division by zero" in d["evalue"]
    assert not any(k == "stream" for k, _ in ev)  # traceback not on stdout


def test_syntax_error_is_an_error_event(ex):
    out, ev = _run(ex, "def bad(:\n  pass")
    assert not out.ok
    assert any(k == "error" for k, _ in ev)


def test_display_data(ex):
    out, ev = _run(ex, "from IPython.display import HTML, display\ndisplay(HTML('<b>x</b>'))")
    (k, d), = [e for e in ev if e[0] == "display_data"]
    assert d["data"]["text/html"] == "<b>x</b>"


def test_execution_count_increments(ex):
    o1, _ = _run(ex, "1")
    o2, _ = _run(ex, "2")
    assert o2.execution_count == o1.execution_count + 1


def test_user_ns_identity_and_persistence():
    ns = new_main_namespace()
    ex = IPythonExecutor(ns)
    assert ex.user_ns is ns
    _run(ex, "kept = 7")
    assert ns["kept"] == 7
    out, ev = _run(ex, "kept + 1")
    assert [d["data"]["text/plain"] for k, d in ev if k == "execute_result"] == ["8"]


def test_reserved_keys_present_but_filtered(ex):
    _run(ex, "myvar = 1")
    # IPython injects In/Out/_/get_ipython/... — they must be reserved so
    # checkpoint save never pickles them.
    assert "In" in ex.user_ns and is_reserved_name("In")
    assert "get_ipython" in ex.user_ns and is_reserved_name("get_ipython")
    assert not is_reserved_name("myvar")


def test_time_magic(ex):
    out, ev = _run(ex, "%time y = sum(range(1000))")
    assert out.ok and ex.user_ns["y"] == 499500


def test_completion_sees_namespace(ex):
    _run(ex, "looseleaf_var = 123")
    matches, start, end = ex.complete("looseleaf_va", 12)
    assert "looseleaf_var" in matches


def test_inspect_returns_docstring(ex):
    _run(ex, "import json")
    data = ex.inspect("json.dumps", 9)
    assert data is not None and "text/plain" in data
    assert "dumps" in data["text/plain"]


def test_inspect_unknown_is_none(ex):
    assert ex.inspect("no_such_name_xyz", 5) is None


def test_matplotlib_inline_produces_png(ex):
    png = pytest.importorskip("matplotlib")
    out, ev = _run(ex, "%matplotlib inline")
    assert out.ok  # enable_gui no-op must not raise
    out, ev = _run(
        ex,
        "import matplotlib.pyplot as plt\nplt.plot([1,2,3])\nplt.show()",
    )
    pngs = [d for k, d in ev if k in ("display_data", "execute_result")
            and "image/png" in d.get("data", {})]
    assert pngs, "expected an image/png display"
    # base64-encoded (encode_bundle)
    base64.b64decode(pngs[0]["data"]["image/png"])
