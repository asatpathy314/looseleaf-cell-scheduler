from looseleaf_jupyter_server.executor import DevExecutor, format_mimebundle


def collect():
    events = []

    def cb(name, text):
        events.append((name, text))

    return events, cb


def test_last_expression_result():
    ex = DevExecutor()
    events, cb = collect()
    result = ex.execute("s1", "x = 20\nx + 22", cb)
    assert result.ok
    assert result.data["text/plain"] == "42"


def test_statement_cell_has_no_result():
    ex = DevExecutor()
    events, cb = collect()
    result = ex.execute("s1", "x = 1", cb)
    assert result.ok
    assert result.data is None


def test_semicolon_suppresses_result():
    ex = DevExecutor()
    events, cb = collect()
    result = ex.execute("s1", "1 + 1;", cb)
    assert result.ok
    assert result.data is None


def test_stdout_streams():
    ex = DevExecutor()
    events, cb = collect()
    ex.execute("s1", "print('hello')\nprint('world')", cb)
    stdout = "".join(t for n, t in events if n == "stdout")
    assert "hello" in stdout and "world" in stdout


def test_state_persists_across_cells_like_warm_worker():
    ex = DevExecutor()
    _, cb = collect()
    ex.execute("s1", "acc = []", cb)
    ex.execute("s1", "acc.append(1)", cb)
    result = ex.execute("s1", "len(acc)", cb)
    assert result.data["text/plain"] == "1"


def test_sessions_are_isolated():
    ex = DevExecutor()
    _, cb = collect()
    ex.execute("s1", "secret = 42", cb)
    result = ex.execute("s2", "'secret' in dir()", cb)
    assert result.data["text/plain"] == "False"


def test_error_shape():
    ex = DevExecutor()
    _, cb = collect()
    result = ex.execute("s1", "1 / 0", cb)
    assert not result.ok
    assert result.ename == "ZeroDivisionError"
    assert any("ZeroDivisionError" in line for line in result.traceback)


def test_top_level_await():
    ex = DevExecutor()
    _, cb = collect()
    result = ex.execute(
        "s1", "import asyncio\nawait asyncio.sleep(0)\n'done'", cb
    )
    assert result.ok
    assert result.data["text/plain"] == "'done'"


def test_html_repr_in_mimebundle():
    class Widget:
        def _repr_html_(self):
            return "<b>hi</b>"

        def __repr__(self):
            return "Widget()"

    bundle = format_mimebundle(Widget())
    assert bundle["text/html"] == "<b>hi</b>"
    assert bundle["text/plain"] == "Widget()"


def test_png_repr_is_base64():
    class Img:
        def _repr_png_(self):
            return b"\x89PNG..."

    bundle = format_mimebundle(Img())
    import base64

    assert base64.b64decode(bundle["image/png"]).startswith(b"\x89PNG")


def test_cell_namespace_is_main_module():
    ex = DevExecutor()
    _, cb = collect()
    result = ex.execute("s1", "def f():\n    pass\nf.__module__", cb)
    assert result.data["text/plain"] == "'__main__'"
