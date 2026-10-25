"""In-process cell executor with Jupyter-shaped output.

Port of the GPU worker's ``gpu_exec.py`` (LooseLeaf,
``marimo/_server/serverless/gpu_exec.py``) with the output side
Jupyter-ized: instead of marimo's ``_mime_`` protocol the last
expression is formatted as a **mimebundle** (``text/plain`` always,
``text/html`` / ``image/png`` / ``_repr_mimebundle_`` when offered),
which is what an ``execute_result`` iopub message carries.

Preserved from gpu_exec:

- last-expression split: cells ending in an expression (and not ``;``)
  compile as exec-body + eval-tail, so ``df.head()`` displays;
- ``PyCF_ALLOW_TOP_LEVEL_AWAIT`` with a throwaway event loop when the
  compiled code turns out to be a coroutine;
- stdout/stderr swapped for queue-pushing writers during execution so
  output streams while the cell runs;
- namespace built on a ``ModuleType("__main__")`` so cell-defined
  functions get ``__module__ == "__main__"`` (cloudpickle fast path —
  see ``gpu_worker._new_cell_namespace``).

Not yet here (worker Jupyter-ization backlog, PORTING.md): IPython
shell semantics — magics, ``display()``, ``_``/``__`` history,
``sys.displayhook``. This executor is exec-parity with today's GPU
worker.
"""

from __future__ import annotations

import ast
import asyncio
import base64
import inspect
import sys
import traceback
from dataclasses import dataclass, field
from types import ModuleType
from typing import Any, Callable, Optional

PyCF_ALLOW_TOP_LEVEL_AWAIT = getattr(ast, "PyCF_ALLOW_TOP_LEVEL_AWAIT", 0x2000)

StreamCallback = Callable[[str, str], None]  # (name, text)


@dataclass
class CellResult:
    ok: bool
    # Mimebundle for the last expression; None when the cell ended in a
    # statement (Jupyter emits no execute_result then).
    data: Optional[dict[str, Any]] = None
    ename: Optional[str] = None
    evalue: Optional[str] = None
    traceback: list[str] = field(default_factory=list)


def compile_cell(code: str) -> tuple[Any, Any]:
    """Compile to (body_code, last_expr_code); either may be None."""
    tree = ast.parse(code)
    if not tree.body:
        return None, None

    last = tree.body[-1]
    split = isinstance(last, ast.Expr) and not code.rstrip().endswith(";")

    flags = PyCF_ALLOW_TOP_LEVEL_AWAIT
    if split:
        body = ast.Module(body=tree.body[:-1], type_ignores=[])
        body_code = (
            compile(body, "<cell>", "exec", flags=flags)
            if body.body
            else None
        )
        expr = ast.Expression(body=last.value)
        return body_code, compile(expr, "<cell>", "eval", flags=flags)
    return compile(tree, "<cell>", "exec", flags=flags), None


def format_mimebundle(obj: Any) -> Optional[dict[str, Any]]:
    """Best-effort Jupyter display formatting without IPython."""
    if obj is None:
        return None

    data: dict[str, Any] = {}
    bundle = getattr(obj, "_repr_mimebundle_", None)
    if callable(bundle):
        try:
            result = bundle()
            if isinstance(result, tuple):
                result = result[0]
            if isinstance(result, dict):
                data.update(result)
        except Exception:
            pass

    for method, mime, is_binary in (
        ("_repr_html_", "text/html", False),
        ("_repr_svg_", "image/svg+xml", False),
        ("_repr_png_", "image/png", True),
        ("_repr_jpeg_", "image/jpeg", True),
        ("_repr_markdown_", "text/markdown", False),
        ("_repr_latex_", "text/latex", False),
        ("_repr_json_", "application/json", False),
    ):
        if mime in data:
            continue
        fn = getattr(obj, method, None)
        if not callable(fn):
            continue
        try:
            value = fn()
        except Exception:
            continue
        if value is None:
            continue
        if is_binary and isinstance(value, bytes):
            value = base64.b64encode(value).decode("ascii")
        data[mime] = value

    data.setdefault("text/plain", repr(obj))
    return data


class _StreamWriter:
    """File-like that forwards writes to the stream callback."""

    def __init__(self, name: str, callback: StreamCallback) -> None:
        self._name = name
        self._callback = callback
        self.encoding = "utf-8"
        self.errors = "replace"

    def write(self, text: str) -> int:
        if text:
            self._callback(self._name, str(text))
        return len(text)

    def flush(self) -> None:
        pass

    def writable(self) -> bool:
        return True

    def readable(self) -> bool:
        return False

    def seekable(self) -> bool:
        return False

    def isatty(self) -> bool:
        return False


def _new_namespace(session_id: str) -> dict[str, Any]:
    module = ModuleType("__main__")
    module.__dict__["__builtins__"] = __builtins__
    module.__dict__["__ll_session__"] = session_id
    return module.__dict__


def _run_maybe_async(code: Any, ns: dict[str, Any], mode: str) -> Any:
    fn = eval if mode == "eval" else exec
    result = fn(code, ns)
    if inspect.iscoroutine(result):
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(result)
        finally:
            loop.close()
    return result


class DevExecutor:
    """Per-session namespaces, serialized execution per session.

    Mirrors the warm-worker model: a session's namespace persists
    across cells (state survives like on a keep-alive GPU worker), and
    each session executes at most one cell at a time (the worker's
    per-session asyncio lock).
    """

    def __init__(self) -> None:
        self._namespaces: dict[str, dict[str, Any]] = {}

    def reset_session(self, session_id: str) -> None:
        self._namespaces.pop(session_id, None)

    def execute(
        self,
        session_id: str,
        code: str,
        on_stream: StreamCallback,
    ) -> CellResult:
        ns = self._namespaces.setdefault(
            session_id, _new_namespace(session_id)
        )
        try:
            body_code, expr_code = compile_cell(code)
        except SyntaxError:
            return CellResult(
                ok=False,
                ename="SyntaxError",
                evalue=str(sys.exc_info()[1]),
                traceback=traceback.format_exc().splitlines(),
            )

        old_out, old_err = sys.stdout, sys.stderr
        sys.stdout = _StreamWriter("stdout", on_stream)  # type: ignore[assignment]
        sys.stderr = _StreamWriter("stderr", on_stream)  # type: ignore[assignment]
        try:
            if body_code is not None:
                _run_maybe_async(body_code, ns, "exec")
            value = (
                _run_maybe_async(expr_code, ns, "eval")
                if expr_code is not None
                else None
            )
            return CellResult(ok=True, data=format_mimebundle(value))
        except Exception as exc:
            return CellResult(
                ok=False,
                ename=type(exc).__name__,
                evalue=str(exc),
                traceback=traceback.format_exc().splitlines(),
            )
        finally:
            sys.stdout, sys.stderr = old_out, old_err
