"""Cell executor + output sink shared by the GPU and CPU workers.

Emits the Jupyter-facing SSE contract (mirrors ``looseleaf_jupyter_server
.protocol``):

    status          {"state": "busy"}
    stream          {"name": "stdout"|"stderr", "text": str}
    execute_result  {"execution_count": int, "data": mimebundle, "metadata": {}}
    display_data    {"data": mimebundle, "metadata": {}, "transient": {...}}
    clear_output    {"wait": bool}
    error           {"ename": str, "evalue": str, "traceback": [str]}
    done            {"status": "ok"|"error", "execution_count": int}

Stage A of the backend port ships a *plain-exec* ``Executor`` (last-expr
split, ``;`` suppression, mimebundle from ``_repr_*_`` probes) so the
worker plumbing can be wired and tested without IPython. Stage C replaces
the executor's internals with an IPython ``InteractiveShell`` (magics,
``display()``, ``_``/``Out``, rich tracebacks) behind the **same** API:
``make_executor(user_ns)`` / ``executor.run(code, sink)``. Both workers
call only that.

The namespace contract: ``executor.user_ns`` IS the dict the checkpoint
layer restores into and saves from. Keys in ``RESERVED_NS_KEYS`` are
executor bookkeeping and must never be treated as user defs.
"""
from __future__ import annotations

import ast
import asyncio
import base64
import inspect
import json
import queue
import sys
import traceback
from dataclasses import dataclass, field
from types import ModuleType
from typing import Any, Callable, Optional, Protocol

# Names an executor may place into user_ns that are not user state.
# (IPython's InteractiveShell adds In/Out/_/__/___/_i*/_oh/get_ipython/
# exit/quit/open; the plain executor adds only the dunder trio.)
RESERVED_NS_KEYS: frozenset[str] = frozenset({
    "__builtin__", "__builtins__", "__name__", "__doc__", "__package__",
    "__loader__", "__spec__", "__ll_session__",
    "In", "Out", "_", "__", "___", "_dh", "_ih", "_oh", "_i", "_ii", "_iii",
    "exit", "quit", "get_ipython", "open",
})


def is_reserved_name(name: str) -> bool:
    return name in RESERVED_NS_KEYS or (name.startswith("_i") and name[2:].isdigit()) \
        or (name.startswith("_") and name[1:].isdigit())


def user_defs(user_ns: dict[str, Any], candidates: list[str]) -> list[str]:
    """Filter ``candidates`` to real user-level names present in ``user_ns``."""
    return [n for n in candidates if n in user_ns and not is_reserved_name(n)]


# ── Sink: where events go ────────────────────────────────────────────


Event = dict[str, Any]


class Sink:
    """Collects the events of one cell run, in order.

    ``emit`` is the single write point; a worker passes a callback that
    forwards to its per-run ``queue.Queue`` so the /run SSE generator can
    stream while the cell is still executing.
    """

    def __init__(self, emit: Optional[Callable[[str, Event], None]] = None) -> None:
        self._emit = emit
        self.events: list[tuple[str, Event]] = []
        self.had_error = False

    def _push(self, kind: str, data: Event) -> None:
        self.events.append((kind, data))
        if self._emit is not None:
            self._emit(kind, data)

    def stream(self, name: str, text: str) -> None:
        if text:
            self._push("stream", {"name": name, "text": text})

    def execute_result(self, data: dict[str, Any], metadata: dict[str, Any], count: int) -> None:
        self._push("execute_result", {
            "execution_count": count, "data": encode_bundle(data), "metadata": metadata or {},
        })

    def display_data(self, data: dict[str, Any], metadata: Optional[dict[str, Any]] = None,
                     transient: Optional[dict[str, Any]] = None, update: bool = False) -> None:
        ev: Event = {"data": encode_bundle(data), "metadata": metadata or {}}
        if transient:
            ev["transient"] = transient
        self._push("update_display_data" if update else "display_data", ev)

    def clear_output(self, wait: bool = False) -> None:
        self._push("clear_output", {"wait": bool(wait)})

    def error(self, ename: str, evalue: str, tb: list[str]) -> None:
        self.had_error = True
        self._push("error", {"ename": ename, "evalue": evalue, "traceback": list(tb)})


_BINARY_MIMES = {"image/png", "image/jpeg", "application/pdf"}


def encode_bundle(data: dict[str, Any]) -> dict[str, Any]:
    """Base64 binary MIME payloads (ipykernel's encode_images equivalent)."""
    out: dict[str, Any] = {}
    for mime, value in (data or {}).items():
        if mime in _BINARY_MIMES and isinstance(value, (bytes, bytearray, memoryview)):
            out[mime] = base64.b64encode(bytes(value)).decode("ascii")
        else:
            out[mime] = value
    return out


def sse_line(kind: str, data: Event) -> str:
    """One SSE frame in the server contract."""
    return f"event: {kind}\ndata: {json.dumps(data, default=str)}\n\n"


def not_persisted_message(not_persisted: dict[str, str]) -> str:
    """User-facing warning for names whose state did not commit (06 §5).

    Emitted as a stderr stream event by the DEFINING cell — the failure
    surfaces where it happened, with the reason, instead of as a NameError
    on whichever worker needs the name next. ``done`` stays ok: execution
    succeeded; ``done.not_persisted`` carries the same map for frontends.
    """
    lines = "".join(f"  - {n}: {r}\n" for n, r in sorted(not_persisted.items()))
    return (
        "UnpicklableState: some of this cell's state could not be saved:\n"
        + lines
        + "These names stay usable on this worker only; a cell that needs "
        "them on another worker (or after a restart) will fail with this "
        "reason.\n"
    )


# ── Streams: capture stdout/stderr into the sink ─────────────────────


class SinkStream:
    """File-like that forwards writes to sink.stream(name, ...).

    Plain object with attribute assignment allowed (IPython 9's run_cell
    monkey-patches ``.write`` on whatever sys.stdout is; __slots__ would
    break that). Also exposes the duck-typed surface libraries probe.
    """

    def __init__(self, name: str, sink: Sink) -> None:
        self._name = name
        self._sink = sink
        self.encoding = "utf-8"
        self.errors = "replace"

    def write(self, text: str) -> int:
        if text:
            self._sink.stream(self._name, str(text))
        return len(text)

    def writelines(self, lines: Any) -> None:
        for line in lines:
            self.write(line)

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

    def fileno(self) -> int:
        raise OSError("SinkStream has no fileno")


# ── Executor protocol ────────────────────────────────────────────────


@dataclass
class RunOutcome:
    ok: bool
    execution_count: int
    # For diagnostics/eval only; the events already went to the sink.
    ename: Optional[str] = None
    evalue: Optional[str] = None


class Executor(Protocol):
    user_ns: dict[str, Any]

    def run(self, code: str, sink: Sink) -> RunOutcome: ...


# ── Plain executor (Stage A; replaced by IPython in Stage C) ──────────


def new_main_namespace() -> dict[str, Any]:
    """A fresh ``__main__`` module dict.

    ``__name__ == "__main__"`` matters: functions/classes defined in cells
    inherit ``__module__ == "__main__"``, which is what Jupyter does and
    what lets cloudpickle's ``_whichmodule`` fast-path on save.
    """
    m = ModuleType("__main__", doc="LooseLeaf cell namespace.")
    m.__dict__.setdefault("__builtin__", __builtins__)
    m.__dict__.setdefault("__builtins__", __builtins__)
    return m.__dict__


_PyCF_ALLOW_TOP_LEVEL_AWAIT = getattr(ast, "PyCF_ALLOW_TOP_LEVEL_AWAIT", 0x2000)


def _compile_cell(code: str) -> tuple[Any, Any]:
    tree = ast.parse(code)
    if not tree.body:
        return None, None
    last = tree.body[-1]
    split = isinstance(last, ast.Expr) and not code.rstrip().endswith(";")
    flags = _PyCF_ALLOW_TOP_LEVEL_AWAIT
    if split:
        body = ast.Module(body=tree.body[:-1], type_ignores=[])
        body_code = compile(body, "<cell>", "exec", flags=flags) if body.body else None
        return body_code, compile(ast.Expression(body=last.value), "<cell>", "eval", flags=flags)
    return compile(tree, "<cell>", "exec", flags=flags), None


def format_mimebundle(obj: Any) -> Optional[dict[str, Any]]:
    if obj is None:
        return None
    data: dict[str, Any] = {}
    bundle = getattr(obj, "_repr_mimebundle_", None)
    if callable(bundle):
        try:
            r = bundle()
            if isinstance(r, tuple):
                r = r[0]
            if isinstance(r, dict):
                data.update(r)
        except Exception:
            pass
    for method, mime in (
        ("_repr_html_", "text/html"), ("_repr_svg_", "image/svg+xml"),
        ("_repr_png_", "image/png"), ("_repr_jpeg_", "image/jpeg"),
        ("_repr_markdown_", "text/markdown"), ("_repr_latex_", "text/latex"),
        ("_repr_json_", "application/json"),
    ):
        if mime in data:
            continue
        fn = getattr(obj, method, None)
        if not callable(fn):
            continue
        try:
            v = fn()
        except Exception:
            continue
        if v is not None:
            data[mime] = v
    data.setdefault("text/plain", repr(obj))
    return data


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


class PlainExecutor:
    """exec()-based executor with Jupyter-shaped output. Stage A only."""

    def __init__(self, user_ns: dict[str, Any]) -> None:
        self.user_ns = user_ns
        self.execution_count = 0

    def run(self, code: str, sink: Sink) -> RunOutcome:
        self.execution_count += 1
        count = self.execution_count
        try:
            body_code, expr_code = _compile_cell(code)
        except SyntaxError as exc:
            tb = traceback.format_exception_only(type(exc), exc)
            sink.error("SyntaxError", str(exc), tb)
            return RunOutcome(ok=False, execution_count=count, ename="SyntaxError", evalue=str(exc))

        old_out, old_err = sys.stdout, sys.stderr
        sys.stdout = SinkStream("stdout", sink)  # type: ignore[assignment]
        sys.stderr = SinkStream("stderr", sink)  # type: ignore[assignment]
        try:
            if body_code is not None:
                _run_maybe_async(body_code, self.user_ns, "exec")
            value = _run_maybe_async(expr_code, self.user_ns, "eval") if expr_code is not None else None
            bundle = format_mimebundle(value)
            if bundle is not None:
                sink.execute_result(bundle, {}, count)
            return RunOutcome(ok=True, execution_count=count)
        except BaseException as exc:  # noqa: BLE001 — user code may raise anything
            tb = traceback.format_exception(type(exc), exc, exc.__traceback__)
            sink.error(type(exc).__name__, str(exc), tb)
            return RunOutcome(ok=False, execution_count=count, ename=type(exc).__name__, evalue=str(exc))
        finally:
            sys.stdout, sys.stderr = old_out, old_err


# ── IPython executor (Stage C/D) ─────────────────────────────────────
#
# Both workers run cells through an embedded IPython ``InteractiveShell``
# so user code gets Jupyter semantics: magics (%time, %pip, !cmd,
# %matplotlib inline), display()/rich reprs, In/Out/_ history, real
# tracebacks, and a real execution counter. Facts verified on IPython
# 8.39 (the package-pool version):
#   - displayhook / display_pub must be SUBCLASSED (config is ignored for
#     these two); config drives everything else.
#   - ``.instance(user_ns=ns)`` makes ``shell.user_ns is ns`` — the
#     checkpoint dict is exactly what cells read and write, so save/restore
#     need no copy. One shell per process = one session (worker invariant).
#   - import ~420 ms / 1 thread, ``.instance()`` ~20 ms / 1 thread → fork
#     safe (preloaded in the zygote, instanced per forked worker).
#   - ``enable_gui`` must be a no-op or ``%matplotlib inline`` raises.

_IPYTHON_ERROR = "__ll_ipython_unavailable__"


def _build_ipython_executor(user_ns: dict[str, Any]):
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.core.displayhook import DisplayHook
    from IPython.core.displaypub import DisplayPublisher
    from traitlets.config import Config

    class _Hook(DisplayHook):
        # Last-expression result → execute_result. write_output_prompt and
        # log_output are silenced (no ``Out[n]:`` prompt, no unbounded _oh
        # growth); write_format_data is the single funnel to the sink.
        def write_output_prompt(self):  # noqa: D401
            pass

        def write_format_data(self, format_dict, md_dict=None):
            sink = getattr(self.shell, "_ll_sink", None)
            if sink is not None and format_dict:
                sink.execute_result(dict(format_dict), dict(md_dict or {}),
                                    self.prompt_count)

        def log_output(self, format_dict):
            pass

    class _Pub(DisplayPublisher):
        def publish(self, data, metadata=None, source=None, *,
                    transient=None, update=False, **_kw):
            sink = getattr(self.shell, "_ll_sink", None)
            if sink is not None:
                sink.display_data(dict(data or {}), dict(metadata or {}),
                                  transient=transient, update=update)

        def clear_output(self, wait=False):
            sink = getattr(self.shell, "_ll_sink", None)
            if sink is not None:
                sink.clear_output(wait)

    class LooseLeafShell(InteractiveShell):
        displayhook_class = _Hook
        display_pub_class = _Pub

        def enable_gui(self, gui=None):
            # %matplotlib inline calls this; a no-op keeps it from raising
            # (there is no GUI event loop in a headless worker).
            pass

        def _showtraceback(self, etype, evalue, stb):
            # Single funnel for runtime tracebacks → error event; keeps
            # stdout clean (default writes the traceback to sys.stdout).
            sink = getattr(self, "_ll_sink", None)
            if sink is not None:
                text = self.InteractiveTB.stb2text(stb) if stb else str(evalue)
                sink.error(getattr(etype, "__name__", str(etype)),
                           str(evalue), text.rstrip("\n").split("\n"))

    c = Config()
    c.HistoryManager.enabled = False       # no sqlite, no history thread
    c.InteractiveShell.colors = "NoColor"  # plain-text tracebacks
    c.InteractiveShell.xmode = "Plain"
    c.InteractiveShell.cache_size = 0      # no _N / _oh growth
    c.InteractiveShell.autocall = 0
    InteractiveShell.clear_instance()      # fresh shell for this worker
    return LooseLeafShell.instance(user_ns=user_ns, config=c)


class IPythonExecutor:
    """Runs cells through an embedded IPython shell; emits the Jupyter
    contract into the per-run ``Sink``. ``user_ns`` is the checkpoint dict."""

    def __init__(self, user_ns: dict[str, Any]) -> None:
        self._shell = _build_ipython_executor(user_ns)

    @property
    def user_ns(self) -> dict[str, Any]:
        return self._shell.user_ns

    def complete(self, code: str, cursor_pos: int):
        """(matches, cursor_start, cursor_end) for a complete_request.

        Uses IPython's provisional ``completions()`` API (what ipykernel
        uses) — namespace-aware, and it carries per-match start/end so the
        client replaces the right span. The classic ``shell.complete`` goes
        through Jedi in this embedded context and returns nothing.
        """
        from IPython.core.completer import provisionalcompleter
        try:
            with provisionalcompleter():
                comps = list(self._shell.Completer.completions(code, cursor_pos))
        except Exception:
            return [], cursor_pos, cursor_pos
        if not comps:
            return [], cursor_pos, cursor_pos
        matches = [c.text for c in comps]
        start = min(c.start for c in comps)
        end = max(c.end for c in comps)
        return matches, start, end

    def inspect(self, code: str, cursor_pos: int, detail_level: int = 0):
        """text/plain inspection bundle for an inspect_request, or None."""
        import IPython.utils.tokenutil as _tk
        name = _tk.token_at_cursor(code, cursor_pos)
        if not name:
            return None
        try:
            info = self._shell.object_inspect_mime(name, detail_level=detail_level)
        except Exception:
            return None
        # object_inspect_mime returns the mimebundle directly ({text/plain,
        # text/html, ...}), not {"data": ...}. Empty means "not found".
        if isinstance(info, dict) and info.get("data") is not None:
            info = info["data"]  # tolerate either shape across IPython versions
        if isinstance(info, dict) and info.get("text/plain"):
            return dict(info)
        return None

    def run(self, code: str, sink: Sink) -> RunOutcome:
        shell = self._shell
        count = shell.execution_count  # the count this cell will receive
        shell._ll_sink = sink
        _out, _err = sys.stdout, sys.stderr
        sys.stdout = SinkStream("stdout", sink)
        sys.stderr = SinkStream("stderr", sink)
        try:
            result = shell.run_cell(code, store_history=True, silent=False)
        finally:
            sys.stdout, sys.stderr = _out, _err
            shell._ll_sink = None
        err = result.error_before_exec or result.error_in_exec
        if err is not None and not sink.had_error:
            # error_before_exec (SyntaxError) does not go through
            # _showtraceback; surface it explicitly.
            sink.error(type(err).__name__, str(err),
                       [f"{type(err).__name__}: {err}"])
        return RunOutcome(
            ok=bool(result.success),
            execution_count=count,
            ename=(type(err).__name__ if err is not None else None),
            evalue=(str(err) if err is not None else None),
        )


def make_executor(user_ns: Optional[dict[str, Any]] = None) -> Executor:
    """Factory both workers call. Returns the IPython executor; falls back
    to the plain exec-based one only where IPython is unavailable (kept for
    tests / minimal environments — production preloads IPython in the
    zygote and ships it in the package pool)."""
    ns = user_ns if user_ns is not None else new_main_namespace()
    try:
        import IPython  # noqa: F401
        return IPythonExecutor(ns)
    except Exception:
        return PlainExecutor(ns)
