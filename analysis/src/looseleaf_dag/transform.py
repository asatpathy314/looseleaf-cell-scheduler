"""Rewrite IPython-specific syntax into analyzable Python.

marimo's ``compile_cell`` parses cells with ``ast.parse``, which rejects
IPython constructs (``%magic``, ``!shell``, ``obj?``, ``%%cellmagic``).
Jupyter cells use them routinely, so every cell passes through here
before compilation.

Strategy: prefer IPython's own ``TransformerManager`` when importable —
it produces real Python (``get_ipython().run_line_magic(...)``) and
handles every edge case. Fall back to a conservative line-based
rewriter that preserves *assignment structure* (``x = !ls`` must still
define ``x``) while stubbing out the un-analyzable right-hand sides.

The fallback intentionally over-preserves: a stubbed line never
introduces refs, so speculation under-approximates on magic-heavy cells
instead of erroring out. That is the correct failure direction — the
DAG feeds only prefetch/routing, and a missed dep degrades to the
``/run`` lazy-fetch path.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Optional


@dataclass
class TransformedCell:
    """Result of rewriting one cell's source."""

    code: str
    # True when the whole cell is opaque to analysis (e.g. %%bash).
    is_opaque: bool = False
    # Which rewriter produced the result: "ipython" | "fallback" | "none"
    transformer: str = "none"
    # Original lines that were stubbed or dropped (diagnostics).
    rewritten_lines: list[str] = field(default_factory=list)


@lru_cache(maxsize=1)
def _ipython_transformer() -> Optional[object]:
    try:
        from IPython.core.inputtransformer2 import TransformerManager

        return TransformerManager()
    except Exception:
        return None


# Cell magics whose body is not Python at all.
_OPAQUE_CELL_MAGICS = {
    "%%bash",
    "%%sh",
    "%%script",
    "%%html",
    "%%javascript",
    "%%js",
    "%%latex",
    "%%svg",
    "%%perl",
    "%%ruby",
    "%%markdown",
    "%%writefile",
}

_ASSIGN_SHELL_RE = re.compile(
    r"^(?P<indent>\s*)(?P<target>[A-Za-z_][A-Za-z0-9_]*)\s*=\s*[!%].*$"
)
_MAGIC_OR_SHELL_RE = re.compile(r"^\s*[!%].*$")
_HELP_RE = re.compile(r"^\s*[^#'\"]*\?{1,2}\s*$")


def _fallback_transform(code: str) -> TransformedCell:
    lines = code.split("\n")
    stripped_first = lines[0].strip() if lines else ""

    magic_word = stripped_first.split(None, 1)[0] if stripped_first else ""
    if magic_word in _OPAQUE_CELL_MAGICS:
        return TransformedCell(
            code="pass",
            is_opaque=True,
            transformer="fallback",
            rewritten_lines=[stripped_first],
        )
    if stripped_first.startswith("%%"):
        # Unknown cell magic (%%time, %%capture, ...): body is usually
        # Python. Drop the magic line, analyze the body.
        body = "\n".join(lines[1:])
        result = _fallback_transform(body)
        result.rewritten_lines.insert(0, stripped_first)
        return TransformedCell(
            code=result.code,
            is_opaque=result.is_opaque,
            transformer="fallback",
            rewritten_lines=result.rewritten_lines,
        )

    out: list[str] = []
    rewritten: list[str] = []
    for line in lines:
        m = _ASSIGN_SHELL_RE.match(line)
        if m:
            # ``x = !ls`` / ``x = %sx ...`` — keep the def, stub the RHS.
            out.append(f"{m.group('indent')}{m.group('target')} = None")
            rewritten.append(line)
            continue
        if _MAGIC_OR_SHELL_RE.match(line):
            out.append("")
            rewritten.append(line)
            continue
        if _HELP_RE.match(line) and "?" in line:
            out.append("")
            rewritten.append(line)
            continue
        out.append(line)
    return TransformedCell(
        code="\n".join(out),
        transformer="fallback" if rewritten else "none",
        rewritten_lines=rewritten,
    )


def transform_cell_source(code: str) -> TransformedCell:
    """Rewrite ``code`` so that ``ast.parse`` accepts it.

    Tries IPython's transformer first; on any failure (not installed,
    or the transform itself errors) falls back to the line-based
    rewriter. The returned code is not guaranteed to parse — callers
    treat a parse failure as "keep the previous graph entry", matching
    the transiently-invalid-while-typing behavior of the marimo daemon.
    """
    needs_transform = any(
        _MAGIC_OR_SHELL_RE.match(line) or _HELP_RE.match(line)
        for line in code.split("\n")
    )
    if not needs_transform:
        return TransformedCell(code=code, transformer="none")

    manager = _ipython_transformer()
    if manager is not None:
        try:
            transformed = manager.transform_cell(code)  # type: ignore[attr-defined]
            return TransformedCell(code=transformed, transformer="ipython")
        except Exception:
            pass
    return _fallback_transform(code)
