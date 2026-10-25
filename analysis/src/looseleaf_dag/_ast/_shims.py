"""Shims replacing marimo-internal imports in the vendored visitor.

The vendored ``visitor.py`` is marimo's (Apache-2.0), taken from the
LooseLeaf fork unmodified except for its import header. Everything it
pulled from the wider marimo tree resolves here instead:

- SQL support (``mo.sql`` cells) is stubbed out — Jupyter cells are
  Python; the visitor's SQL branches are all gated on
  ``DependencyManager.duckdb/sqlglot`` probes, so stubs returning
  False make them unreachable dead code rather than surgery targets.
- ``standardize_annotation_quotes`` is vendored verbatim (it affects
  annotation-ref normalization).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal


class ImportStarError(SyntaxError):
    pass


# ── SQL stubs ─────────────────────────────────────────────────────────

SQLKind = Literal["table", "view", "schema", "catalog"]


@dataclass
class SQLRef:
    """Stub of marimo._ast.sql_visitor.SQLRef; never constructed."""

    table: str | None = None
    schema: str | None = None
    catalog: str | None = None

    def matches_hierarchical_ref(
        self, _name: str, _ref: str, _kind: Any
    ) -> bool:
        return False


@dataclass
class SQLDefs:
    tables: list[str] = field(default_factory=list)
    views: list[str] = field(default_factory=list)
    schemas: list[str] = field(default_factory=list)
    catalogs: list[str] = field(default_factory=list)
    reffed_schemas: list[str] = field(default_factory=list)
    reffed_catalogs: list[str] = field(default_factory=list)


def find_sql_defs(_sql_statement: str) -> SQLDefs:
    return SQLDefs()


def find_sql_refs(_sql_statement: str) -> set[SQLRef]:
    return set()


def normalize_sql_f_string(node: Any) -> str:
    return ""


def log_sql_error(*_args: Any, **_kwargs: Any) -> None:
    pass


class _AbsentDependency:
    def has(self) -> bool:
        return False

    def has_at_version(self, *_a: Any, **_k: Any) -> bool:
        return False


class DependencyManager:
    """Stub: no SQL engines exist in the analysis environment."""

    duckdb = _AbsentDependency()
    sqlglot = _AbsentDependency()


# ── marimo._utils.strings.standardize_annotation_quotes (vendored) ───


def standardize_annotation_quotes(annotation: str) -> str:
    """Standardize quotes in type annotations to use double quotes."""

    string_pattern = (
        r"'([^'\\]*(?:\\.[^'\\]*)*)'|\"([^\"\\]*(?:\\.[^\"\\]*)*)\""
    )

    def replace_quotes(match: re.Match[str]) -> str:
        if match.group(1) is not None:  # Single quoted string matched
            content = match.group(1)
            if '"' in content and '\\"' not in content:
                return match.group(0)  # Keep original single-quoted string
            else:
                content = content.replace("\\'", "'")  # Unescape single quotes
                content = content.replace(
                    '"', '\\"'
                )  # Escape any double quotes
                return f'"{content}"'
        else:  # Double quoted string matched (group 2)
            return match.group(0)  # Keep as is - already using double quotes

    return re.sub(string_pattern, replace_quotes, annotation)
