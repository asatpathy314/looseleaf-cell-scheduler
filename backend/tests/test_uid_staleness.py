"""Cross-worker staleness via unit-id tracking (docs/design/06 §4.1, uid tier).

A ref present in a warm worker's namespace is re-fetched iff its owning
unit id in the manifest differs from the uid this worker recorded when it
last restored or defined the name — i.e. it was rebound on another worker.
Unchanged refs (matching uid, or never saved) keep their warm copy.
"""
from __future__ import annotations

import pytest

pytest.importorskip("torch")

import looseleaf_backend.gpu_worker as gw


class _FakeManifest:
    def __init__(self, root_to_unit):
        self.root_to_unit = root_to_unit


@pytest.fixture(autouse=True)
def _clean():
    gw._VAR_UNITS.clear()
    yield
    gw._VAR_UNITS.clear()


def _patch_manifest(monkeypatch, root_to_unit):
    monkeypatch.setattr(gw, "_load_manifest",
                        lambda sid, rt: _FakeManifest(root_to_unit))


def test_absent_ref_is_fetched(monkeypatch):
    _patch_manifest(monkeypatch, {"x": 0})
    out = gw._stale_or_missing_refs("s", ["x"], globals_dict={}, runtime=None)
    assert out == ["x"]


def test_present_matching_uid_is_not_refetched(monkeypatch):
    # worker restored x at uid 0; manifest still says uid 0 → keep warm copy
    gw._record_unit_ids("s", {"x": 0})
    _patch_manifest(monkeypatch, {"x": 0})
    out = gw._stale_or_missing_refs("s", ["x"], globals_dict={"x": 1}, runtime=None)
    assert out == []  # no over-fetch


def test_present_but_rebound_is_stale(monkeypatch):
    # worker restored x at uid 0; another worker rebound x → uid 2
    gw._record_unit_ids("s", {"x": 0})
    _patch_manifest(monkeypatch, {"x": 2})
    out = gw._stale_or_missing_refs("s", ["x"], globals_dict={"x": 1}, runtime=None)
    assert out == ["x"]


def test_present_never_saved_keeps_warm_copy(monkeypatch):
    # x present in globals but has no manifest unit (never persisted) → keep it
    _patch_manifest(monkeypatch, {})
    out = gw._stale_or_missing_refs("s", ["x"], globals_dict={"x": 1}, runtime=None)
    assert out == []


def test_present_unrecorded_is_conservatively_stale(monkeypatch):
    # x present but this worker never recorded a uid for it (edge) and the
    # store has a unit → re-fetch to be safe.
    _patch_manifest(monkeypatch, {"x": 5})
    out = gw._stale_or_missing_refs("s", ["x"], globals_dict={"x": 1}, runtime=None)
    assert out == ["x"]


def test_mixed(monkeypatch):
    gw._record_unit_ids("s", {"a": 1, "b": 2})  # a fresh, b will be rebound
    _patch_manifest(monkeypatch, {"a": 1, "b": 9, "c": 3})
    out = gw._stale_or_missing_refs(
        "s", ["a", "b", "c"], globals_dict={"a": 0, "b": 0}, runtime=None,
    )
    # a matches (keep), b rebound (stale), c absent (fetch)
    assert set(out) == {"b", "c"} and "a" not in out


def test_reset_clears_recorded_units(monkeypatch):
    gw._record_unit_ids("s", {"x": 0})
    assert gw._VAR_UNITS.get("s") == {"x": 0}
    gw._VAR_UNITS.pop("s", None)  # mirrors SessionRegistry.reset per-session
    _patch_manifest(monkeypatch, {"x": 0})
    # after reset, x is unrecorded → conservatively stale
    out = gw._stale_or_missing_refs("s", ["x"], globals_dict={"x": 1}, runtime=None)
    assert out == ["x"]
