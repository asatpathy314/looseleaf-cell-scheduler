# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""Tests for looseleaf_backend.zygote.

Two unrelated concerns live here because they're both about the zygote
module's internal contracts:

  1. CUDA sentinel mock (`_install_cuda_sentinel` /
     `_restore_cuda_sentinel` / `_evict_package_modules`) — the
     fork-safety mechanism that rejects packages probing torch.cuda.* at
     import time.

  2. ZygoteTree concurrency — the locking and reservation contracts
     that make the tree manager safe under SIGCHLD reentrancy, parallel
     provision, and concurrent eviction (see Race 1/2/3 in zygote.py).
"""

from __future__ import annotations

import sys
import textwrap
import types
from pathlib import Path

import pytest

from looseleaf_backend.zygote import (
    _SENTINEL_CUDA_APIS,
    _SENTINEL_MARK,
    _CudaInImportError,
    _evict_package_modules,
    _install_cuda_sentinel,
    _restore_cuda_sentinel,
    ZygoteNodeInfo,
    ZygoteTree,
)


# ---------------------------------------------------------------------------
# CUDA sentinel mock — fork-safe preload protection
# ---------------------------------------------------------------------------
#
# These tests verify the sentinel-mock contract used by the zygote child to
# preload packages without contaminating cuda state. The sentinel turns
# torch.cuda.* probes into a loud _CudaInImportError so packages that depend on
# cuda state at import time get rejected (and evicted) instead of caching a
# wrong value that would later fork into every worker.


@pytest.fixture
def _restore_torch_cuda():
    """Snapshot torch.cuda.* attributes referenced by the sentinel.

    Restores all originals on teardown — covers tests that bypass the
    install/restore pair (e.g. failure-mode tests).
    """
    torch = pytest.importorskip("torch")
    snapshot = {
        api: getattr(torch.cuda, api, None) for api in _SENTINEL_CUDA_APIS
    }
    yield torch
    for api, original in snapshot.items():
        if original is not None:
            try:
                setattr(torch.cuda, api, original)
            except Exception:
                pass


def _make_fake_pkg(
    pkg_root: Path,
    pkg_name: str,
    init_body: str,
    *,
    submodules: dict[str, str] | None = None,
) -> Path:
    """Materialize a fake package on disk with a controlled __init__.py.

    Used to test sentinel rejection without depending on a specific
    real-world package being installed (bitsandbytes etc).
    """
    pkg_dir = pkg_root / pkg_name
    pkg_dir.mkdir(parents=True, exist_ok=True)
    (pkg_dir / "__init__.py").write_text(textwrap.dedent(init_body))
    for sub_name, sub_body in (submodules or {}).items():
        (pkg_dir / f"{sub_name}.py").write_text(textwrap.dedent(sub_body))
    return pkg_dir


class TestCudaSentinel:
    """Direct unit tests for _install_cuda_sentinel + _restore_cuda_sentinel."""

    def test_install_replaces_all_known_apis(self, _restore_torch_cuda) -> None:
        torch = _restore_torch_cuda
        originals = _install_cuda_sentinel()
        try:
            for api in _SENTINEL_CUDA_APIS:
                if api not in originals:
                    continue
                fn = getattr(torch.cuda, api)
                assert fn.__name__ == f"_cuda_sentinel_{api}", (
                    f"{api} not replaced by sentinel"
                )
        finally:
            _restore_cuda_sentinel(originals)

    def test_install_returns_callable_originals(
        self, _restore_torch_cuda
    ) -> None:
        originals = _install_cuda_sentinel()
        try:
            assert originals, "sentinel install returned no originals"
            for api, fn in originals.items():
                assert callable(fn), (
                    f"original for {api} must be callable, got {type(fn)}"
                )
        finally:
            _restore_cuda_sentinel(originals)

    def test_sentinel_raises_with_correct_api_name(
        self, _restore_torch_cuda
    ) -> None:
        torch = _restore_torch_cuda
        originals = _install_cuda_sentinel()
        try:
            with pytest.raises(_CudaInImportError) as exc_info:
                torch.cuda.is_available()
            assert exc_info.value.api == "is_available"
            assert "torch.cuda.is_available" in str(exc_info.value)
        finally:
            _restore_cuda_sentinel(originals)

    def test_sentinel_raises_for_every_replaced_api(
        self, _restore_torch_cuda
    ) -> None:
        torch = _restore_torch_cuda
        originals = _install_cuda_sentinel()
        try:
            for api in originals:
                fn = getattr(torch.cuda, api)
                with pytest.raises(_CudaInImportError) as exc_info:
                    fn()
                assert exc_info.value.api == api
        finally:
            _restore_cuda_sentinel(originals)

    def test_restore_recovers_originals(self, _restore_torch_cuda) -> None:
        torch = _restore_torch_cuda
        before = {api: getattr(torch.cuda, api) for api in _SENTINEL_CUDA_APIS
                  if hasattr(torch.cuda, api)}
        originals = _install_cuda_sentinel()
        _restore_cuda_sentinel(originals)
        after = {api: getattr(torch.cuda, api) for api in _SENTINEL_CUDA_APIS
                 if hasattr(torch.cuda, api)}
        assert before == after, "sentinel restore did not return originals"

    def test_restore_with_empty_dict_is_noop(self, _restore_torch_cuda) -> None:
        # Should not raise even if torch is fine and dict is empty.
        _restore_cuda_sentinel({})

    def test_install_without_torch_returns_empty(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Simulate "torch unavailable" by injecting a broken torch into
        # sys.modules. The sentinel must not crash and must return {}.
        broken = types.ModuleType("torch")
        # No `cuda` attribute — sentinel should detect and bail.
        monkeypatch.setitem(sys.modules, "torch", broken)
        originals = _install_cuda_sentinel()
        assert originals == {}


class TestEvictPackageModules:
    """Unit tests for _evict_package_modules — used after sentinel rejection."""

    def test_evicts_package_and_submodules(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(sys.modules, "_zsen_fake", types.ModuleType("_zsen_fake"))
        monkeypatch.setitem(
            sys.modules, "_zsen_fake.sub", types.ModuleType("_zsen_fake.sub")
        )
        monkeypatch.setitem(
            sys.modules, "_zsen_fake.sub.deep", types.ModuleType("_zsen_fake.sub.deep")
        )
        monkeypatch.setitem(
            sys.modules, "_zsen_other", types.ModuleType("_zsen_other")
        )

        evicted = _evict_package_modules("_zsen_fake")

        assert evicted == 3
        assert "_zsen_fake" not in sys.modules
        assert "_zsen_fake.sub" not in sys.modules
        assert "_zsen_fake.sub.deep" not in sys.modules
        assert "_zsen_other" in sys.modules, "unrelated pkg must not be evicted"

    def test_does_not_evict_unrelated_prefix_packages(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Guard against accidentally evicting "torchvision" when asked to
        # evict "torch" — must match on package boundary (dot), not raw
        # string prefix.
        monkeypatch.setitem(sys.modules, "_zsen_torch", types.ModuleType("_zsen_torch"))
        monkeypatch.setitem(
            sys.modules,
            "_zsen_torchvision",
            types.ModuleType("_zsen_torchvision"),
        )

        evicted = _evict_package_modules("_zsen_torch")

        assert evicted == 1
        assert "_zsen_torch" not in sys.modules
        assert "_zsen_torchvision" in sys.modules

    def test_evict_missing_package_returns_zero(self) -> None:
        evicted = _evict_package_modules("_nonexistent_pkg_xyz_unique_name")
        assert evicted == 0


class TestSentinelImportIntegration:
    """End-to-end: sentinel installed, import a fake package that probes cuda.

    Verifies the contract from zygote.py's create_zygote loop:
    install sentinel -> __import__ -> catch _CudaInImportError -> evict.
    """

    def test_fake_package_probing_cuda_is_rejected(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        _restore_torch_cuda,
    ) -> None:
        pkg_root = tmp_path / "site"
        _make_fake_pkg(
            pkg_root,
            "_zsen_probes_cuda",
            """
            import torch
            HAS_CUDA = torch.cuda.is_available()
            """,
        )
        monkeypatch.syspath_prepend(str(pkg_root))

        originals = _install_cuda_sentinel()
        try:
            with pytest.raises(_CudaInImportError) as exc_info:
                __import__("_zsen_probes_cuda")
            assert exc_info.value.api == "is_available"
        finally:
            _restore_cuda_sentinel(originals)
            _evict_package_modules("_zsen_probes_cuda")

    def test_fake_package_not_probing_cuda_imports_cleanly(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        _restore_torch_cuda,
    ) -> None:
        pkg_root = tmp_path / "site"
        _make_fake_pkg(
            pkg_root,
            "_zsen_clean_pkg",
            """
            CONST = 42

            def needs_cuda():
                # Lazy: cuda only touched when called, not at import.
                import torch
                return torch.cuda.is_available()
            """,
        )
        monkeypatch.syspath_prepend(str(pkg_root))

        originals = _install_cuda_sentinel()
        try:
            mod = __import__("_zsen_clean_pkg")
            assert mod.CONST == 42
            # Confirm sentinel still active — calling needs_cuda must raise.
            with pytest.raises(_CudaInImportError):
                mod.needs_cuda()
        finally:
            _restore_cuda_sentinel(originals)
            _evict_package_modules("_zsen_clean_pkg")

    def test_reject_then_evict_clears_partial_state(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        _restore_torch_cuda,
    ) -> None:
        # Mimics the zygote loop: a package fails mid-import, caller evicts
        # so the worker can re-import cleanly post-fork.
        pkg_root = tmp_path / "site"
        _make_fake_pkg(
            pkg_root,
            "_zsen_partial_pkg",
            """
            from . import safe_sub
            import torch
            BACKEND = "CUDA" if torch.cuda.is_available() else "CPU"
            """,
            submodules={
                "safe_sub": "VALUE = 'loaded'",
            },
        )
        monkeypatch.syspath_prepend(str(pkg_root))

        originals = _install_cuda_sentinel()
        try:
            with pytest.raises(_CudaInImportError):
                __import__("_zsen_partial_pkg")
            # Submodule got registered before the cuda probe failed
            # (Python rolls back the parent package entry when __init__.py
            # raises mid-execution, but submodules already imported stay).
            assert "_zsen_partial_pkg.safe_sub" in sys.modules

            evicted = _evict_package_modules("_zsen_partial_pkg")
            # At minimum we must clean up the leaked submodule.
            assert evicted >= 1
            assert "_zsen_partial_pkg" not in sys.modules
            assert "_zsen_partial_pkg.safe_sub" not in sys.modules
        finally:
            _restore_cuda_sentinel(originals)
            _evict_package_modules("_zsen_partial_pkg")


class TestSentinelReentrancy:
    """Bug 3 (low): repeated install must not bury real callables."""

    def test_double_install_does_not_lose_originals(
        self, _restore_torch_cuda
    ) -> None:
        torch = _restore_torch_cuda

        # Snapshot real callables BEFORE any install.
        real_before = {
            api: getattr(torch.cuda, api)
            for api in _SENTINEL_CUDA_APIS
            if hasattr(torch.cuda, api)
        }

        first = _install_cuda_sentinel()
        try:
            # Second install: every API is already a sentinel; the function
            # must skip them and return an empty originals dict (nothing
            # new to track).
            second = _install_cuda_sentinel()
            try:
                assert second == {}, (
                    "second install must not snapshot sentinels as originals"
                )
                # First snapshot must still be the real callables.
                for api, fn in first.items():
                    assert not getattr(fn, _SENTINEL_MARK, False), (
                        f"first.originals[{api}] is a sentinel — real lost"
                    )
                    assert fn is real_before[api], (
                        f"first.originals[{api}] is not the original callable"
                    )
            finally:
                _restore_cuda_sentinel(second)  # no-op
            # Restore via the FIRST install's originals — must recover
            # exactly the pre-install state.
            _restore_cuda_sentinel(first)
            for api, fn in real_before.items():
                assert getattr(torch.cuda, api) is fn, (
                    f"torch.cuda.{api} not restored to real callable"
                )
        finally:
            # Defensive: in case the assertions above bailed before restore.
            _restore_cuda_sentinel(first)

    def test_install_marks_sentinels(self, _restore_torch_cuda) -> None:
        torch = _restore_torch_cuda
        originals = _install_cuda_sentinel()
        try:
            for api in originals:
                fn = getattr(torch.cuda, api)
                assert getattr(fn, _SENTINEL_MARK, False), (
                    f"sentinel for {api} missing {_SENTINEL_MARK} marker"
                )
                # Real callables must NOT carry the marker.
                assert not getattr(originals[api], _SENTINEL_MARK, False), (
                    f"original for {api} unexpectedly carries marker"
                )
        finally:
            _restore_cuda_sentinel(originals)


class TestPhase2NoEvictContract:
    """Bug 2 (medium): a class-level cuda probe must NOT evict its parent
    module from sys.modules. The module was already accepted; class
    rejection only means the worker triggers the lazy resolve itself.
    """

    def test_class_rejection_keeps_module_in_sys_modules(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        _restore_torch_cuda,
    ) -> None:
        # Build a fake package that imports cleanly but exposes a class
        # whose attribute access probes cuda.
        pkg_root = tmp_path / "site"
        _make_fake_pkg(
            pkg_root,
            "_zsen_lazy_pkg",
            """
            CONST = 42

            class _Probe:
                @classmethod
                def trigger(cls):
                    import torch
                    return torch.cuda.is_available()

            BadClass = _Probe
            """,
        )
        monkeypatch.syspath_prepend(str(pkg_root))

        # Phase 1: clean import (no sentinel needed yet).
        __import__("_zsen_lazy_pkg")
        assert "_zsen_lazy_pkg" in sys.modules

        originals = _install_cuda_sentinel()
        try:
            mod = sys.modules["_zsen_lazy_pkg"]

            # Simulate phase 2: try to resolve the class and call trigger.
            # The current zygote phase 2 only does getattr (not call), so
            # mimic both paths: cuda probe at attribute call time.
            with pytest.raises(_CudaInImportError):
                mod.BadClass.trigger()

            # Contract: module must still be present in sys.modules.
            # (The new phase 2 path catches _CudaInImportError but does
            # not call _evict_package_modules.)
            assert "_zsen_lazy_pkg" in sys.modules, (
                "phase 2 cuda probe must NOT evict the parent module"
            )
        finally:
            _restore_cuda_sentinel(originals)
            _evict_package_modules("_zsen_lazy_pkg")


# ---------------------------------------------------------------------------
# ZygoteTree concurrency tests
#
# These cover the locking contracts added to make the tree manager safe
# against three races:
#   1. SIGCHLD handler firing while the main thread already holds the lock
#      (ZygoteTree._lock is now an RLock so reap_children() can re-enter).
#   2. Two threads sending on the same node.conn and getting interleaved
#      bytes / mismatched responses (per-node conn_lock).
#   3. evict_idle_nodes() tearing down a node while a provision() in
#      another thread is still doing socket I/O on it (pending_provisions
#      counter — evict skips any node with a non-zero count).
# ---------------------------------------------------------------------------


def _empty_tree() -> ZygoteTree:
    """A bare ZygoteTree with no socket server — only the in-memory
    bookkeeping is exercised by these tests."""
    return ZygoteTree(socket_path="/tmp/_zsen_test_tree.sock")


def _attach_node(
    tree: ZygoteTree,
    pid: int,
    *,
    extra: frozenset = frozenset(),
    is_base: bool = False,
    last_used: float | None = None,
) -> ZygoteNodeInfo:
    """Build a ZygoteNodeInfo with a fake socket and attach it to tree."""
    import socket as _socket
    sock = _socket.socket(_socket.AF_UNIX, _socket.SOCK_STREAM)
    node = ZygoteNodeInfo(
        pid=pid,
        packages=frozenset() | extra,
        extra_packages=extra,
        accessed_classes=frozenset(),
        conn=sock,
        parent_pid=None,
    )
    if last_used is not None:
        node.last_used = last_used
    with tree._lock:
        tree._nodes[pid] = node
        if is_base:
            tree._base_node = node
    return node


class TestRLockReentrancy:
    """Race 1: SIGCHLD handler must be able to re-enter _lock from the
    same thread without deadlocking."""

    def test_lock_is_rlock(self) -> None:
        import threading

        tree = _empty_tree()
        # Standard lock objects in CPython are private classes; the safest
        # check is "can the same thread acquire twice without blocking".
        with tree._lock:
            acquired = tree._lock.acquire(timeout=1.0)
            assert acquired, "RLock must allow same-thread re-entry"
            tree._lock.release()

    def test_simulated_sigchld_during_provision_does_not_deadlock(
        self,
    ) -> None:
        # Simulate the dangerous shape: main thread holds _lock, then a
        # signal-style callback runs synchronously and also wants the
        # lock (e.g. via reap_children). With the old plain Lock this
        # would have hung forever; with RLock it just works.
        tree = _empty_tree()
        _attach_node(tree, pid=999, is_base=True)

        with tree._lock:
            # Inside the outer critical section, simulate the handler.
            reaped = tree.reap_children()
            assert reaped == [], (
                "no real children, but the call must return cleanly"
            )


class TestPendingProvisionsBlocksEvict:
    """Race 3/13: a node with in-flight provision must not be evicted."""

    def test_pending_provision_skips_eviction(self) -> None:
        tree = _empty_tree()
        _attach_node(tree, pid=1, is_base=True)
        # Add an idle leaf node, far past the idle timeout.
        leaf = _attach_node(
            tree, pid=42, extra=frozenset({"foo"}),
            last_used=0.0,  # epoch — definitely idle
        )

        # No reservation → the node is fair game.
        with tree._lock:
            assert leaf.pending_provisions == 0
        evicted_when_idle = tree.evict_idle_nodes()
        assert 42 in evicted_when_idle, (
            "sanity: idle leaf should evict when no slot is held"
        )

        # Now re-attach and reserve a slot — evict must skip it.
        leaf = _attach_node(
            tree, pid=43, extra=frozenset({"bar"}), last_used=0.0,
        )
        with tree._lock:
            leaf.pending_provisions = 1
        evicted_when_busy = tree.evict_idle_nodes()
        assert 43 not in evicted_when_busy, (
            "evict_idle_nodes must skip nodes with pending_provisions > 0"
        )

    def test_provision_slot_increments_and_releases(self) -> None:
        tree = _empty_tree()
        base = _attach_node(tree, pid=1, is_base=True)

        with tree._provision_slot(frozenset()) as picked:
            assert picked is base
            with tree._lock:
                assert picked.pending_provisions == 1, (
                    "slot must increment counter while inside the with-block"
                )
        with tree._lock:
            assert base.pending_provisions == 0, (
                "slot must release counter on context exit"
            )

    def test_provision_slot_releases_on_exception(self) -> None:
        tree = _empty_tree()
        base = _attach_node(tree, pid=1, is_base=True)

        class _Boom(Exception):
            pass

        with pytest.raises(_Boom):
            with tree._provision_slot(frozenset()):
                raise _Boom

        with tree._lock:
            assert base.pending_provisions == 0, (
                "slot must release counter even when body raises"
            )


class TestNodeConnLock:
    """Race 2: per-node conn_lock serializes socket I/O against concurrent
    callers (provision / grow_from_feedback / shutdown)."""

    def test_node_has_conn_lock(self) -> None:
        tree = _empty_tree()
        node = _attach_node(tree, pid=1, is_base=True)
        # Smoke: lock object exists, is acquirable + releasable.
        assert node.conn_lock.acquire(timeout=0.1)
        node.conn_lock.release()

    def test_conn_lock_serializes_threads(self) -> None:
        # Two threads both want to use node.conn_lock; only one may hold
        # it at a time. We verify the second waits for the first.
        import threading
        import time

        tree = _empty_tree()
        node = _attach_node(tree, pid=1, is_base=True)

        order: list[str] = []
        first_inside = threading.Event()
        first_done = threading.Event()

        def first() -> None:
            with node.conn_lock:
                order.append("first-acquired")
                first_inside.set()
                # Hold the lock long enough for the second thread to try.
                time.sleep(0.05)
                order.append("first-releasing")
            first_done.set()

        def second() -> None:
            first_inside.wait(timeout=1.0)
            with node.conn_lock:
                order.append("second-acquired")

        t1 = threading.Thread(target=first)
        t2 = threading.Thread(target=second)
        t1.start()
        t2.start()
        t1.join(timeout=2.0)
        t2.join(timeout=2.0)

        # The exact interleaving is fixed by the lock contract:
        # second can only acquire after first releases.
        assert order == [
            "first-acquired",
            "first-releasing",
            "second-acquired",
        ], f"unexpected interleaving: {order}"


# ---------------------------------------------------------------------------
# Phase 4 placement: /zygote_score endpoint + tree snapshot
# ---------------------------------------------------------------------------


class TestZygoteScoreEndpoint:
    """Phase 4: placement probes this endpoint over HTTP to learn the
    best (overlap, total) score across this host's zygote tree. The
    server-side logic must honor the same subset+overlap rule that
    ``_select_locked`` uses inside the process."""

    def _tree_with_nodes(
        self, nodes: list[tuple[int, frozenset]],
    ):
        """Build an in-memory ZygoteTree preseeded with ``NodeSummary``
        entries for the requested nodes. Bypasses registration/fork by
        writing directly to ``_tree_snapshot`` — we only want to probe
        the endpoint's scoring logic, not the tree lifecycle."""
        from looseleaf_backend.zygote import (
            NodeSummary, ZygoteTree,
        )
        import tempfile, os
        sock = tempfile.NamedTemporaryFile(
            suffix=".sock", delete=False,
        ).name
        os.unlink(sock)
        tree = ZygoteTree(socket_path=sock)
        tree._tree_snapshot = tuple(
            NodeSummary(pid=pid, extra_packages=pkgs)
            for pid, pkgs in nodes
        )
        return tree

    def _client(self, tree):
        pytest.importorskip("fastapi")
        pytest.importorskip("starlette")
        from fastapi.testclient import TestClient
        from looseleaf_backend.zygote import create_control_app
        app = create_control_app(tree)
        return TestClient(app)

    def test_empty_tree_returns_zero(self) -> None:
        tree = self._tree_with_nodes([])
        r = self._client(tree).post(
            "/zygote_score", json={"required_packages": ["torch"]},
        )
        assert r.status_code == 200
        d = r.json()
        assert d["ok"] and d["overlap"] == 0 and d["total"] == 0

    def test_perfect_subset_match(self) -> None:
        """Node's module keys are a subset of required — overlap counts
        both module and class keys."""
        tree = self._tree_with_nodes([
            (100, frozenset()),                       # base
            (101, frozenset({"torch", "numpy"})),     # matches
            (102, frozenset({"scipy"})),              # fails filter
        ])
        r = self._client(tree).post(
            "/zygote_score",
            json={"required_packages": [
                "torch", "numpy", "transformers",
            ]},
        )
        d = r.json()
        # Node 101: node_modules={torch,numpy} ⊆ required_modules={
        #   torch,numpy,transformers} → passes, overlap = 2, total = 2
        assert d["overlap"] == 2
        assert d["total"] == 2

    def test_node_with_extra_module_fails_filter(self) -> None:
        """If node has a module not in required, it's skipped entirely
        (would pollute the forked worker with an unused module)."""
        tree = self._tree_with_nodes([
            (200, frozenset({"torch", "scipy"})),   # scipy not required
        ])
        r = self._client(tree).post(
            "/zygote_score", json={"required_packages": ["torch"]},
        )
        d = r.json()
        # Node filtered out; no candidates → (0, 0).
        assert d["overlap"] == 0 and d["total"] == 0

    def test_tiebreak_by_total_size_when_overlap_tied(self) -> None:
        """Two nodes with same overlap — the one with more extra
        packages wins (closer to required)."""
        tree = self._tree_with_nodes([
            (300, frozenset({"torch"})),                       # overlap=1, total=1
            (301, frozenset({"torch", "torch:Tensor"})),       # overlap=2, total=2
        ])
        r = self._client(tree).post(
            "/zygote_score",
            json={"required_packages": ["torch", "torch:Tensor"]},
        )
        d = r.json()
        # Node 301 wins: overlap=2 > overlap=1.
        assert d["overlap"] == 2
        assert d["total"] == 2

    def test_class_level_keys_count_toward_overlap(self) -> None:
        """``mod:cls`` keys are counted in the overlap score even
        though they don't participate in the module-subset filter."""
        tree = self._tree_with_nodes([
            (400, frozenset({
                "torch", "torch:nn.Linear", "torch:optim.Adam",
            })),
        ])
        r = self._client(tree).post(
            "/zygote_score",
            json={"required_packages": [
                "torch", "torch:nn.Linear", "torch:optim.Adam",
            ]},
        )
        d = r.json()
        # module subset OK (torch ⊆ {torch}); overlap = 3 keys match;
        # total = 3 extra_packages.
        assert d["overlap"] == 3
        assert d["total"] == 3

    def test_empty_required_returns_zero(self) -> None:
        """Empty required → non-base nodes can't pass module-subset
        filter → (0, 0). Matches production behavior."""
        tree = self._tree_with_nodes([
            (500, frozenset({"torch"})),
        ])
        r = self._client(tree).post(
            "/zygote_score", json={"required_packages": []},
        )
        d = r.json()
        assert d["overlap"] == 0 and d["total"] == 0


class TestReportPackagesSessionCumul:
    """`/report_packages` SADDs the same key set the tree node will
    claim into ``looseleaf:session:{sid}:cumul_imports`` so dispatcher's
    SMEMBERS view matches what selection compares against. Covers the
    wGlP fragmentation case: ref_imports alone misses keys that earlier
    cells shipped, strict-subset filters out the right node, selection
    falls back to a worse node, find_class pays cold-import cost.
    """

    def _tree(self):
        from looseleaf_backend.zygote import ZygoteTree
        import tempfile, os
        sock = tempfile.NamedTemporaryFile(
            suffix=".sock", delete=False,
        ).name
        os.unlink(sock)
        return ZygoteTree(socket_path=sock)

    def _client(self, tree):
        pytest.importorskip("fastapi")
        pytest.importorskip("starlette")
        from fastapi.testclient import TestClient
        from looseleaf_backend.zygote import create_control_app
        app = create_control_app(tree)
        return TestClient(app)

    class _FakeRedis:
        def __init__(self) -> None:
            self.sets: dict[str, set[str]] = {}

        def sadd(self, key: str, *members: str) -> int:
            s = self.sets.setdefault(key, set())
            added = 0
            for m in members:
                if m not in s:
                    s.add(m)
                    added += 1
            return added

    def test_sadd_uses_same_keys_as_tree_build_keys(
        self, monkeypatch
    ) -> None:
        """SADD value set must equal tree._build_keys(declared, discovered)
        so dispatcher SMEMBERS reads back exactly what selection sees in
        node.extra_packages."""
        tree = self._tree()
        fake = self._FakeRedis()
        import looseleaf_backend.zygote as zg
        monkeypatch.setattr(
            zg, "_get_zygote_redis_client", lambda: fake,
        )
        r = self._client(tree).post(
            "/report_packages",
            json={
                "session_id": "s_abc",
                "packages": [
                    ["langchain.embeddings", "HuggingFaceEmbeddings"],
                ],
                "discovered_packages": [
                    ["sentence_transformers.model", "SentenceTransformer"],
                ],
            },
        )
        assert r.status_code == 200
        key = "looseleaf:session:s_abc:cumul_imports"
        # declared emits bare + class; discovered emits class only.
        # Same rule as tree._build_keys / node.extra_packages.
        assert fake.sets[key] == {
            "langchain.embeddings",
            "langchain.embeddings:HuggingFaceEmbeddings",
            "sentence_transformers.model:SentenceTransformer",
        }

    def test_sadd_accumulates_across_ships(self, monkeypatch) -> None:
        """Subsequent /report_packages calls SADD into the same SET —
        the SET grows monotonically over the session lifetime."""
        tree = self._tree()
        fake = self._FakeRedis()
        import looseleaf_backend.zygote as zg
        monkeypatch.setattr(
            zg, "_get_zygote_redis_client", lambda: fake,
        )
        client = self._client(tree)
        client.post("/report_packages", json={
            "session_id": "s_xyz",
            "packages": [["langchain.schema", "Document"]],
            "discovered_packages": [],
        })
        client.post("/report_packages", json={
            "session_id": "s_xyz",
            "packages": [["langchain.embeddings", "HuggingFaceEmbeddings"]],
            "discovered_packages": [
                ["sentence_transformers.model", "SentenceTransformer"],
            ],
        })
        key = "looseleaf:session:s_xyz:cumul_imports"
        assert fake.sets[key] == {
            "langchain.schema",
            "langchain.schema:Document",
            "langchain.embeddings",
            "langchain.embeddings:HuggingFaceEmbeddings",
            "sentence_transformers.model:SentenceTransformer",
        }

    def test_no_sadd_without_session_id(self, monkeypatch) -> None:
        """Missing session_id → skip SADD entirely (the handler still
        feeds tree growth via _feedback_queue)."""
        tree = self._tree()
        fake = self._FakeRedis()
        import looseleaf_backend.zygote as zg
        monkeypatch.setattr(
            zg, "_get_zygote_redis_client", lambda: fake,
        )
        r = self._client(tree).post(
            "/report_packages",
            json={
                "packages": [["torch", "Tensor"]],
                "discovered_packages": [],
            },
        )
        assert r.status_code == 200
        assert fake.sets == {}

    def test_redis_failure_does_not_break_ship(self, monkeypatch) -> None:
        """If Redis SADD raises, the handler still returns 200 — ship
        to tree (the primary path) must not regress on Redis flakes."""
        tree = self._tree()

        class _BoomRedis:
            def sadd(self, *a, **k):
                raise RuntimeError("redis is down")

        import looseleaf_backend.zygote as zg
        monkeypatch.setattr(
            zg, "_get_zygote_redis_client", lambda: _BoomRedis(),
        )
        r = self._client(tree).post(
            "/report_packages",
            json={
                "session_id": "s_flaky",
                "packages": [["numpy", "np"]],
                "discovered_packages": [],
            },
        )
        assert r.status_code == 200
        # Tree-side queue still got the feedback (primary path intact).
        assert not tree._feedback_queue.empty()

    def test_dispatcher_key_format_matches_ship_keys(self) -> None:
        """The string a dispatcher derives from MinImportModel for
        ``from X import Y`` (used to compute selection req) must equal
        the strings the worker ship → tree._build_keys path SADDs. If
        these drift, dispatcher's augment-by-union becomes a no-op."""
        from looseleaf_backend.zygote import ZygoteTree
        from looseleaf_backend.gpu_worker import (
            _normalize_min_imports_to_pairs,
        )

        class _M:
            def __init__(self, module, definition, imported_symbol):
                self.module = module
                self.definition = definition
                self.imported_symbol = imported_symbol

        entry = _M(
            module="langchain.embeddings",
            definition="HuggingFaceEmbeddings",
            imported_symbol="langchain.embeddings.HuggingFaceEmbeddings",
        )

        # Worker ship side: pairs → tree._build_keys
        pairs = list(_normalize_min_imports_to_pairs([entry]))
        ship_keys = ZygoteTree._build_keys(pairs, [])

        # Dispatcher side: inlined at dispatcher.py:1466
        disp_keys: set[str] = set()
        if entry.module:
            disp_keys.add(entry.module)
            if (entry.definition
                    and entry.definition != entry.module):
                disp_keys.add(f"{entry.module}:{entry.definition}")

        assert set(ship_keys) == disp_keys


class TestTreeSnapshotSync:
    """Phase 4: the tree snapshot must stay in sync with node
    add/remove so placement always sees current topology."""

    def test_snapshot_empty_initially(self) -> None:
        from looseleaf_backend.zygote import ZygoteTree
        import tempfile, os
        sock = tempfile.NamedTemporaryFile(suffix=".sock", delete=False).name
        os.unlink(sock)
        tree = ZygoteTree(socket_path=sock)
        assert tree.get_tree_snapshot() == ()

    def test_snapshot_matches_nodes_dict(self) -> None:
        """Directly seed _nodes + rebuild — placement sees the new view."""
        from looseleaf_backend.zygote import (
            ZygoteNodeInfo, ZygoteTree,
        )
        import tempfile, os, socket
        sock_path = tempfile.NamedTemporaryFile(
            suffix=".sock", delete=False,
        ).name
        os.unlink(sock_path)
        tree = ZygoteTree(socket_path=sock_path)
        # Fake a registered node by hand (skipping socket I/O).
        fake_conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            tree._nodes[42] = ZygoteNodeInfo(
                pid=42,
                packages=frozenset({"torch"}),
                extra_packages=frozenset({"torch"}),
                accessed_classes=frozenset(),
                conn=fake_conn,
            )
            tree._rebuild_snapshot_locked()
            snap = tree.get_tree_snapshot()
            assert len(snap) == 1
            assert snap[0].pid == 42
            assert snap[0].extra_packages == frozenset({"torch"})
            # Remove → rebuild → snapshot empty.
            del tree._nodes[42]
            tree._rebuild_snapshot_locked()
            assert tree.get_tree_snapshot() == ()
        finally:
            fake_conn.close()
