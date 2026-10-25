# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
from __future__ import annotations

import sys
from pathlib import Path

import pytest

from looseleaf_backend.package_layer import (
    PackagePoolManager,
    mount_package_pool,
)
from looseleaf_backend.zygote import (
    _DEFAULT_PRELOAD,
    _resolve_base_packages,
)


def _make_pool(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "site-packages").mkdir(exist_ok=True)
    return root


@pytest.fixture(autouse=True)
def _reset_pool_singleton() -> None:
    PackagePoolManager._instance = None
    yield
    PackagePoolManager._instance = None


class TestPackagePoolManager:
    def test_mount_pool_inserts_into_sys_path(self, tmp_path: Path) -> None:
        pool_root = _make_pool(tmp_path / "package-pool")
        pool_path = str(pool_root / "site-packages")
        manager = PackagePoolManager(pool_root=str(pool_root))

        assert pool_path not in sys.path
        assert manager.mount_pool() == [pool_path]
        assert pool_path in sys.path
        assert manager.is_mounted

        sys.path.remove(pool_path)

    def test_mount_pool_is_idempotent(self, tmp_path: Path) -> None:
        pool_root = _make_pool(tmp_path / "package-pool")
        pool_path = str(pool_root / "site-packages")
        manager = PackagePoolManager(pool_root=str(pool_root))

        assert manager.mount_pool() == [pool_path]
        assert manager.mount_pool() == []
        assert sys.path.count(pool_path) == 1

        sys.path.remove(pool_path)

    def test_mount_pool_no_site_packages_dir(self, tmp_path: Path) -> None:
        # pool_root exists but site-packages/ does not — mount should
        # log a warning and return [] without touching sys.path.
        pool_root = tmp_path / "package-pool"
        pool_root.mkdir(parents=True)
        manager = PackagePoolManager(pool_root=str(pool_root))

        assert manager.mount_pool() == []
        assert not manager.is_mounted

    def test_module_level_mount_uses_singleton(self, tmp_path: Path) -> None:
        pool_root = _make_pool(tmp_path / "package-pool")
        pool_path = str(pool_root / "site-packages")
        PackagePoolManager._instance = PackagePoolManager(
            pool_root=str(pool_root)
        )

        assert mount_package_pool() == [pool_path]
        assert mount_package_pool() == []  # idempotent via singleton

        sys.path.remove(pool_path)

    def test_mount_pool_propagates_to_pythonpath(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Subprocesses started by pool packages (vllm._run_in_subprocess,
        # accelerate notebook_launcher, multiprocessing.spawn, ...) get a
        # fresh Python interpreter whose sys.path is built from PYTHONPATH
        # + builtin site-packages. sys.path.insert mutations don't cross
        # that boundary, so mount_pool must also write PYTHONPATH for
        # subprocess imports to find pool-only packages.
        import os

        monkeypatch.delenv("PYTHONPATH", raising=False)
        pool_root = _make_pool(tmp_path / "package-pool")
        pool_path = str(pool_root / "site-packages")
        manager = PackagePoolManager(pool_root=str(pool_root))

        manager.mount_pool()
        assert pool_path in os.environ.get("PYTHONPATH", "").split(os.pathsep)

        sys.path.remove(pool_path)

    def test_mount_pool_prepends_to_existing_pythonpath(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import os

        pre_existing = "/some/other/path"
        monkeypatch.setenv("PYTHONPATH", pre_existing)
        pool_root = _make_pool(tmp_path / "package-pool")
        pool_path = str(pool_root / "site-packages")
        manager = PackagePoolManager(pool_root=str(pool_root))

        manager.mount_pool()
        # Pool prepended so it wins resolution (mirrors sys.path.insert(0)).
        assert os.environ["PYTHONPATH"] == f"{pool_path}{os.pathsep}{pre_existing}"

        sys.path.remove(pool_path)

    def test_mount_pool_pythonpath_idempotent(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import os

        monkeypatch.delenv("PYTHONPATH", raising=False)
        pool_root = _make_pool(tmp_path / "package-pool")
        pool_path = str(pool_root / "site-packages")
        manager = PackagePoolManager(pool_root=str(pool_root))

        manager.mount_pool()
        manager.mount_pool()  # second call short-circuits
        # Pool path must appear exactly once in PYTHONPATH.
        parts = os.environ.get("PYTHONPATH", "").split(os.pathsep)
        assert parts.count(pool_path) == 1

        sys.path.remove(pool_path)

    def test_mount_pool_propagates_bin_to_path(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Pool-bundled CLI binaries (ninja, cmake, ...) sit in
        # <pool>/site-packages/bin/. flashinfer's JIT calls
        # ``subprocess.run('ninja', ...)`` — ``shutil.which('ninja')``
        # walks PATH, which won't include the pool's bin/ unless mount
        # exports it. v10 L12 ``FileNotFoundError: ... 'ninja'`` was
        # exactly this gap.
        import os

        monkeypatch.delenv("PATH", raising=False)
        pool_root = _make_pool(tmp_path / "package-pool")
        bin_dir = pool_root / "site-packages" / "bin"
        bin_dir.mkdir()
        pool_path = str(pool_root / "site-packages")
        bin_str = str(bin_dir)
        manager = PackagePoolManager(pool_root=str(pool_root))

        manager.mount_pool()
        assert bin_str in os.environ.get("PATH", "").split(os.pathsep)

        sys.path.remove(pool_path)

    def test_mount_pool_path_skipped_when_no_bin(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # If the pool was built without console-script packages there's
        # no site-packages/bin/. mount_pool must not invent an entry —
        # adding a non-existent dir to PATH is harmless but noisy in
        # diagnostics ("which" reports stale paths).
        import os

        sentinel = "/sentinel/path"
        monkeypatch.setenv("PATH", sentinel)
        pool_root = _make_pool(tmp_path / "package-pool")
        pool_path = str(pool_root / "site-packages")
        manager = PackagePoolManager(pool_root=str(pool_root))

        manager.mount_pool()
        # PATH must be untouched when bin/ doesn't exist.
        assert os.environ["PATH"] == sentinel

        sys.path.remove(pool_path)

    def test_mount_pool_path_idempotent(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import os

        monkeypatch.delenv("PATH", raising=False)
        pool_root = _make_pool(tmp_path / "package-pool")
        bin_dir = pool_root / "site-packages" / "bin"
        bin_dir.mkdir()
        pool_path = str(pool_root / "site-packages")
        bin_str = str(bin_dir)
        manager = PackagePoolManager(pool_root=str(pool_root))

        manager.mount_pool()
        manager.mount_pool()  # second call short-circuits
        parts = os.environ.get("PATH", "").split(os.pathsep)
        assert parts.count(bin_str) == 1

        sys.path.remove(pool_path)


class TestZygotePreloadExtra:
    def test_resolve_base_packages_can_override_defaults(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(
            "LOOSELEAF_ZYGOTE_PRELOAD_BASE",
            "numpy,trl,bitsandbytes",
        )

        base_packages = _resolve_base_packages()

        assert base_packages == ["numpy", "trl", "bitsandbytes"]

    def test_resolve_base_packages_appends_unique_extras(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(
            "LOOSELEAF_ZYGOTE_PRELOAD_EXTRA",
            "bitsandbytes, torch, trl",
        )

        base_packages = _resolve_base_packages()

        assert base_packages[: len(_DEFAULT_PRELOAD)] == _DEFAULT_PRELOAD
        assert "bitsandbytes" in base_packages
        assert "trl" in base_packages
        assert base_packages.count("torch") == 1

    def test_resolve_base_packages_appends_extra_to_custom_base(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(
            "LOOSELEAF_ZYGOTE_PRELOAD_BASE",
            "numpy,trl",
        )
        monkeypatch.setenv(
            "LOOSELEAF_ZYGOTE_PRELOAD_EXTRA",
            "bitsandbytes,trl",
        )

        base_packages = _resolve_base_packages()

        assert base_packages == ["numpy", "trl", "bitsandbytes"]
