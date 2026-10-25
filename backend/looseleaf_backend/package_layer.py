# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""Shared package-pool mount for serverless workers.

Pool layout:

    package-pool/
      site-packages/      <- bind-mounted into containers,
                             inserted into sys.path at startup

Both CPU and GPU workers mount the pool unconditionally during startup
(``cpu_worker.py`` ``_on_startup``, ``gpu_worker.py`` worker bootstrap).
Once mounted, ``import datasets`` works exactly like in the base
container — the pool is a transparent extension of the import path.
The worker's available packages are ``base ∪ pool``, with pool entries
taking precedence (``sys.path.insert(0)``).

There is no longer a ``manifest.json`` gate. Earlier revisions tried to
mount only when a cell's ``min_imports`` named a manifest-listed
package; that turned out to be wrong because pip transitive
dependencies (e.g. ``datasets`` pulled in by ``evaluate``) live in the
pool but never appear in the manifest, so cells using them hit
``ModuleNotFoundError`` even though the package was physically present.
"""
from __future__ import annotations

import logging
import os
import sys
import threading
from pathlib import Path
from typing import Optional

LOGGER = logging.getLogger("looseleaf.package_layer")


class PackagePoolManager:
    """Singleton manager for the shared package pool."""

    # Absolute container-side default, matching the spawner's -e
    # LOOSELEAF_PACKAGE_POOL_PATH (a cwd-relative "./package-pool"
    # resolved differently per process — 13-C/14-C).
    DEFAULT_POOL_ROOT = "/app/package-pool"

    _instance: Optional["PackagePoolManager"] = None
    _lock = threading.Lock()

    def __init__(self, pool_root: Optional[str] = None) -> None:
        root = (
            pool_root
            or os.getenv("LOOSELEAF_PACKAGE_POOL_PATH")
            or self.DEFAULT_POOL_ROOT
        )
        self._pool_root = Path(root)
        self._site_packages = self._pool_root / "site-packages"
        self._pool_mounted = False
        self._mount_lock = threading.Lock()

    @classmethod
    def get_instance(cls) -> "PackagePoolManager":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def mount_pool(self) -> list[str]:
        """Insert pool ``site-packages`` into ``sys.path``, propagate to
        ``PYTHONPATH``, and add the pool's bundled ``bin/`` to ``PATH``.
        Idempotent.

        Why also PYTHONPATH (not just sys.path): ``sys.path.insert`` only
        affects the current Python interpreter. Subprocesses spawned via
        ``subprocess.run([sys.executable, "-m", ...])`` start a fresh
        interpreter whose sys.path is built from PYTHONPATH + builtin
        site-packages — they do NOT inherit the parent's runtime
        sys.path mutations. vLLM's
        ``vllm.model_executor.models.registry._run_in_subprocess`` is the
        smoking gun: it forks a subprocess to introspect model classes,
        the subprocess can't ``import vllm`` because pool isn't on its
        sys.path, and the outer cell sees a misleading
        ``ValidationError: Model architectures [...] failed to be
        inspected``. Other pool packages with the same pattern: torch
        distributed launchers, accelerate notebook_launcher,
        multiprocessing.spawn-based code. Writing PYTHONPATH at mount
        time closes the gap once for all such call sites.

        Why also PATH: ``pip install ninja`` (and friends) ships a
        precompiled binary under ``<pool>/site-packages/bin/ninja``
        (the dist-info RECORD lists ``../../bin/ninja`` relative to
        ``site-packages/ninja/``). When flashinfer's JIT path
        (``flashinfer.jit.cpp_ext.run_ninja`` → ``subprocess.run('ninja',
        ...)``) needs that binary, ``shutil.which('ninja')`` walks PATH —
        which doesn't include the pool's bin dir unless we add it.
        Without this, vLLM's v1 sampler crashes during EngineCore
        ``profile_run`` with ``FileNotFoundError: [Errno 2] No such file
        or directory: 'ninja'`` even though ``ninja`` (the pip package)
        is in the pool. Same pattern would apply to any future
        pool-bundled CLI (cmake, ldd helpers, etc.).
        """
        with self._mount_lock:
            if self._pool_mounted:
                return []
            if not self._site_packages.exists():
                LOGGER.warning(
                    "Package pool site-packages missing: %s",
                    self._site_packages,
                )
                return []
            pool_path = str(self._site_packages)
            if pool_path not in sys.path:
                sys.path.insert(0, pool_path)
            # Propagate to subprocess env. Prepend so the pool wins over
            # any pre-existing entries (mirrors the sys.path.insert(0)
            # ordering above).
            existing = os.environ.get("PYTHONPATH", "")
            existing_parts = existing.split(os.pathsep) if existing else []
            if pool_path not in existing_parts:
                os.environ["PYTHONPATH"] = (
                    f"{pool_path}{os.pathsep}{existing}" if existing else pool_path
                )
            # Pool-bundled CLI binaries (ninja, cmake, ...): pip puts them
            # in ``<pool>/site-packages/bin/``. Only export PATH if that
            # dir actually exists (some pool builds may not ship any
            # console scripts).
            bin_path = self._site_packages / "bin"
            if bin_path.is_dir():
                bin_str = str(bin_path)
                existing_path = os.environ.get("PATH", "")
                existing_path_parts = (
                    existing_path.split(os.pathsep) if existing_path else []
                )
                if bin_str not in existing_path_parts:
                    os.environ["PATH"] = (
                        f"{bin_str}{os.pathsep}{existing_path}"
                        if existing_path else bin_str
                    )
            self._pool_mounted = True
            LOGGER.info("Mounted package pool: %s", pool_path)
            return [pool_path]

    @property
    def pool_root(self) -> Path:
        return self._pool_root

    @property
    def site_packages(self) -> Path:
        return self._site_packages

    @property
    def is_mounted(self) -> bool:
        return self._pool_mounted


def mount_package_pool() -> list[str]:
    """Mount the shared package pool into ``sys.path``. Idempotent."""
    return PackagePoolManager.get_instance().mount_pool()
