# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""ZygoteWorkerManager for zygote-backed GPU workers.

Instead of `docker run`, this manager sends HTTP requests to a running
Zygote process which forks pre-loaded worker processes.

Implements the GPU worker manager interface expected by RedisGpuPool:
  - start_container(gpu_device, host_port, container_port, container_name) -> Optional[str]
  - stop_container(container_id) -> None
  - generate_container_name() -> str
  - from_env() -> ZygoteWorkerManager

RedisGpuPool accepts any object with this start/stop/generate-name interface via
the ``container_manager`` parameter.
"""
from __future__ import annotations

import json
import logging
import os
import time
import urllib.error
import urllib.request
from typing import Optional

logger = logging.getLogger("looseleaf.zygote_pool")


class ZygoteWorkerManager:
    """Manages GPU workers via a Zygote process (fork-based).

    The Zygote process pre-loads ML packages and forks workers on demand.
    Workers inherit sys.modules from the Zygote, eliminating import overhead.

    Parameters
    ----------
    zygote_url : str
        Base URL of the Zygote control plane (e.g., "http://127.0.0.1:8999").
    name_prefix : str
        Prefix for generated container names.
    timeout : float
        HTTP request timeout in seconds.
    """

    def __init__(
        self,
        *,
        zygote_url: str,
        name_prefix: str = "looseleaf-zygote",
        timeout: float = 30.0,
        data_root: str = "",
        mount_config: dict[str, list[str]] | None = None,
        host_id: str = "default",
    ) -> None:
        self._zygote_url = zygote_url.rstrip("/")
        self._name_prefix = name_prefix
        self._timeout = timeout
        # Map container_id (str(pid)) -> pid for stop_container
        self._pid_map: dict[str, int] = {}
        # Set by dispatcher before acquire(), used by start_container()
        # to tell the zygote tree which packages the worker needs.
        self._pending_required_packages: list[str] = []
        # Per-session data mounts (set before start_container, consumed by it)
        self._pending_data_mounts: list[list[str]] = []
        # Data root: base path containing dataset directories (e.g. data/kaggle_input/)
        self._data_root: str = data_root
        # Competition → dataset names mapping (from mount_config.json)
        self._mount_config: dict[str, list[str]] = mount_config or {}
        # Cross-machine: which GPU host this manager drives. Forwarded to
        # the zygote on /spawn so the forked child exports the right
        # LOOSELEAF_HOST_ID.
        self._host_id: str = host_id

    @classmethod
    def from_env(cls) -> ZygoteWorkerManager:
        """Create from environment variables.

        Env vars:
            LOOSELEAF_ZYGOTE_URL: Required. Zygote control plane URL.
            LOOSELEAF_ZYGOTE_NAME_PREFIX: Container name prefix.
            LOOSELEAF_ZYGOTE_TIMEOUT: HTTP timeout seconds.
            LOOSELEAF_DATA_ROOT: Base path containing dataset dirs
                (e.g. /abs/path/data/kaggle_input).
            LOOSELEAF_MOUNT_CONFIG: Path to mount_config.json mapping
                competition names to dataset directory lists.
        """
        url = os.getenv("LOOSELEAF_ZYGOTE_URL")
        if not url:
            raise RuntimeError("LOOSELEAF_ZYGOTE_URL is required")
        prefix = os.getenv(
            "LOOSELEAF_ZYGOTE_NAME_PREFIX",
            "looseleaf-zygote",
        )
        timeout = float(os.getenv("LOOSELEAF_ZYGOTE_TIMEOUT", "30"))

        # Per-session data isolation
        data_root = os.getenv("LOOSELEAF_DATA_ROOT", "")
        mount_config: dict[str, list[str]] = {}
        config_path = os.getenv("LOOSELEAF_MOUNT_CONFIG", "")
        if config_path and not os.path.isfile(config_path):
            logger.warning(
                "LOOSELEAF_MOUNT_CONFIG set but no file at %s — "
                "sessions get NO data mounts", config_path,
            )
        if config_path and os.path.isfile(config_path):
            try:
                with open(config_path) as f:
                    mount_config = json.load(f)
                logger.info(
                    "Loaded mount config: %d competitions from %s",
                    len(mount_config), config_path,
                )
            except Exception:
                logger.warning(
                    "Failed to load mount config from %s",
                    config_path, exc_info=True,
                )

        host_id = os.getenv("LOOSELEAF_HOST_ID", "default")
        return cls(
            zygote_url=url,
            name_prefix=prefix,
            timeout=timeout,
            data_root=data_root,
            mount_config=mount_config,
            host_id=host_id,
        )

    def set_required_packages(self, packages: list[str]) -> None:
        """Set required packages for the next start_container() call.

        Called by the dispatcher before pool.acquire() so the zygote tree
        knows which packages the worker needs. The value is consumed
        (cleared) by start_container().
        """
        self._pending_required_packages = packages

    def set_session_data_mounts(self, session_id: str) -> None:
        """Build per-session data mounts from session_id.

        Extracts the competition name from the session_id prefix (convention:
        session_id = "{competition}_{random}") and looks up the mount config
        to determine which dataset directories to bind-mount.

        Each mount entry: [data_root/dataset_name, /kaggle/input/dataset_name]

        Called by the dispatcher before pool.acquire(). Consumed (cleared) by
        start_container().
        """
        self._pending_data_mounts = []
        if not self._data_root or not self._mount_config:
            return

        # Match session_id prefix against known competition names
        # Try longest match first to avoid ambiguity
        matched_comp = ""
        for comp_name in sorted(self._mount_config, key=len, reverse=True):
            if session_id.startswith(comp_name):
                matched_comp = comp_name
                break

        if not matched_comp:
            logger.debug(
                "No mount config match for session_id=%s", session_id,
            )
            return

        datasets = self._mount_config[matched_comp]
        mounts: list[list[str]] = []
        for ds in datasets:
            host_path = os.path.join(self._data_root, ds)
            if not os.path.isdir(host_path):
                logger.warning(
                    "Dataset dir not found: %s (competition=%s)",
                    host_path, matched_comp,
                )
                continue
            mounts.append([host_path, f"/kaggle/input/{ds}"])

        self._pending_data_mounts = mounts
        logger.info(
            "Session %s: competition=%s, %d data mounts",
            session_id, matched_comp, len(mounts),
        )

    def generate_container_name(self) -> str:
        """Generate a unique container name."""
        return f"{self._name_prefix}-{int(time.time() * 1000)}"

    def start_container(
        self,
        *,
        gpu_device: Optional[str] = None,
        host_port: Optional[int] = None,
        container_port: Optional[int] = None,
        container_name: Optional[str] = None,
        required_packages: Optional[list[str]] = None,
    ) -> Optional[str]:
        """Start a worker by requesting a fork from the Zygote.

        Returns a container_id (str(pid)) or None on failure.
        This is compatible with RedisGpuPool which uses container_id as
        an opaque string.

        Parameters
        ----------
        required_packages : list[str], optional
            Packages the worker needs (from get_min_imports).
            Used by the zygote tree to select the best node.
            If None, uses base node's packages (backward compatible).
        """
        name = container_name or self.generate_container_name()
        # The worker binds to host_port (Zygote and workers share the
        # same network namespace in the container)
        port = host_port or container_port or 9000
        device = gpu_device or "0"

        # Use explicit required_packages if provided, else consume pending
        pkgs = required_packages or self._pending_required_packages
        self._pending_required_packages = []  # consumed

        # Consume per-session data mounts
        data_mounts = self._pending_data_mounts
        self._pending_data_mounts = []  # consumed

        payload = json.dumps({
            "device": device,
            "port": port,
            "session_id": "",  # Set later by pool
            "container_name": name,
            "required_packages": pkgs,
            "data_mounts": data_mounts,
            "host_id": self._host_id,
        }).encode()

        url = f"{self._zygote_url}/spawn"
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        start_ts = time.time()
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                result = json.loads(resp.read())
        except (urllib.error.URLError, OSError) as exc:
            elapsed = time.time() - start_ts
            logger.warning(
                "Zygote spawn failed: url=%s elapsed=%.3fs error=%s",
                url, elapsed, exc,
            )
            return None

        elapsed = time.time() - start_ts
        if not result.get("ok"):
            logger.warning(
                "Zygote spawn rejected: %s elapsed=%.3fs",
                result, elapsed,
            )
            return None

        pid = result["pid"]
        container_id = str(pid)
        self._pid_map[container_id] = pid

        # Store node info for eval stats (read by gpu_worker on first cell)
        node_packages = result.get("node_packages", 0)
        node_created = result.get("node_created", False)
        self._last_node_packages = node_packages
        self._last_node_created = node_created

        logger.info(
            "Zygote worker spawned: name=%s pid=%d port=%d device=%s elapsed=%.3fs node_pkgs=%d node_created=%s",
            name, pid, port, device, elapsed, node_packages, node_created,
        )
        return container_id

    def stop_container(self, container_id: str) -> None:
        """Stop a worker by sending kill to the Zygote."""
        pid = self._pid_map.pop(container_id, None)
        if pid is None:
            # Try parsing container_id as pid directly
            try:
                pid = int(container_id)
            except (ValueError, TypeError):
                logger.warning(
                    "Cannot stop container: unknown id=%s", container_id
                )
                return

        payload = json.dumps({"pid": pid}).encode()
        url = f"{self._zygote_url}/kill"
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                result = json.loads(resp.read())
            logger.info(
                "Zygote worker killed: pid=%d result=%s",
                pid, result,
            )
        except (urllib.error.URLError, OSError) as exc:
            logger.warning(
                "Zygote kill failed: pid=%d error=%s", pid, exc,
            )

    def get_zygote_score(
        self, required_packages: list[str], timeout: float = 1.0,
    ) -> tuple[int, int]:
        """Phase 4 placement probe: ask this host's zygote root for the
        best ``(overlap, total)`` score across its tree. Uses the
        lock-free snapshot the tree maintains, so the zygote's main
        lock (held during fork + import) never blocks placement.

        On any error (host down, HTTP error, timeout) returns ``(0, 0)``
        so the caller ranks this host as base-tier rather than crashing
        placement. Placement is advisory — worst case is a suboptimal
        pick, not a failed spawn.
        """
        payload = json.dumps(
            {"required_packages": list(required_packages)}
        ).encode()
        url = f"{self._zygote_url}/zygote_score"
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read())
            if not data.get("ok"):
                return (0, 0)
            return (int(data.get("overlap", 0)), int(data.get("total", 0)))
        except (urllib.error.URLError, OSError, ValueError):
            return (0, 0)
