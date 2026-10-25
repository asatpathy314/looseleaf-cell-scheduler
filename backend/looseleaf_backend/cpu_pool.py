# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
from __future__ import annotations

import logging
import os
import shlex
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Any, Iterable, Optional

LOGGER = logging.getLogger(__name__)


def _require_host_id() -> str:
    """LOOSELEAF_HOST_ID is required — a silent "default" would scope
    every Redis key to a phantom host (09-config-contract 1.4: delete
    the divergent silent defaults; host_agent is the pattern)."""
    hid = os.getenv("LOOSELEAF_HOST_ID", "").strip()
    if not hid:
        raise RuntimeError(
            "LOOSELEAF_HOST_ID is required (set by bringup scripts / "
            "the zygote fork; see docs/design/09-config-contract.md)"
        )
    return hid


@dataclass(frozen=True)
class CpuPoolConfig:
    prefix: str = "looseleaf:cpu"
    worker_host: str = "127.0.0.1"
    container_port: int = 9100
    worker_ports: tuple[int, ...] = ()
    # Cross-machine: host_id scopes pool-internal keys (pool/container/lease)
    # so multiple hosts on the same Redis do not collide. Session keys
    # remain cross-host.
    host_id: str = "default"
    # If set, this pool represents a REMOTE CPU host: looseleaf-server
    # cannot docker-run there directly, so acquire/release go through
    # the remote HostAgent's HTTP RPC. If empty (the looseleaf-server's
    # own host), acquire/release use the local CpuContainerManager.
    host_agent_url: str = ""


class CpuContainerManager:
    def __init__(
        self,
        *,
        image: str,
        run_args: list[str],
        name_prefix: str = "looseleaf-cpu",
    ) -> None:
        self._image = image
        self._run_args = run_args
        self._name_prefix = name_prefix
        self._has_publish_arg = any(
            arg in {"-p", "--publish", "-P"}
            or arg.startswith("-p")
            or arg.startswith("--publish=")
            for arg in run_args
        )

    @classmethod
    def from_env(cls) -> CpuContainerManager:
        image = os.getenv("LOOSELEAF_CPU_IMAGE")
        if not image:
            raise RuntimeError("LOOSELEAF_CPU_IMAGE is required")
        run_args_raw = os.getenv("LOOSELEAF_CPU_DOCKER_ARGS", "")
        run_args = shlex.split(run_args_raw) if run_args_raw else []
        _hid = os.getenv("LOOSELEAF_HOST_ID", "").strip()
        name_prefix = os.getenv(
            "LOOSELEAF_CPU_CONTAINER_PREFIX",
            # Host-scoped default, matching start_cpu_agent.sh — a bare
            # "looseleaf-cpu" prefix made release-by-prefix and the
            # agent's cleanup disagree about which containers are ours
            # (19-A6).
            f"looseleaf-cpu-{_hid}" if _hid else "looseleaf-cpu",
        )
        return cls(image=image, run_args=run_args, name_prefix=name_prefix)

    def start_container(
        self,
        *,
        host_port: Optional[int] = None,
        container_port: Optional[int] = None,
    ) -> Optional[tuple[str, str]]:
        name = f"{self._name_prefix}-{int(time.time() * 1000)}"
        cmd = [
            "docker",
            "run",
            "-d",
            "--name",
            name,
        ]
        if (
            not self._has_publish_arg
            and host_port is not None
            and container_port is not None
        ):
            cmd.extend(["-p", f"{host_port}:{container_port}"])
        cmd.extend(["-e", f"LOOSELEAF_CPU_CONTAINER_NAME={name}"])
        # Mount shared package pool directory for dynamic imports.
        pool_host_path = os.getenv("LOOSELEAF_PACKAGE_POOL_HOST_PATH")
        pool_container_path = os.getenv(
            "LOOSELEAF_PACKAGE_POOL_PATH",
            "/app/package-pool",
        )
        if pool_host_path:
            cmd.extend(["-v", f"{pool_host_path}:{pool_container_path}:ro"])
            cmd.extend(
                [
                    "-e",
                    (
                        "LOOSELEAF_PACKAGE_POOL_PATH="
                        f"{pool_container_path}"
                    ),
                ]
            )
        env_passthrough = [
            "LOOSELEAF_STATE_STORE",
            "LOOSELEAF_REDIS_URL",
            "LOOSELEAF_OBJECT_STORE",
            "LOOSELEAF_RAY_ADDRESS",
            "LOOSELEAF_RAY_NAMESPACE",
            "LOOSELEAF_RAY_REF_STORE_NAME",
            "LOOSELEAF_RAY_GET_TIMEOUT_SECONDS",
            "LOOSELEAF_CPU_CONTAINER_NAME",
            "LOOSELEAF_CPU_READY_TTL_SECONDS",
            "LOOSELEAF_CPU_CONTAINER_PORT",
            # Cross-machine: tells the worker which host it's on so its
            # _publish_ready writes to the right host-scoped Redis keys.
            "LOOSELEAF_HOST_ID",
            # Phase 3: container-side ``VariableStore()`` reads these
            # to decide where to write ``oob_arena.bin`` /
            # ``oob_arena_layout.json``. They MUST match what the
            # host-side ``ArenaOwnerActor`` reads, otherwise
            # cross-host OOB closure prefetch asks the writer host's
            # actor for layout entries it can't see (writes go to
            # ``/dev/shm/looseleaf_ckpt`` because the env is missing
            # while the actor reads ``/mnt/hugepages/looseleaf_ckpt``).
            # Bug E. The bringup scripts (start_cpu_agent.sh,
            # start_zygote.sh) also pass these via docker -e, but
            # any code path that spawns a CPU container directly
            # through ``CpuContainerManager`` (bypassing HostAgent)
            # depends on this passthrough list.
            "LOOSELEAF_CHECKPOINT_ARENA_DIR",
            "LOOSELEAF_CHECKPOINT_SESSION_DIR",
            # Per-session cell-exec output dir (host bind-mount). The
            # in-container ``execute_cell`` chdir's here. Without this
            # passthrough, the container falls back to ``/tmp/
            # looseleaf_run`` which is container-ephemeral and the host
            # never sees user-written outputs (model.pth etc.).
            "LOOSELEAF_RUN_DIR",
        ]
        for key in env_passthrough:
            value = os.getenv(key)
            if value:
                cmd.extend(["-e", f"{key}={value}"])
        cmd.extend(self._run_args)
        cmd.append(self._image)
        # Optional explicit container command (after the image). Lets a
        # pre-rebuild image (whose baked CMD names another module) run the
        # bind-mounted ``looseleaf_backend`` from PROJECT_ROOT.
        container_cmd = os.getenv("LOOSELEAF_CPU_CONTAINER_CMD", "")
        if container_cmd:
            cmd.extend(shlex.split(container_cmd))
        result = subprocess.run(
            cmd,
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            return None
        container_id = result.stdout.strip()
        if not container_id:
            return None
        return container_id, name

    def stop_container(self, container_id: str) -> None:
        subprocess.run(
            ["docker", "stop", container_id],
            check=False,
            capture_output=True,
            text=True,
        )


class RedisCpuPool:
    def __init__(self, *, redis_client: Any, config: CpuPoolConfig) -> None:
        self._redis = redis_client
        self._config = config

    @classmethod
    def from_env(cls) -> RedisCpuPool:
        """Worker-side constructor: (redis, host_id) only — same
        contract as RedisGpuPool.from_env (09-config-contract 1.2).
        Capacity facts (ports) live in host.json on the registry path.
        """
        from looseleaf_backend._redis import client_from_env

        return cls(
            redis_client=client_from_env(blocking=True),
            config=CpuPoolConfig(
                prefix="looseleaf:cpu",
                host_id=_require_host_id(),
            ),
        )

    # ------------------------------------------------------------------
    # Redis key construction
    #
    # Pool-internal keys (pool:*, container:*, lease:*) are host-scoped
    # so multiple CPU hosts do not collide. Session keys stay cross-host
    # so GPU workers on other hosts can resolve a session's CPU-side URL.
    # ------------------------------------------------------------------

    def _host_scoped(self, suffix: str) -> str:
        return (
            f"{self._config.prefix}:host:{self._config.host_id}:{suffix}"
        )

    def _init_key(self) -> str:
        return self._host_scoped("pool:initialized")

    def _all_key(self) -> str:
        return self._host_scoped("pool:all")

    def _available_port_key(self) -> str:
        return self._host_scoped("pool:ports:available")

    def _session_key(self, session_id: str) -> str:
        return f"{self._config.prefix}:session:{session_id}:cpu"

    def _session_worker_url_key(self, session_id: str) -> str:
        return f"{self._config.prefix}:session:{session_id}:worker_url"

    @staticmethod
    def _session_cpu_home_key(session_id: str) -> str:
        """Key holding which CPU host_id owns this session's worker.

        Cross-host key (no ``:host:`` segment): a session's CPU binding
        must be readable from the looseleaf-server regardless of which CPU
        host actually hosts the container. The format is owned by
        :data:`looseleaf_backend.placement.SESSION_CPU_HOME_KEY_FMT`
        — kept in sync via import.
        """
        from looseleaf_backend.placement import (
            SESSION_CPU_HOME_KEY_FMT,
        )
        return SESSION_CPU_HOME_KEY_FMT.format(sid=session_id)

    def _container_port_key(self, container_id: str) -> str:
        return self._host_scoped(f"container:{container_id}:port")

    def _container_name_key(self, container_id: str) -> str:
        return self._host_scoped(f"container:{container_id}:name")

    def _lease_key(self, container_id: str) -> str:
        return self._host_scoped(f"lease:{container_id}")

    def _spawn_grace_key(self, container_id: str) -> str:
        return self._host_scoped(f"container:{container_id}:spawn_grace")

    def _ready_key(self, container_name: str) -> str:
        return self._host_scoped(f"container:{container_name}:ready")

    def _ready_flag_key(self, container_name: str) -> str:
        return self._host_scoped(f"container:{container_name}:ready_flag")

    def get_container_port(self, container_id: str) -> Optional[int]:
        """Read the worker port bound to a container."""
        raw = self._decode(
            self._redis.get(self._container_port_key(container_id))
        )
        if raw is None:
            return None
        try:
            return int(raw)
        except Exception:
            return None

    @staticmethod
    def _decode(value: Any) -> Optional[str]:
        if value is None:
            return None
        if isinstance(value, bytes):
            return value.decode("utf-8")
        return str(value)

    def initialize_pool(self) -> None:
        if not self._redis.set(self._init_key(), str(time.time()), nx=True):
            return
        if self._config.worker_ports:
            self._redis.rpush(
                self._available_port_key(), *self._config.worker_ports
            )

    def _stamp_legacy_flags(self) -> int:
        """Same migration as the GPU pool: a ready_flag with no TTL is
        pre-lease-epoch debris — stamp the lease TTL so it either gets
        renewed (live owner) or expires into cleanup_expired's reap."""
        from looseleaf_backend._liveness import TTL_SECONDS

        stamped = 0
        pattern = self._host_scoped("container:*:ready_flag")
        for key in self._redis.scan_iter(pattern):
            try:
                if self._redis.ttl(key) == -1:
                    self._redis.expire(key, TTL_SECONDS)
                    stamped += 1
            except Exception:
                continue
        return stamped

    def reconcile_pool(self) -> dict:
        """Bringup-time accounting repair (Batch 2 Phase D): rebuild
        the available port free-list as (expected from host config)
        minus (held by tracked containers). Same contract as the GPU
        pool's reconcile_pool: quiescent bringup only; no-op when this
        pool's config lists no ports (remote-host view).
        """
        expected_ports = [str(p) for p in (self._config.worker_ports or ())]
        if not expected_ports:
            return {"skipped": True}
        in_use_ports: set = set()
        for raw_id in self._redis.smembers(self._all_key()):
            cid = self._decode(raw_id)
            if not cid:
                continue
            port_raw = self._decode(
                self._redis.get(self._container_port_key(cid))
            )
            if port_raw:
                in_use_ports.add(port_raw)
        free_ports = [p for p in expected_ports if p not in in_use_ports]
        before = [
            self._decode(x) for x in self._redis.lrange(
                self._available_port_key(), 0, -1,
            )
        ]
        pipe = self._redis.pipeline()
        pipe.delete(self._available_port_key())
        if free_ports:
            pipe.rpush(self._available_port_key(), *free_ports)
        pipe.set(self._init_key(), str(time.time()))
        pipe.execute()
        stamped = self._stamp_legacy_flags()
        if stamped:
            LOGGER.warning(
                "CPU pool reconcile: stamped lease TTL on %d legacy "
                "persistent ready_flags", stamped,
            )
        if sorted(before) != sorted(free_ports):
            LOGGER.warning(
                "CPU pool reconciled: available ports %s -> %s "
                "(in use: %s)", before, free_ports, sorted(in_use_ports),
            )
        return {"ports": free_ports, "in_use_ports": sorted(in_use_ports)}

    def _acquire_port(self) -> Optional[int]:
        raw = self._decode(self._redis.lpop(self._available_port_key()))
        if raw is None:
            return None
        try:
            return int(raw)
        except Exception:
            return None

    def _release_port(self, port: Optional[int]) -> None:
        if port is None:
            return
        # Idempotent (LREM+RPUSH): see gpu_pool._release_device.
        pipe = self._redis.pipeline()
        pipe.lrem(self._available_port_key(), 0, str(port))
        pipe.rpush(self._available_port_key(), str(port))
        pipe.execute()

    def _worker_url_for_port(self, port: Optional[int]) -> Optional[str]:
        if port is None:
            return None
        host = self._config.worker_host
        return f"http://{host}:{port}"

    def get_session_worker_url(self, session_id: str) -> Optional[str]:
        url = self._decode(self._redis.get(self._session_worker_url_key(session_id)))
        if url:
            return url
        container_id = self.get_session_container(session_id)
        if container_id is None:
            return None
        port_raw = self._decode(
            self._redis.get(self._container_port_key(container_id))
        )
        if port_raw is None:
            return None
        try:
            port = int(port_raw)
        except Exception:
            return None
        return self._worker_url_for_port(port)

    def get_session_container(self, session_id: str) -> Optional[str]:
        return self._decode(self._redis.get(self._session_key(session_id)))

    def get_container_name(self, container_id: str) -> Optional[str]:
        return self._decode(self._redis.get(self._container_name_key(container_id)))

    def wait_for_container_ready(
        self,
        container_id: str,
        timeout_seconds: float,
    ) -> bool:
        if timeout_seconds <= 0:
            return True
        name = self.get_container_name(container_id)
        if not name:
            return True
        # Fast path: check persistent flag first (survives BLPOP consumption)
        flag_key = self._ready_flag_key(name)
        try:
            if self._redis.exists(flag_key):
                return True
        except Exception:
            pass
        # Slow path: BLPOP for the one-shot signal
        key = self._ready_key(name)
        try:
            result = self._redis.blpop(
                key, timeout=max(1, int(timeout_seconds))
            )
        except Exception:
            return False
        return result is not None

    def cleanup_expired(
        self,
        *,
        container_manager: Optional[CpuContainerManager] = None,
    ) -> None:
        container_ids = self._redis.smembers(self._all_key())
        for raw_id in container_ids:
            container_id = self._decode(raw_id)
            if not container_id:
                continue
            lease_key = self._lease_key(container_id)
            sid = self._decode(self._redis.get(lease_key))
            if sid:
                # Session-bound container. The binding never expires —
                # but the worker process can still die under it (docker
                # kill, OOM kill). Death is observable via the liveness
                # lease on ready_flag (Batch 2 Phase A): the worker
                # renews it while alive, so flag-gone = worker dead.
                # The spawn-grace key covers the window before the
                # worker first publishes the flag.
                name = self.get_container_name(container_id)
                if not name:
                    continue
                if self._redis.exists(self._spawn_grace_key(container_id)):
                    continue
                if self._redis.exists(self._ready_flag_key(name)):
                    continue
                LOGGER.warning(
                    "CPU pool: worker died under live session — "
                    "releasing binding cid=%s sid=%s (next /run "
                    "spawns fresh)", container_id, sid,
                )
                self._reap_container(
                    container_id, sid=sid,
                    container_manager=container_manager,
                )
                continue
            # Lease-less container — orphan from a crashed session or
            # stale Redis state. Reap it.
            self._reap_container(
                container_id, sid=None,
                container_manager=container_manager,
            )

    def _reap_container(
        self,
        container_id: str,
        *,
        sid: Optional[str],
        container_manager: Optional[CpuContainerManager],
    ) -> None:
        """Delete a dead/orphaned container's tracking (and, when the
        worker died under a live session, the session binding so the
        next acquire starts fresh), stop the container, free the port.
        """
        name = self.get_container_name(container_id)
        port_raw = self._decode(
            self._redis.get(self._container_port_key(container_id))
        )
        port = None
        if port_raw is not None:
            try:
                port = int(port_raw)
            except Exception:
                port = None
        pipe = self._redis.pipeline()
        pipe.srem(self._all_key(), container_id)
        pipe.delete(self._container_port_key(container_id))
        pipe.delete(self._container_name_key(container_id))
        pipe.delete(self._lease_key(container_id))
        pipe.delete(self._spawn_grace_key(container_id))
        if name:
            pipe.delete(self._ready_flag_key(name))
            pipe.delete(self._ready_key(name))
        if sid:
            pipe.delete(self._session_key(sid))
            pipe.delete(self._session_worker_url_key(sid))
        pipe.execute()
        # Always attempt the stop: the process is presumed dead, and
        # stopping an already-dead container is idempotent. Remote
        # hosts are reached through their HostAgent RPC.
        if container_manager is not None:
            try:
                container_manager.stop_container(container_id)
            except Exception:
                LOGGER.warning(
                    "CPU pool reap: stop_container failed cid=%s",
                    container_id, exc_info=True,
                )
        elif self._config.host_agent_url:
            self._rpc_release(container_id)
        self._release_port(port)

    def acquire(
        self,
        session_id: str,
        *,
        container_manager: Optional[CpuContainerManager] = None,
    ) -> Optional[str]:
        existing = self.get_session_container(session_id)
        if existing:
            return existing

        self.cleanup_expired(container_manager=container_manager)

        # Dispatch on host_agent_url:
        #   set → REMOTE host, RPC to its HostAgent (HostAgent picks port,
        #         runs docker, returns container handle + worker_url)
        #   empty → LOCAL host (= looseleaf-server's own machine), use
        #         container_manager to docker-run directly
        if self._config.host_agent_url:
            spawn = self._rpc_spawn(session_id)
            if spawn is None:
                return None
            container_id = spawn["container_id"]
            container_name = spawn["container_name"]
            port = int(spawn["port"])
            worker_url: Optional[str] = spawn.get("worker_url")
            # Local port-pool isn't used in remote mode; the HostAgent
            # owns its own ports.
        else:
            if container_manager is None:
                # No remote endpoint AND no local docker — this pool
                # has no capacity.
                return None
            port = self._acquire_port()
            if port is None:
                return None
            try:
                start_result = container_manager.start_container(
                    host_port=port,
                    container_port=self._config.container_port,
                )
            except Exception:
                # Same leak-by-pop guard as the GPU pool: the port is
                # already popped, nothing tracks it yet.
                self._release_port(port)
                raise
            if start_result is None:
                self._release_port(port)
                return None
            container_id, container_name = start_result
            worker_url = self._worker_url_for_port(port)

        # Per-session lifetime: no TTL on session-scoped keys. The
        # container is bound to this session for its full lifetime;
        # ``release()`` (called from ``manager.close_session()`` on WS
        # close) is the normal cleanup path. Liveness is a separate
        # axis (Batch 2): the worker renews its own ready_flag lease
        # from inside the process, so ``cleanup_expired`` can reap a
        # container whose worker died (flag gone) without any server-
        # side heartbeat guessing — the old TTL+heartbeat model that
        # could SIGTERM a live container on a hiccup stays dead.
        # The spawn-grace key shields the window before the worker
        # first publishes its flag.
        spawn_grace = int(os.getenv(
            "LOOSELEAF_CPU_SPAWN_GRACE_SECONDS", "180",
        ))
        pipe = self._redis.pipeline()
        pipe.set(
            self._spawn_grace_key(container_id), "1",
            ex=max(1, spawn_grace),
        )
        pipe.sadd(self._all_key(), container_id)
        pipe.set(self._container_port_key(container_id), str(port))
        pipe.set(self._container_name_key(container_id), container_name)
        pipe.set(self._lease_key(container_id), session_id)
        pipe.set(self._session_key(session_id), container_id)
        if worker_url is not None:
            pipe.set(self._session_worker_url_key(session_id), worker_url)
        # Cross-machine: record which CPU host owns this session's worker
        # so PlacementService.place_cpu can honor affinity on later
        # re-placement. Session-scoped (cross-host) key.
        pipe.set(
            self._session_cpu_home_key(session_id),
            self._config.host_id,
        )
        pipe.execute()
        return container_id

    # ------------------------------------------------------------------
    # Remote HTTP RPC to the host's HostAgent (host_agent_url-mode only)
    # ------------------------------------------------------------------

    def _rpc_spawn(self, session_id: str) -> Optional[dict]:
        """POST {host_agent_url}/cpu/spawn — returns the spawn dict or None.

        On any failure (timeout, non-2xx, network error) returns None so
        the caller can treat it the same as "pool has no capacity".
        """
        import httpx
        url = f"{self._config.host_agent_url.rstrip('/')}/cpu/spawn"
        try:
            with httpx.Client(timeout=15.0) as client:
                resp = client.post(url, json={"session_id": session_id})
        except Exception:
            return None
        if resp.status_code != 200:
            return None
        try:
            return resp.json()
        except Exception:
            return None

    def _rpc_release(self, container_id: str) -> None:
        """POST {host_agent_url}/cpu/release — best-effort, never raises."""
        import httpx
        url = f"{self._config.host_agent_url.rstrip('/')}/cpu/release"
        try:
            with httpx.Client(timeout=10.0) as client:
                client.post(url, json={"container_id": container_id})
        except Exception:
            pass

    def heartbeat(self, session_id: str) -> bool:
        """No-op: session-scoped keys are now persistent (see ``acquire``).
        Returns whether the session is still bound, which callers use as
        a liveness check, but performs no TTL refresh.
        """
        return self.get_session_container(session_id) is not None

    def release(
        self,
        session_id: str,
        *,
        container_manager: Optional[CpuContainerManager] = None,
    ) -> Optional[str]:
        container_id = self.get_session_container(session_id)
        if container_id is None:
            return None

        lease_key = self._lease_key(container_id)
        lease_owner = self._decode(self._redis.get(lease_key))
        if lease_owner is not None and lease_owner != session_id:
            return None

        port_raw = self._decode(
            self._redis.get(self._container_port_key(container_id))
        )
        port = None
        if port_raw is not None:
            try:
                port = int(port_raw)
            except Exception:
                port = None

        # Capture container_name before deleting its key — needed to
        # clean up the ready_flag/ready signal keys (publish_ready writes
        # them keyed by name, with no TTL, so they leak forever if we
        # don't delete here).
        container_name = self.get_container_name(container_id)

        # Per-session lifetime: always tear down the container on
        # release (either locally via container_manager or remotely
        # via HostAgent RPC). The old prespawn-pool reuse path is gone.
        pipe = self._redis.pipeline()
        pipe.delete(self._session_key(session_id))
        pipe.delete(self._session_worker_url_key(session_id))
        pipe.delete(self._session_cpu_home_key(session_id))
        pipe.delete(lease_key)
        pipe.srem(self._all_key(), container_id)
        pipe.delete(self._container_port_key(container_id))
        pipe.delete(self._container_name_key(container_id))
        if container_name:
            pipe.delete(self._ready_flag_key(container_name))
            pipe.delete(self._ready_key(container_name))
        pipe.execute()

        if self._config.host_agent_url:
            # Remote: HostAgent owns the docker lifecycle + its own port pool.
            self._rpc_release(container_id)
        elif container_manager is not None:
            # Local: looseleaf-server has docker access on its own host.
            try:
                container_manager.stop_container(container_id)
            except Exception:
                pass
            self._release_port(port)
        return container_id

    def available_ports(self) -> Iterable[int]:
        values = self._redis.lrange(self._available_port_key(), 0, -1)
        ports: list[int] = []
        for value in values:
            decoded = self._decode(value)
            if decoded is None:
                continue
            try:
                ports.append(int(decoded))
            except Exception:
                continue
        return ports


_cleanup_thread: Optional[threading.Thread] = None
_cleanup_lock = threading.Lock()


def start_cpu_pool_cleanup_thread() -> None:
    global _cleanup_thread
    interval = int(os.getenv("LOOSELEAF_CPU_CLEANUP_INTERVAL_SECONDS", "60"))
    if interval <= 0:
        return
    with _cleanup_lock:
        if _cleanup_thread and _cleanup_thread.is_alive():
            return

        def _loop() -> None:
            # Cluster-wide (13-D3): walk every CPU host's pool, like the
            # GPU recovery thread. The old form rebuilt from_env() each
            # tick — the server host's own pool only, so remote hosts
            # never got reaped. The docker stop side works everywhere:
            # local hosts through the manager, remote ones through
            # their HostAgent RPC (see _reap_container).
            from looseleaf_backend import host_registry

            failures = 0
            while True:
                try:
                    try:
                        manager = CpuContainerManager.from_env()
                    except Exception:
                        manager = None
                    registry = host_registry.get_cpu_registry()
                    for host_id in registry.all_hosts():
                        try:
                            pool = registry.for_host(host_id)
                            mgr = (
                                None
                                if pool._config.host_agent_url
                                else manager
                            )
                            pool.cleanup_expired(container_manager=mgr)
                        except Exception:
                            LOGGER.debug(
                                "CPU cleanup for host %s failed",
                                host_id, exc_info=True,
                            )
                    failures = 0
                except Exception:
                    failures += 1
                    LOGGER.warning(
                        "CPU pool cleanup tick failed (%d consecutive)",
                        failures, exc_info=True,
                    )
                time.sleep(interval)

        _cleanup_thread = threading.Thread(
            target=_loop,
            name="looseleaf-cpu-pool-cleanup",
            daemon=True,
        )
        _cleanup_thread.start()
