# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""Per-host agent.

Each non-server host (every CPU host) runs one HostAgent that has two
responsibilities:

1. **Liveness heartbeat** (background thread). Writes a Redis key
   ``looseleaf:host:<id>:heartbeat`` so the looseleaf-server's
   ``PlacementService`` can filter alive hosts.

2. **CPU worker spawn RPC** (FastAPI server, default port 8097). The
   looseleaf-server POSTs ``/cpu/spawn`` to ask this host to docker-run a
   CPU worker container; ``/cpu/release`` to stop+rm it. This is the
   on-demand model — workers are NOT pre-spawned at boot, they are
   spawned per session and torn down when the session ends.

The HTTP server runs in the main thread (uvicorn); the heartbeat runs
in a background thread that uvicorn ignores. Stopping uvicorn (SIGTERM)
also stops the heartbeat thread via the same Event.

On the server host (which has Ray head + looseleaf-server + bundled
raylet), this agent is NOT needed for spawning local CPU containers
— the looseleaf-server uses ``CpuContainerManager`` directly. The agent is
only required on REMOTE CPU hosts looseleaf-server can't docker-run on.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any, Optional

LOGGER = logging.getLogger("looseleaf.host_agent")

DEFAULT_INTERVAL_SECONDS = 10
DEFAULT_TTL_SECONDS = 30
DEFAULT_HTTP_PORT = 8097

HEARTBEAT_KEY_FMT = "looseleaf:host:{host_id}:heartbeat"
ZYGOTE_REGISTRY_KEY = "looseleaf:zygote:registry"


class HostAgent:
    """Lightweight background heartbeat + zygote-registry publisher."""

    def __init__(
        self,
        *,
        host_id: str,
        redis_client: Any,
        zygote_url: str = "",
        interval_seconds: int = DEFAULT_INTERVAL_SECONDS,
        ttl_seconds: int = DEFAULT_TTL_SECONDS,
    ) -> None:
        self._host_id = host_id
        self._redis = redis_client
        self._zygote_url = zygote_url
        self._interval = max(1, interval_seconds)
        self._ttl = max(self._interval + 1, ttl_seconds)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start_background_thread(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        # Write once synchronously so placement sees this host immediately
        # rather than waiting an interval for the first tick.
        try:
            self._tick()
        except Exception:
            LOGGER.warning("HostAgent initial tick failed", exc_info=True)
        self._thread = threading.Thread(
            target=self._run,
            name=f"host-agent-{self._host_id}",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self._tick()
            except Exception:
                LOGGER.warning("HostAgent tick failed", exc_info=True)
            self._stop.wait(self._interval)

    def _tick(self) -> None:
        self._redis.set(
            HEARTBEAT_KEY_FMT.format(host_id=self._host_id),
            str(int(time.time())),
            ex=self._ttl,
        )
        if self._zygote_url:
            self._redis.hset(
                ZYGOTE_REGISTRY_KEY,
                self._host_id,
                self._zygote_url,
            )


def agent_from_env(redis_client: Any) -> HostAgent:
    """Construct a ``HostAgent`` using env vars.

    Reads ``LOOSELEAF_HOST_ID`` and validates it against the
    cluster config — a HostAgent writing a heartbeat for a host_id no
    one reads is a silent misconfiguration, so we raise instead.

    Also reads ``LOOSELEAF_ZYGOTE_URL`` (optional; only on GPU
    hosts where a zygote process runs).
    """
    host_id = os.getenv("LOOSELEAF_HOST_ID", "").strip()
    if not host_id:
        raise RuntimeError(
            "LOOSELEAF_HOST_ID is required to start a HostAgent"
        )
    # Validate against cluster config. Without this check, an operator
    # typo in HOST_ID would silently disable liveness advertisement.
    from looseleaf_backend.cluster_config import ClusterConfig

    cluster = ClusterConfig.load()
    if host_id not in cluster.hosts:
        known = ", ".join(sorted(cluster.hosts.keys())) or "(none)"
        raise RuntimeError(
            f"HostAgent: LOOSELEAF_HOST_ID={host_id!r} is not in "
            f"the cluster config. Known hosts: {known}. Fix the HOST_ID "
            "env var or add this host to cluster.json."
        )

    zygote_url = os.getenv("LOOSELEAF_ZYGOTE_URL", "").strip()
    interval = int(
        os.getenv(
            "LOOSELEAF_HOST_AGENT_INTERVAL",
            str(DEFAULT_INTERVAL_SECONDS),
        )
    )
    ttl = int(
        os.getenv(
            "LOOSELEAF_HOST_AGENT_TTL",
            str(DEFAULT_TTL_SECONDS),
        )
    )
    return HostAgent(
        host_id=host_id,
        redis_client=redis_client,
        zygote_url=zygote_url,
        interval_seconds=interval,
        ttl_seconds=ttl,
    )


# ---------------------------------------------------------------------
# HTTP server (FastAPI) — on-demand CPU worker spawn / release
#
# Pydantic models live at module level so FastAPI's TypeAdapter can
# resolve them during request validation. Defining them inside
# _build_http_app produces a "class not fully defined" error in
# Pydantic v2 because the closure-scoped class isn't reachable from
# the global namespace TypeAdapter walks.
# ---------------------------------------------------------------------


try:
    from pydantic import BaseModel

    class SpawnRequest(BaseModel):
        session_id: str

    class SpawnResponse(BaseModel):
        container_id: str
        container_name: str
        port: int
        worker_url: str

    class ReleaseRequest(BaseModel):
        # Either of these is enough to find the container.
        session_id: Optional[str] = None
        container_id: Optional[str] = None
except ImportError:  # pragma: no cover — pydantic missing; HTTP server unused
    SpawnRequest = SpawnResponse = ReleaseRequest = None  # type: ignore[misc, assignment]


def _build_http_app(host_id: str) -> Any:
    """Build the FastAPI app that exposes /cpu/spawn + /cpu/release.

    Imports FastAPI + the CPU container manager lazily so the HostAgent
    module stays importable in environments without those deps (e.g.
    a unit-test process exercising only the heartbeat path).
    """
    from fastapi import Body, FastAPI, HTTPException

    from looseleaf_backend.cpu_pool import CpuContainerManager
    from looseleaf_backend.host_config import HostLocalConfig

    app = FastAPI(title=f"Marimo HostAgent ({host_id})")

    # Per-host docker manager — same one the looseleaf-server uses on the
    # server host. Reading from env keeps the image / extra docker args
    # configurable via env, identical to the server-side path.
    manager = CpuContainerManager.from_env()

    # Track this host's CPU port pool. host.json is the source of
    # truth; if missing, fall back to a single-port pool starting at
    # 9100 so dev boxes still work.
    local = HostLocalConfig.try_load()
    if local is not None and local.host_id == host_id and local.cpu is not None:
        all_ports: tuple[int, ...] = local.cpu.worker_ports
        container_port = local.cpu.container_port
    else:
        all_ports = (9100,)
        container_port = 9100

    # In-memory state. The looseleaf-server is the only caller, so a
    # process-local lock is enough; no need to coordinate via Redis.
    state_lock = threading.Lock()
    free_ports: list[int] = list(all_ports)
    sessions_by_container: dict[str, str] = {}
    container_by_session: dict[str, str] = {}
    port_by_container: dict[str, int] = {}
    name_by_container: dict[str, str] = {}

    @app.get("/health")
    def health() -> dict[str, Any]:
        with state_lock:
            return {
                "ok": True,
                "host_id": host_id,
                "ports_total": len(all_ports),
                "ports_free": len(free_ports),
                "active_sessions": len(container_by_session),
            }

    @app.post("/cpu/spawn", response_model=SpawnResponse)
    def cpu_spawn(req: SpawnRequest = Body(...)) -> SpawnResponse:
        # Idempotency: if this session already has a container alive
        # on this host, return its handle instead of spawning another.
        with state_lock:
            existing_cid = container_by_session.get(req.session_id)
            if existing_cid is not None:
                port = port_by_container[existing_cid]
                return SpawnResponse(
                    container_id=existing_cid,
                    container_name=name_by_container.get(existing_cid, ""),
                    port=port,
                    worker_url=f"http://{_advertise_host()}:{port}",
                )
            if not free_ports:
                raise HTTPException(
                    status_code=503,
                    detail=(
                        f"host {host_id!r}: all {len(all_ports)} CPU "
                        f"worker ports busy; tune host.json::cpu.worker_ports"
                    ),
                )
            port = free_ports.pop(0)

        # docker run is slow (~seconds); release the lock for it.
        result = manager.start_container(
            host_port=port, container_port=container_port,
        )
        if result is None:
            with state_lock:
                free_ports.append(port)
            raise HTTPException(
                status_code=500,
                detail=f"docker run failed on host {host_id!r}",
            )
        container_id, container_name = result

        with state_lock:
            sessions_by_container[container_id] = req.session_id
            container_by_session[req.session_id] = container_id
            port_by_container[container_id] = port
            name_by_container[container_id] = container_name
        return SpawnResponse(
            container_id=container_id,
            container_name=container_name,
            port=port,
            worker_url=f"http://{_advertise_host()}:{port}",
        )

    @app.post("/cpu/release")
    def cpu_release(req: ReleaseRequest = Body(...)) -> dict[str, Any]:
        with state_lock:
            cid = req.container_id
            if cid is None and req.session_id is not None:
                cid = container_by_session.get(req.session_id)
            if cid is None:
                # Idempotent — releasing an unknown container is a no-op.
                return {"ok": True, "released": False}
            sid = sessions_by_container.pop(cid, None)
            port = port_by_container.pop(cid, None)
            name_by_container.pop(cid, None)
            if sid is not None:
                container_by_session.pop(sid, None)
            if port is not None:
                free_ports.append(port)

        # docker stop+rm outside the lock.
        try:
            manager.stop_container(cid)
        except Exception as exc:
            LOGGER.warning("stop_container(%s) failed: %s", cid, exc)
        try:
            import subprocess
            subprocess.run(
                ["docker", "rm", "-f", cid],
                check=False, capture_output=True,
            )
        except Exception:
            pass
        return {"ok": True, "released": True, "container_id": cid}

    return app


def _advertise_host() -> str:
    """The fqdn this host advertises to the looseleaf-server.

    On a multi-host lab this is the routable IP; on a single-box dev
    machine it can be 127.0.0.1. Reads cluster.json + HOST_ID; falls
    back to the value of $LOOSELEAF_HOST_ADVERTISE_IP, then
    ``127.0.0.1``.
    """
    advertise = os.getenv("LOOSELEAF_HOST_ADVERTISE_IP", "").strip()
    if advertise:
        return advertise
    try:
        from looseleaf_backend.cluster_config import ClusterConfig
        host_id = os.getenv("LOOSELEAF_HOST_ID", "").strip()
        if host_id:
            cluster = ClusterConfig.load()
            return cluster.get(host_id).fqdn
    except Exception:
        pass
    return "127.0.0.1"


__all__ = [
    "DEFAULT_INTERVAL_SECONDS",
    "DEFAULT_TTL_SECONDS",
    "DEFAULT_HTTP_PORT",
    "HEARTBEAT_KEY_FMT",
    "ZYGOTE_REGISTRY_KEY",
    "HostAgent",
    "agent_from_env",
]


def _run_forever() -> None:
    """Standalone entrypoint: run the HTTP server + heartbeat thread.

    The HTTP server (uvicorn) blocks the main thread; the heartbeat
    runs in a background daemon. Stopping uvicorn (SIGTERM) also stops
    the heartbeat thread.

    Run via ``python -m looseleaf_backend.host_agent``.
    """
    import signal

    # Host agent is control plane — manages container lifecycle,
    # heartbeats to redis, doesn't itself execute cells.
    from looseleaf_backend._log_context import set_role
    from looseleaf_backend._log_handler import (
        install as _install_log_handler,
    )
    set_role("control_plane")
    _install_log_handler()

    from looseleaf_backend.host_registry import (
        _shared_redis_client,
    )

    redis_client = _shared_redis_client()
    agent = agent_from_env(redis_client)
    agent.start_background_thread()

    host_id = os.environ["LOOSELEAF_HOST_ID"]
    LOGGER.info("HostAgent heartbeat thread up (host_id=%s)", host_id)

    port = int(
        os.getenv("LOOSELEAF_HOST_AGENT_PORT", str(DEFAULT_HTTP_PORT))
    )
    bind_host = os.getenv("LOOSELEAF_HOST_AGENT_BIND", "0.0.0.0")

    # Hook SIGINT/SIGTERM so heartbeat stops cleanly when uvicorn exits.
    def _stop_handler(signum, frame):  # noqa: ANN001, ARG001
        agent.stop()

    signal.signal(signal.SIGINT, _stop_handler)
    signal.signal(signal.SIGTERM, _stop_handler)

    import uvicorn
    app = _build_http_app(host_id)
    LOGGER.info(
        "HostAgent HTTP server starting on %s:%d (host_id=%s)",
        bind_host, port, host_id,
    )
    uvicorn.run(app, host=bind_host, port=port, log_level="info")


if __name__ == "__main__":
    _run_forever()
