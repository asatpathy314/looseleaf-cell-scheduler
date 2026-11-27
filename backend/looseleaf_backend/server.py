"""Standalone LooseLeaf backend server (Starlette).

Replaces the marimo edit server that used to host the serverless
endpoints. Surface:

    POST /run                 body: RunRequest JSON; returns SSE (worker
                              contract passthrough, see jupyter_exec)
    POST /prefetch            body: PrefetchRequest JSON (edit-window
                              speculation: placement → premirror → warmup /
                              drain kick, ≤1 reserved worker per session)
    GET  /metrics             Prometheus text: busy / reserved / demand
    DELETE /sessions/{sid}    session-end fan-out (workers, arena, redis)
    GET  /health

Session identity: header ``X-LooseLeaf-Session`` (or ``session_id`` in
the body for /run). This process never forks (uvicorn + asyncio), so it
attaches to Ray eagerly at startup (workers keep Ray lazy on purpose —
zygote forks). Runs the in-process HostAgent when ``LOOSELEAF_HOST_ID``
is set, and the GPU-pool recovery/cleanup threads.

Ported from ``marimo/_server/api/endpoints/serverless.py`` (prefetch,
metrics, premirror), ``endpoints/execution.py`` (run), ``lifespans.py``
(ray attach, host agent) and ``sessions.py`` (close fan-out).
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
import os
from typing import Any, AsyncIterator, Optional

from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse
from starlette.routing import Route

from looseleaf_backend import jupyter_exec

LOGGER = logging.getLogger(__name__)

SESSION_HEADER = "X-LooseLeaf-Session"


def _session_id(request: Request, body: Optional[dict[str, Any]] = None) -> Optional[str]:
    sid = request.headers.get(SESSION_HEADER)
    if not sid and body:
        sid = body.get("session_id")
    return str(sid) if sid else None


# ── /run ──────────────────────────────────────────────────────────────


def _touch(sid: str) -> None:
    """Refresh the session's last_seen (Phase F liveness). Any request
    counts as presence; the idle reaper only closes sessions whose
    page stopped talking entirely."""
    try:
        from looseleaf_backend import host_registry
        from looseleaf_backend.session_reaper import touch_session

        client = host_registry._shared_redis_client()
        if client is not None:
            touch_session(client, sid)
    except Exception:
        pass


async def run(request: Request) -> Response:
    from looseleaf_backend.dispatcher import DispatchError, RunRequest, run_cell_stream

    body = await request.json()
    sid = _session_id(request, body)
    if not sid:
        return JSONResponse({"error": "missing session id"}, status_code=400)
    _touch(sid)
    body["session_id"] = sid
    req = RunRequest.from_dict(body)

    async def stream() -> AsyncIterator[bytes]:
        try:
            async for chunk in run_cell_stream(req):
                yield chunk
        except DispatchError as exc:
            # No worker could be placed/acquired: report as a cell error
            # (the kernel adapter renders it in the cell) and close.
            yield jupyter_exec.sse_line("error", {
                "ename": "DispatchError", "evalue": str(exc),
                "traceback": [f"DispatchError: {exc}"],
            }).encode()
            yield jupyter_exec.sse_line("done", {"status": "error"}).encode()
        except Exception as exc:  # noqa: BLE001
            LOGGER.exception("run stream failed: session=%s", sid)
            yield jupyter_exec.sse_line("error", {
                "ename": type(exc).__name__, "evalue": str(exc),
                "traceback": [f"{type(exc).__name__}: {exc}"],
            }).encode()
            yield jupyter_exec.sse_line("done", {"status": "error"}).encode()

    return StreamingResponse(stream(), media_type="text/event-stream")


# ── /prefetch (edit-window speculation) ───────────────────────────────


def _kick_timeout_seconds() -> float:
    return float(os.getenv("LOOSELEAF_GPU_KICK_TIMEOUT_SECONDS", "0.5"))


async def _post_warmup_fire_and_forget(worker_url: str, session_id: str, cell_id: Optional[str],
                                       refs: list[str], ref_imports: list[dict[str, Any]]) -> None:
    """Hot-path kick: POST /warmup with the per-cell payload (best-effort;
    failures fall back to /run lazy-fetch — the correctness boundary)."""
    payload = {"session_id": session_id, "cell_id": cell_id, "refs": refs, "ref_imports": ref_imports}
    try:
        import httpx
        async with httpx.AsyncClient(timeout=_kick_timeout_seconds()) as client:
            await client.post(f"{worker_url.rstrip('/')}/warmup", json=payload)
    except Exception as exc:
        LOGGER.debug("Prefetch /warmup kick failed (best-effort): session=%s err=%s", session_id, exc)


async def _post_drain_fire_and_forget(worker_url: str, session_id: str) -> None:
    """Cold-path kick: POST /drain so the worker consumes its durable mailbox."""
    try:
        import httpx
        async with httpx.AsyncClient(timeout=_kick_timeout_seconds()) as client:
            await client.post(f"{worker_url.rstrip('/')}/drain", json={"session_id": session_id})
    except Exception as exc:
        LOGGER.debug("Prefetch /drain kick failed (best-effort): session=%s err=%s", session_id, exc)


def _premirror_prefetch_state(pool: Any, host_id: str, session_id: str, refs: list[str]) -> None:
    """Server-side a-priori mirror: write the L1 state this prefetch will
    produce (closure-resolved SIDs + bytes) to Redis before kicking the
    worker, so placement sees the new L without a round-trip. Refs are
    bounded by the session's persisted manifest (paid /run output), so a
    caller cannot inflate c. Best-effort."""
    if not refs:
        return
    try:
        from looseleaf_backend.manifest import PersistenceManifest
        from looseleaf_backend.checkpoint import _compute_unit_closure

        manifest = PersistenceManifest.load_redis(pool._redis, session_id)
        if manifest is None or not manifest.units:
            return
        closure_uids = _compute_unit_closure(manifest, set(refs))
        if not closure_uids:
            return
        per_sid_bytes: dict[int, int] = {}
        for uid in closure_uids:
            entry = manifest.units.get(uid)
            if entry is None:
                continue
            layout = getattr(entry, "arena_layout", None) or {}
            for sid, ofs_size in layout.items():
                if isinstance(ofs_size, (list, tuple)) and len(ofs_size) >= 2:
                    try:
                        per_sid_bytes[int(sid)] = int(ofs_size[1])
                    except (ValueError, TypeError):
                        continue
        if not per_sid_bytes:
            return
        existing = pool.get_loaded_sids(session_id)
        existing_map = {s: b for s, b in existing}
        for s, b in per_sid_bytes.items():
            existing_map.setdefault(s, b)
        if len(existing_map) == len(existing):
            return  # idempotent prefetch: no anchor bump (I4)
        new_loaded = [(s, b) for s, b in existing_map.items()]
        clock = pool.get_clock(host_id)
        pool.set_loaded_sids(session_id, new_loaded)
        pool.set_anchor(host_id, session_id, clock)
        pool.set_last_access(session_id)
        pool.add_session_to_host(host_id, session_id)
        LOGGER.info("Prefetch (premirror): sid=%s host=%s n_sids=%d c=%dB",
                    session_id, host_id, len(new_loaded), sum(b for _, b in new_loaded))
    except Exception as exc:
        LOGGER.debug("Prefetch premirror failed (best-effort): sid=%s err=%s", session_id, exc)


async def prefetch(request: Request) -> Response:
    """Port of the marimo /serverless/prefetch endpoint. Body:
    {cellId, refs, defs, refImports}."""
    body = await request.json()
    sid = _session_id(request, body)
    if not sid:
        return JSONResponse({"error": "missing session id"}, status_code=400)
    _touch(sid)
    from looseleaf_backend import host_registry
    from looseleaf_backend.dispatcher import (
        _evict_and_maybe_replace, _get_gpu_container_manager,
        _maybe_kickoff_arena_pull, _resolve_gpu_placement, _wait_for_gpu_ready,
    )
    cell_id = body.get("cellId") or body.get("cell_id")
    refs: list[str] = list(body.get("refs") or [])
    ref_imports: list[dict[str, Any]] = list(body.get("refImports") or body.get("ref_imports") or [])
    LOGGER.info("Prefetch request: session=%s cell_id=%s refs=%s ref_imports=%d",
                sid, cell_id, refs, len(ref_imports))

    keys: set[str] = set()
    for e in ref_imports:
        mod = e.get("module", ""); defn = e.get("definition", "")
        if mod:
            keys.add(mod)
            if defn and defn != mod:
                keys.add(f"{mod}:{defn}")
    required_pkgs = tuple(sorted(keys))

    # Admission gate (admission.py): with a scheduling policy configured, a
    # cold prefetch may take GPU capacity only if the policy's prefetch gate
    # admits it, checked before placement can evict anyone. Off by default.
    from looseleaf_backend.admission import get_admission
    adm = get_admission()
    if adm is not None:
        user = body.get("user") or body.get("userId") or sid
        adm.record_prefetch(user, cell_id)
        try:
            cold = adm.view is None or not await asyncio.to_thread(adm.view.has_warm_worker, sid)
            if cold and not await asyncio.to_thread(adm.admit_prefetch, sid, user, cell_id):
                LOGGER.info("Prefetch declined by admission gate: session=%s cell=%s", sid, cell_id)
                return Response(status_code=204)
        except Exception as exc:  # noqa: BLE001
            LOGGER.debug("admission gate check failed (admitting): %s", exc)

    try:
        placement_res = _resolve_gpu_placement(sid, required_pkgs)
        if placement_res is None:
            raise RuntimeError("no GPU host available")
        gpu_host_id = placement_res.host_id
        pool = host_registry.get_gpu_registry().for_host(gpu_host_id)
    except Exception as exc:
        LOGGER.warning("Prefetch skipped: gpu pool unavailable: %s", exc)
        return Response(status_code=204)

    if placement_res.evict_target is not None:
        placement_res, pool, gpu_host_id = await _evict_and_maybe_replace(sid, required_pkgs, placement_res, pool)
        if placement_res is None:
            return Response(status_code=204)

    try:
        pool.set_last_access(sid)
    except Exception:
        pass
    _premirror_prefetch_state(pool, gpu_host_id, sid, refs)

    # Hot path: warm worker exists → fire-and-forget /warmup.
    state = pool.get_transition_state(sid)
    warm = pool.get_warm_worker(sid)
    if warm is not None and state != "stopping":
        worker_url = warm["url"]
        t = _maybe_kickoff_arena_pull(sid, gpu_host_id, min_vars=list(refs))
        if t is not None:
            try:
                await t
            except Exception as exc:
                LOGGER.warning("Prefetch: arena push failed (worker fallback will pull): sid=%s err=%s", sid, exc)
        asyncio.create_task(_post_warmup_fire_and_forget(worker_url, sid, cell_id, refs, ref_imports))
        pool.set_reserved(sid, cell_id or "")
        return Response(status_code=204)

    # Cold path: durable mailbox first, then the spawn election.
    pool.put_prefetch_item(sid, cell_id, refs, ref_imports)
    if state == "stopping":
        await asyncio.to_thread(pool.wait_for_transition_done, sid)
    token = pool.acquire_transition_lock(sid, "starting", ttl=120)
    if not token:
        LOGGER.info("Prefetch (cold, queued): session=%s cell=%s — transition in flight", sid, cell_id)
        return Response(status_code=204)

    arena_push_task = _maybe_kickoff_arena_pull(sid, gpu_host_id, min_vars=list(refs))
    try:
        existing = pool.get_session_container(sid)
        try:
            manager = _get_gpu_container_manager(pool._config.host_id)
        except Exception as exc:
            LOGGER.info("Prefetch: GPU container manager unavailable: %s", exc)
            return Response(status_code=204)
        if existing is not None:
            container_id = existing
        else:
            if hasattr(manager, "set_required_packages"):
                pkg_keys = set(keys)
                try:
                    raw = pool._redis.smembers(f"looseleaf:session:{sid}:cumul_imports")
                    for k in raw or ():
                        pkg_keys.add(k.decode() if isinstance(k, bytes) else k)
                except Exception:
                    pass
                if pkg_keys:
                    manager.set_required_packages(sorted(pkg_keys))
            if hasattr(manager, "set_session_data_mounts"):
                manager.set_session_data_mounts(sid)
            container_id = pool.acquire(sid, container_manager=manager)
        if container_id is None:
            return Response(status_code=204)
        worker_url = pool.get_session_worker_url(sid)
        if worker_url is None:
            return Response(status_code=204)
        if not pool.is_container_ready(container_id):
            if not await _wait_for_gpu_ready(pool, container_id):
                LOGGER.info("Prefetch: worker ready timeout")
                return Response(status_code=204)
        device_ids = pool._decode(pool._redis.get(pool._session_device_key(sid)))
        port = pool.get_container_port(container_id)
        if port is not None:
            pool.set_warm_worker(sid, worker_url, device_ids or "", port)
        if arena_push_task is not None:
            try:
                await arena_push_task
            except Exception as exc:
                LOGGER.warning("Prefetch (cold): arena push failed (worker fallback will pull): sid=%s err=%s", sid, exc)
        asyncio.create_task(_post_drain_fire_and_forget(worker_url, sid))
        pool.set_reserved(sid, cell_id or "")
        return Response(status_code=204)
    finally:
        pool.release_transition_lock(sid, token)


# ── /metrics ──────────────────────────────────────────────────────────


async def metrics(request: Request) -> Response:
    """Autoscaler demand signal: busy + reserved (keep-warm deliberately
    excluded — it is evictable slack)."""
    from looseleaf_backend import host_registry
    from looseleaf_backend.cluster_config import ClusterConfig

    busy = reserved = 0
    try:
        cluster = ClusterConfig.load()
        registry = host_registry.get_gpu_registry()
        for h in cluster.gpu_hosts():
            try:
                pool = registry.for_host(h.host_id)
                for sid in pool.list_sessions_on_host(h.host_id):
                    cid = pool.get_session_container(sid)
                    if cid is None:
                        continue
                    name = pool.get_container_name(cid)
                    if name and pool.is_busy(name):
                        busy += 1
                    elif pool.is_reserved(sid):
                        reserved += 1
            except Exception:
                LOGGER.debug("metrics: host %s unreadable", h.host_id, exc_info=True)
    except Exception:
        LOGGER.debug("metrics: cluster config unavailable", exc_info=True)
    body = (
        "# HELP looseleaf_busy_gpus GPU workers currently executing a cell.\n"
        "# TYPE looseleaf_busy_gpus gauge\n"
        f"looseleaf_busy_gpus {busy}\n"
        "# HELP looseleaf_reserved_workers Prepared workers awaiting their Run.\n"
        "# TYPE looseleaf_reserved_workers gauge\n"
        f"looseleaf_reserved_workers {reserved}\n"
        "# HELP looseleaf_demand Autoscaler demand signal: busy + reserved.\n"
        "# TYPE looseleaf_demand gauge\n"
        f"looseleaf_demand {busy + reserved}\n"
    )
    return PlainTextResponse(body, media_type="text/plain; version=0.0.4")


# ── DELETE /sessions/{sid} (session-end fan-out) ──────────────────────


def close_session(session_id: str) -> None:
    """Port of marimo sessions.py's serverless close: release GPU worker on
    its home host, arena on the GPU home, CPU worker on every pool, then
    the unconditional Redis state + manifest cleanup."""
    from looseleaf_backend import host_registry
    sid = str(session_id)
    # GPU worker on the host that holds it (warm_worker payload carries host_id).
    try:
        gpu_registry = host_registry.get_gpu_registry()
        zygote_registry = host_registry.get_zygote_registry()
        any_host = next(iter(gpu_registry.all_hosts()), None)
        target = None
        if any_host is not None:
            try:
                warm = gpu_registry.for_host(any_host).get_warm_worker(sid)
                if warm is not None:
                    target = warm.get("host_id")
            except Exception:
                pass
        if target is not None:
            try:
                manager = zygote_registry.for_host(target)
            except Exception:
                manager = None
            try:
                gpu_registry.for_host(target).release(sid, container_manager=manager)
            except Exception:
                pass
        # Arena on this session's GPU home.
        try:
            from looseleaf_backend.arena_actor import get_arena_actor
            from looseleaf_backend.placement import PlacementService
            cluster = host_registry.get_cluster()
            client = host_registry._shared_redis_client()
            gpu_host = PlacementService(cluster, client).host_for_session_gpu(sid)
            if gpu_host:
                import ray
                ray.get(get_arena_actor(gpu_host).release.remote(sid), timeout=10)
        except Exception as exc:
            LOGGER.info("Arena cleanup unavailable for session %s: %s", sid, exc)
        # Unconditional Redis cleanup (state store, last_home, manifest).
        try:
            from looseleaf_backend.manifest import PersistenceManifest
            from looseleaf_backend.runtime import cleanup_session_state
            cleanup_session_state(sid)
            client = host_registry._shared_redis_client()
            if client is not None:
                PersistenceManifest.delete_redis(client, sid)
                from looseleaf_backend.session_reaper import (
                    delete_last_seen,
                )
                delete_last_seen(client, sid)
        except Exception as exc:
            LOGGER.info("Session redis cleanup failed for %s: %s", sid, exc)
    except Exception as exc:
        LOGGER.info("GPU release failed for session %s: %s", sid, exc)
    # CPU pools: release on every host (idempotent; only local can docker-stop).
    try:
        from looseleaf_backend.cpu_pool import CpuContainerManager
        from looseleaf_backend.dispatcher import _is_local_host
        try:
            local_manager: Optional[CpuContainerManager] = CpuContainerManager.from_env()
        except Exception:
            local_manager = None
        for pool in host_registry.get_cpu_registry().all_pools():
            mgr = local_manager if _is_local_host(pool._config.host_id) else None
            try:
                pool.release(sid, container_manager=mgr)
            except Exception:
                pass
    except Exception as exc:
        LOGGER.info("CPU pool release failed for %s: %s", sid, exc)
    # Every host's arena actor may hold OOB for this session: fire-forget.
    try:
        from looseleaf_backend.arena_actor import get_arena_actor
        from looseleaf_backend.cluster_config import ClusterConfig
        for host in getattr(ClusterConfig.load(), "hosts", []):
            hid = getattr(host, "host_id", None)
            if hid:
                try:
                    get_arena_actor(hid).release.remote(sid=sid)
                except Exception:
                    pass
    except Exception:
        pass


async def delete_session(request: Request) -> Response:
    sid = request.path_params["sid"]
    await asyncio.to_thread(close_session, sid)
    return Response(status_code=204)


async def close_session_beacon(request: Request) -> Response:
    """POST twin of DELETE /sessions/{sid} for navigator.sendBeacon,
    which can only POST. Fired by the frontend's pagehide handler —
    the fast path of the simple disconnect semantics (close page =
    close session)."""
    sid = request.path_params["sid"]
    await asyncio.to_thread(close_session, sid)
    return Response(status_code=204)


async def ping_session(request: Request) -> Response:
    """Page keepalive (Phase F): the kernel pings every 60s while the
    page is open, so the idle reaper's DDL means "page gone", never
    "user thinking"."""
    _touch(request.path_params["sid"])
    return Response(status_code=204)


_BG_TASKS: set = set()


async def create_session(request: Request) -> Response:
    """Session connect. The id is minted by the caller (the JupyterLite API
    server) and passed via header/body; this is the backend's connect hook:
    kick off the CPU prewarm (port of the marimo ws.py connect hook) in the
    background and return immediately."""
    body: dict = {}
    try:
        body = await request.json()
    except Exception:
        body = {}
    sid = _session_id(request, body)
    if not sid:
        return JSONResponse({"error": "session_id required"}, status_code=400)
    from looseleaf_backend.dispatcher import (
        prewarm_cpu_worker,
        register_prewarm_task,
    )
    _touch(sid)
    task = asyncio.create_task(prewarm_cpu_worker(sid))
    _BG_TASKS.add(task)
    task.add_done_callback(_BG_TASKS.discard)
    # Registered so the run path awaits it before its own CPU acquire
    # (prevents the prewarm/first-run double-spawn).
    register_prewarm_task(sid, task)
    return JSONResponse({"session_id": sid, "prewarm": "started"})


async def _proxy_to_cpu_worker(request: Request, path: str) -> Response:
    """Proxy a completion/inspection request to the session's warm CPU
    worker (persistent, holds the namespace + IPython completer). Best-
    effort: an empty reply if no warm worker exists yet."""
    body = await request.json()
    sid = _session_id(request, body)
    if not sid:
        return JSONResponse({"error": "session_id required"}, status_code=400)
    body["session_id"] = sid
    from looseleaf_backend.dispatcher import _cpu_pool_for_session
    url = None
    try:
        pool = _cpu_pool_for_session(sid)
        url = pool.get_session_worker_url(sid) if pool else None
    except Exception:
        url = None
    empty = ({"matches": [], "cursor_start": body.get("cursor_pos", 0),
              "cursor_end": body.get("cursor_pos", 0)} if path == "complete"
             else {"found": False, "data": {}})
    if url is None:
        return JSONResponse(empty)
    try:
        import httpx

        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.post(f"{url}/{path}", json=body)
        return JSONResponse(resp.json())
    except Exception:
        return JSONResponse(empty)


async def complete(request: Request) -> Response:
    return await _proxy_to_cpu_worker(request, "complete")


async def inspect(request: Request) -> Response:
    return await _proxy_to_cpu_worker(request, "inspect")


async def health(_request: Request) -> Response:
    return JSONResponse({"ok": True})


# ── lifespan: ray attach, host agent, pool threads ────────────────────


@contextlib.asynccontextmanager
async def lifespan(app: Starlette) -> AsyncIterator[None]:
    # A deployed server is always enabled (09-config-contract 1.3:
    # the LOOSELEAF_ENABLE gate and its opposite-default twin in
    # runtime.py are gone).
    agent = None
    address = os.environ.get("LOOSELEAF_RAY_ADDRESS", "").strip()
    if address:
        try:
            import ray
            if not ray.is_initialized():
                ns = os.environ.get("LOOSELEAF_RAY_NAMESPACE", "looseleaf")
                ray.init(address=address, namespace=ns, ignore_reinit_error=True, logging_level="ERROR")
                LOGGER.info("ray attached: address=%s namespace=%s", address, ns)
        except Exception as exc:
            LOGGER.warning("ray.init(address=%r) failed: %s", address, exc)
    if os.environ.get("LOOSELEAF_HOST_ID", "").strip():
        try:
            from looseleaf_backend.host_agent import agent_from_env
            from looseleaf_backend.host_registry import _shared_redis_client
            agent = agent_from_env(_shared_redis_client())
            agent.start_background_thread()
            LOGGER.info("HostAgent started")
        except Exception as exc:
            LOGGER.warning("HostAgent failed to start: %s", exc)
    try:
        from looseleaf_backend.cpu_pool import start_cpu_pool_cleanup_thread
        from looseleaf_backend.gpu_pool import start_gpu_pool_recovery_thread
        start_gpu_pool_recovery_thread()
        start_cpu_pool_cleanup_thread()
    except Exception as exc:
        LOGGER.debug("pool reaper threads not started: %s", exc)
    try:
        from looseleaf_backend.session_reaper import (
            start_session_reaper_thread,
        )
        start_session_reaper_thread()
    except Exception as exc:
        LOGGER.debug("session reaper not started: %s", exc)
    try:
        yield
    finally:
        if agent is not None:
            try:
                agent.stop()
            except Exception:
                pass


def create_app() -> Starlette:
    return Starlette(
        routes=[
            Route("/health", health, methods=["GET"]),
            Route("/run", run, methods=["POST"]),
            Route("/prefetch", prefetch, methods=["POST"]),
            Route("/metrics", metrics, methods=["GET"]),
            Route("/sessions", create_session, methods=["POST"]),
            Route("/sessions/{sid}", delete_session, methods=["DELETE"]),
            Route("/sessions/{sid}/close", close_session_beacon, methods=["POST"]),
            Route("/sessions/{sid}/ping", ping_session, methods=["POST"]),
            Route("/complete", complete, methods=["POST"]),
            Route("/inspect", inspect, methods=["POST"]),
        ],
        middleware=[Middleware(
            CORSMiddleware,
            # Same knob as the jupyter-server app (09-config-contract
            # 1.4). The backend normally sits behind 8998 on loopback;
            # "*" is the dev default, not a deployment recommendation.
            allow_origins=[
                o.strip()
                for o in os.environ.get(
                    "LOOSELEAF_CORS_ORIGINS", "*"
                ).split(",")
                if o.strip()
            ],
            allow_methods=["*"],
            allow_headers=["*"],
        )],
        lifespan=lifespan,
    )


app = create_app()
