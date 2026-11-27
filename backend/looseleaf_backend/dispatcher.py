"""Dispatcher: route a run to a worker, acquire it, stream its output.

Ported from LooseLeaf-on-marimo (``marimo/_server/serverless/dispatcher.py``)
with the marimo-facing half removed. What is kept verbatim is the
scheduling core: placement (with GreedyDual eviction), manifest-aware
GPU promotion, warm-worker reuse, cross-host arena/blob pull kickoff,
zygote spawn with package hints, ready-wait, CPU pool acquire with one
retry. What is new is the *shape* of the entry points: instead of
``dispatch_run(app_state, RunRequest) -> marimo CellOp writes over the
session WebSocket``, this module exposes

    route(session_id, req)          -> "gpu" | "cpu"     (pure decision)
    acquire_worker(session_id, req) -> AcquiredWorker    (url + cleanup)
    run_cell_stream(session_id, req)-> AsyncIterator[bytes]  SSE passthrough

so a Starlette server (``looseleaf_backend.server``) can return the
worker's SSE stream directly to the Jupyter kernel adapter. The worker's
own /run emits the Jupyter-facing contract (stream / execute_result /
display_data / error / done); this module does not synthesize output.
"""
from __future__ import annotations

import asyncio
import os
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Callable, Optional

import logging
from looseleaf_backend.gpu_pool import (
    GpuWorkerManager,
    RedisGpuPool,
)
from looseleaf_backend.cpu_pool import (
    CpuContainerManager,
    RedisCpuPool,
    start_cpu_pool_cleanup_thread,
)
from looseleaf_backend.zygote_pool import ZygoteWorkerManager
from looseleaf_backend import host_registry
from looseleaf_backend.placement import (
    PlacementRequest,
    PlacementResult,
    PlacementService,
    orchestrate_evict_and_advance_clock,
)


def _is_local_host(host_id: str) -> bool:
    """True iff ``host_id`` is the looseleaf-server's own HOST_ID.

    The looseleaf-server can ``docker run`` CPU containers on its own host
    via a local Docker daemon; it cannot reach other hosts' daemons.
    Callers pass ``container_manager`` to ``pool.acquire()`` only when
    this returns True. Remote hosts' pools route through HTTP RPC to
    the per-host HostAgent (``host_agent_url``) instead.
    """
    self_host = os.environ.get("LOOSELEAF_HOST_ID", "").strip()
    return bool(self_host) and self_host == host_id


# Cross-machine: placement service is a singleton for this looseleaf-server
# process. It consults the cluster config + Redis heartbeats to pick a
# host for each session.
_placement_singleton: Optional[PlacementService] = None


def _get_placement() -> PlacementService:
    global _placement_singleton
    if _placement_singleton is None:
        cluster = host_registry.get_cluster()
        gpu_reg = host_registry.get_gpu_registry()
        if gpu_reg.all_pools():
            client = gpu_reg.all_pools()[0]._redis
        else:
            client = host_registry._shared_redis_client()
        _placement_singleton = PlacementService(cluster, client)
    return _placement_singleton


def _resolve_gpu_placement(
    sid: str, required_packages: tuple[str, ...] = ()
) -> Optional[PlacementResult]:
    """Return a :class:`PlacementResult` for this session's GPU work.

    Precedence: warm_worker host → placement. A warm worker is a stronger
    signal than placement (the worker is live on that host, moving it now
    would cost a migration); we return a synthetic
    ``PlacementResult(reason="warm_worker", evict_target=None)`` in that
    case so callers can treat the warm and cold paths uniformly.

    The ``evict_target`` field is only populated when placement chose a
    saturated host and the caller must run /evict on a victim sid before
    the spawn can succeed (Phase 3 GreedyDual eviction).
    """
    gpu_registry = host_registry.get_gpu_registry()
    for host_id in gpu_registry.all_hosts():
        try:
            warm = gpu_registry.for_host(host_id).get_warm_worker(sid)
        except Exception:
            continue
        if warm is not None:
            chosen = warm.get("host_id") or host_id
            return PlacementResult(
                host_id=chosen, reason="warm_worker", evict_target=None,
            )
    placement = _get_placement()
    return placement.place_gpu(
        PlacementRequest(
            session_id=sid, required_packages=tuple(required_packages),
        )
    )


def _resolve_gpu_host(
    sid: str, required_packages: tuple[str, ...] = ()
) -> Optional[str]:
    """Back-compat shim: return just the host_id from placement.

    New callers should prefer :func:`_resolve_gpu_placement` so they can
    see ``evict_target``; legacy callers that don't need eviction can
    keep this thinner shape.
    """
    res = _resolve_gpu_placement(sid, required_packages)
    return res.host_id if res is not None else None


async def _evict_and_maybe_replace(
    sid: str,
    required_packages: tuple[str, ...],
    placement_res: PlacementResult,
    pool: RedisGpuPool,
) -> tuple[Optional[PlacementResult], Optional[RedisGpuPool], Optional[str]]:
    """Run /evict on ``placement_res.evict_target``; on failure, re-run
    placement once with a fresh candidate.

    Returns ``(placement_res, pool, host_id)`` — all ``None`` when no
    spawn slot can be obtained even after retry.
    """
    assert placement_res.evict_target is not None

    LOGGER.info(
        "Placement requires eviction: sid=%s host=%s victim=%s reason=%s",
        sid, placement_res.host_id,
        placement_res.evict_target, placement_res.reason,
    )
    evicted = await orchestrate_evict_and_advance_clock(
        pool, placement_res.host_id, placement_res.evict_target,
    )
    if evicted:
        return placement_res, pool, placement_res.host_id

    LOGGER.info(
        "Evict failed for victim=%s; retrying placement sid=%s",
        placement_res.evict_target, sid,
    )
    retry = _resolve_gpu_placement(sid, required_packages)
    if retry is None:
        return None, None, None

    retry_pool = _gpu_pool_for_host(retry.host_id)
    if retry.evict_target is None:
        return retry, retry_pool, retry.host_id

    evicted2 = await orchestrate_evict_and_advance_clock(
        retry_pool, retry.host_id, retry.evict_target,
    )
    if evicted2:
        return retry, retry_pool, retry.host_id
    return None, None, None


def _resolve_cpu_host(sid: str) -> Optional[str]:
    placement = _get_placement()
    res = placement.place_cpu(PlacementRequest(session_id=sid))
    return res.host_id if res is not None else None


def _get_gpu_container_manager(host_id: str) -> GpuWorkerManager:
    """Return the zygote-backed GPU worker manager for ``host_id``.

    Registry-based: one manager per GPU host, constructed once from the
    cluster config. Raises if the host has no zygote configured.
    """
    return host_registry.get_zygote_registry().for_host(host_id)


def _maybe_kickoff_arena_pull(
    sid: str,
    target_host_id: str,
    *,
    min_vars: Optional[list[str]] = None,
) -> Optional[asyncio.Task[Any]]:
    """ARENA_POOL_DESIGN Phase 5: per-region cross-host pull.

    Thin wrapper around ``_maybe_kickoff_pool_pull`` kept to preserve
    the API name used by the /prefetch and /run endpoints.

    Returns a task the caller should ``await`` before POSTing /run
    or /warmup to the worker. Returns ``None`` when no migration is
    needed.
    """
    return _maybe_kickoff_pool_pull(sid, target_host_id, min_vars)


def _maybe_kickoff_pool_pull(
    sid: str,
    target_host_id: str,
    min_vars: Optional[list[str]] = None,
) -> Optional[asyncio.Task[Any]]:
    """ARENA_POOL_DESIGN Phase 4: cross-host per-region pull.

    Walks the closure to find foreign regions (GPU + OOB), then issues
    ``pool_pull_regions`` to the target actor in parallel per src_host.
    After all pulls succeed, fire-and-forget ``pool_free_regions`` on
    each src to reclaim slots, and writes ``gpu_arena_last_home`` as
    placement hint.

    Returns the asyncio task the caller should ``await`` before POST /run.
    Returns ``None`` when there's nothing to pull.
    """
    try:
        regions_by_src, _region_to_uid = _compute_cross_host_pool_regions(
            sid, list(min_vars or ()), target_host_id,
        )
    except Exception as exc:
        LOGGER.warning(
            "pool-pull kickoff: closure compute failed sid=%s err=%s",
            sid, exc,
        )
        return None
    try:
        blobs_by_src = _compute_cross_host_unit_blobs(
            sid, list(min_vars or ()), target_host_id,
        )
    except Exception as exc:
        LOGGER.warning(
            "pool-pull kickoff: blob closure compute failed sid=%s err=%s",
            sid, exc,
        )
        blobs_by_src = {}
    if not regions_by_src and not blobs_by_src:
        return None

    try:
        import ray as _ray
        from looseleaf_backend.arena_actor import get_arena_actor
    except Exception as exc:
        LOGGER.info("pool-pull kickoff: ray unavailable: %s", exc)
        return None

    try:
        target_actor = get_arena_actor(target_host_id)
    except Exception as exc:
        LOGGER.warning(
            "pool-pull kickoff: target actor lookup failed sid=%s "
            "target=%s err=%s",
            sid, target_host_id, exc,
        )
        return None

    _total_regions = sum(len(rs) for rs in regions_by_src.values())
    _total_bytes = sum(
        sz for rs in regions_by_src.values() for _rid, sz in rs
    )
    _total_blobs = sum(len(us) for us in blobs_by_src.values())
    _src_host_set = set(regions_by_src) | set(blobs_by_src)
    LOGGER.info(
        "pool-pull kickoff: sid=%s target=%s n_src_hosts=%d "
        "n_regions=%d bytes=%d n_blobs=%d",
        sid, target_host_id, len(_src_host_set),
        _total_regions, _total_bytes, _total_blobs,
    )

    try:
        from looseleaf_backend._log import dlog as _dlog
        _dlog(
            level=1, depth=1, tag="POOL-PREFETCH",
            msg=(
                f"sid={sid} target={target_host_id} "
                f"n_src_hosts={len(_src_host_set)} "
                f"n_regions={_total_regions} "
                f"bytes={_total_bytes} "
                f"n_blobs={_total_blobs}"
            ),
        )
    except Exception:
        pass

    try:
        _redis_client = _get_placement()._redis
    except Exception:
        _redis_client = None

    async def _await_pool_pull() -> None:
        # 1. Kick off per-src region pulls AND blob pulls in parallel.
        #    Each region pull is one target_actor.pool_pull_regions call
        #    carrying the regions bucketed for that src; each blob pull
        #    is one target_actor.pull_unit_blobs call. Both use MSG_ZEROCOPY
        #    on independent ephemeral TCP sockets — region pull mmaps the
        #    pool, blob pull mmaps each unit_*.pkl file. They run
        #    concurrently per src without contending.
        # 17·D1 (region half): every region we are about to pull is,
        # by the overlay's account, owned by a *foreign* host — so any
        # slot the TARGET still holds for it is stale by definition
        # (e.g. the fire-forget source-free of an earlier migration
        # away was lost). Free those first so the pull's idempotent
        # "already local" skip can never resurrect old bytes. A racing
        # kickoff that just pulled loses its copy and re-pulls — one
        # redundant transfer, never staleness.
        _all_rids = [
            rid for specs in regions_by_src.values() for rid, _sz in specs
        ]
        if _all_rids:
            try:
                _freed = await asyncio.to_thread(
                    _ray.get,
                    target_actor.pool_free_regions.remote(sid, _all_rids),
                )
                if _freed.get("freed"):
                    LOGGER.warning(
                        "pool-pull kickoff: freed %d STALE local region "
                        "slot(s) on target %s before pull (sid=%s) — a "
                        "prior migration's source-free was likely lost",
                        _freed["freed"], target_host_id, sid,
                    )
            except Exception as exc:
                LOGGER.warning(
                    "pool-pull kickoff: stale-slot pre-free failed "
                    "sid=%s err=%s (continuing; pull may skip stale "
                    "local slots)",
                    sid, exc,
                )

        pull_refs = []
        for src_host, specs in regions_by_src.items():
            try:
                ref = target_actor.pool_pull_regions.remote(
                    sid=sid,
                    src_host_id=src_host,
                    region_specs=list(specs),
                )
                pull_refs.append((src_host, list(specs), ref))
            except Exception as exc:
                LOGGER.warning(
                    "pool-pull kickoff: remote call failed sid=%s "
                    "src=%s err=%s",
                    sid, src_host, exc,
                )
        blob_refs: list[tuple[str, list[str], Any]] = []
        for src_host, blob_names in blobs_by_src.items():
            try:
                ref = target_actor.pull_unit_blobs.remote(
                    sid=sid,
                    src_host_id=src_host,
                    filenames=list(blob_names),
                )
                blob_refs.append((src_host, list(blob_names), ref))
            except Exception as exc:
                LOGGER.warning(
                    "pool-pull kickoff: blob remote call failed sid=%s "
                    "src=%s err=%s",
                    sid, src_host, exc,
                )
        # Wait for ALL pulls. If any fails, the exception propagates;
        # caller's ``await`` surfaces a 5xx to /run and the user retries.
        for src_host, specs, ref in pull_refs:
            try:
                await asyncio.to_thread(_ray.get, ref)
            except Exception as exc:
                LOGGER.warning(
                    "pool-pull kickoff: pull failed sid=%s src=%s "
                    "n=%d err=%s",
                    sid, src_host, len(specs), exc,
                )
                raise
        for src_host, blob_names, ref in blob_refs:
            try:
                await asyncio.to_thread(_ray.get, ref)
            except Exception as exc:
                LOGGER.warning(
                    "pool-pull kickoff: blob pull failed sid=%s src=%s "
                    "n=%d err=%s",
                    sid, src_host, len(blob_names), exc,
                )
                raise

        # 2. Update the pool_owner overlay: every pulled region now
        #    lives on target. One pipelined HSET covers all sources.
        try:
            from looseleaf_backend.arena_actor import (
                pool_owner_hset,
            )
            _all_pulled: dict[int, str] = {}
            for _src_host, specs, _ref in pull_refs:
                for rid, _sz in specs:
                    _all_pulled[int(rid)] = target_host_id
            pool_owner_hset(_redis_client, sid, _all_pulled)
        except Exception as exc:
            LOGGER.warning(
                "pool-pull kickoff: overlay HSET failed sid=%s err=%s "
                "(falls back to manifest origin host on next read)",
                sid, exc,
            )

        # 4. Fire-and-forget pool_free_regions per src. Best-effort —
        #    a stale region on the source is reclaimed by session-end
        #    fan-out anyway.
        for src_host, specs, _ref in pull_refs:
            try:
                src_actor = get_arena_actor(src_host)
                src_actor.pool_free_regions.remote(
                    sid=sid,
                    region_ids=[int(rid) for rid, _sz in specs],
                )
                try:
                    from looseleaf_backend._log import dlog as _dlog
                    _dlog(
                        level=1, depth=1, tag="POOL-RELEASE-SRC",
                        msg=(
                            f"sid={sid} src={src_host} "
                            f"n_regions={len(specs)}"
                        ),
                    )
                except Exception:
                    pass
            except Exception as exc:
                LOGGER.warning(
                    "pool-pull kickoff: fire-forget free failed sid=%s "
                    "src=%s err=%s",
                    sid, src_host, exc,
                )

        # 5. Update gpu_arena_last_home as placement hint. No
        #    release_arena_bin in pool mode — no whole arena.bin file
        #    to release (per-region free above handled that).
        if _redis_client is not None:
            try:
                from looseleaf_backend.placement import (
                    SESSION_GPU_HOME_KEY_FMT,
                )
                _redis_client.set(
                    SESSION_GPU_HOME_KEY_FMT.format(sid=sid),
                    target_host_id,
                    ex=7 * 24 * 3600,
                )
            except Exception as exc:
                LOGGER.warning(
                    "pool-pull kickoff: last_home writeback failed "
                    "sid=%s err=%s", sid, exc,
                )

    return asyncio.create_task(_await_pool_pull())


def _compute_oob_writer_to_idxs(
    sid: str, min_vars: list[str], target: str,
) -> dict[str, list[int]]:
    """Fix 2: walk ``manifest.units`` closure and bucket needed buf_idxs
    by each unit's ``oob_host``. Target's own-written idxs are excluded
    (they're in target's local layout + bytes already).

    Returns ``{writer_host: [buf_idx, ...]}``. Empty dict = nothing to
    pull (session has no OOB, or all OOB is on target already).
    """
    from looseleaf_backend.manifest import PersistenceManifest
    from looseleaf_backend.checkpoint import _compute_unit_closure

    redis_client = _get_placement()._redis
    manifest = PersistenceManifest.load_redis(redis_client, sid)
    if manifest is None or not manifest.units:
        return {}

    required_uids = _compute_unit_closure(manifest, set(min_vars or []))
    writer_to_idxs: dict[str, list[int]] = {}
    for uid in required_uids:
        entry = manifest.units.get(uid)
        if entry is None:
            continue
        rng = getattr(entry, "oob_range", None)
        host = getattr(entry, "oob_host", None)
        if not rng or rng[1] <= rng[0] or not host:
            continue
        if host == target:
            continue   # target wrote these — already local
        writer_to_idxs.setdefault(host, []).extend(
            range(int(rng[0]), int(rng[1]))
        )
    return writer_to_idxs


def _migration_required_uids(
    manifest: Any, min_vars: list[str], *, region_closure: bool,
) -> set:
    """Unit set a cross-host pull must cover, by migration policy.

    LOOSELEAF_MIGRATION_POLICY (09-config-contract 1.4):
      eager (default) — ALL of the session's units. On a migration the
        whole session evacuates to the new host (the downstream pull
        path already re-homes the overlay and fire-forget-frees the
        source), so a session's arena never scatters and a drained
        host actually frees. This is the paper sim's ADOPTED
        ``migrate_policy="eager"`` (paper/scripts/sim/engine.py).
      closure — only the cell's closure (region closure for pool
        regions, unit closure for blobs): smaller transfer, but
        non-closure units stay behind and stray units pin hosts.

    Either way only FOREIGN-owned units produce pulls (the callers
    filter on owner != target), so on a non-migration this is a no-op.
    """
    from looseleaf_backend.checkpoint import (
        _compute_region_closure, _compute_unit_closure,
    )

    policy = os.getenv("LOOSELEAF_MIGRATION_POLICY", "eager")
    if policy not in ("eager", "closure"):
        LOGGER.warning(
            "unknown LOOSELEAF_MIGRATION_POLICY=%r; using 'eager'", policy,
        )
        policy = "eager"
    if policy == "eager":
        return set(manifest.units.keys())
    if region_closure:
        return _compute_region_closure(manifest, set(min_vars or []))
    return _compute_unit_closure(manifest, set(min_vars or []))


def _compute_cross_host_unit_blobs(
    sid: str, min_vars: list[str], target: str,
) -> dict[str, list[str]]:
    """Phase 4: walk closure → ``{src_host: [blob_filename, ...]}`` for
    foreign-owned checkpoint-backend unit pickle blobs. Filenames are the
    generation-qualified names the manifest records (16·A1), so the
    receiver's already-local skip can never match a stale generation.

    Pool regions carry tensor bytes; each checkpoint-backend unit also
    writes ``session_base/<sid>/unit_<uid>.pkl`` (object graph + dtype/
    shape + ExternalRef placeholders). Restore needs the blob, so the
    dispatcher must pull it from whichever host wrote it.

    Owner resolution mirrors ``_compute_cross_host_pool_regions``:
      1. ``pool_owner`` overlay (region_id keyed; a unit's blob co-locates
         with its GPU slice, so the GPU region_id field is authoritative
         when present, falling back to OOB region_id for OOB-only units).
      2. ``entry.arena_host`` / ``entry.oob_host`` (immutable origin set
         at save) — covers cold cluster bring-up before the overlay
         populates.

    Ray-backend units are skipped — their blob lives in the Ray object
    store and is fetched via ``object_store.get`` on restore.
    """
    from looseleaf_backend.manifest import PersistenceManifest
    from looseleaf_backend.arena_actor import pool_owner_hgetall

    redis_client = _get_placement()._redis
    manifest = PersistenceManifest.load_redis(redis_client, sid)
    if manifest is None or not manifest.units:
        return {}

    overlay = pool_owner_hgetall(redis_client, sid)
    required_uids = _migration_required_uids(
        manifest, min_vars, region_closure=False,
    )

    src_to_blobs: dict[str, list[str]] = {}
    for uid in required_uids:
        entry = manifest.units.get(uid)
        if entry is None:
            continue
        if entry.backend != "checkpoint":
            continue
        if not entry.blob_ref:
            continue
        gpu_rid = int(uid)
        oob_rid = -int(uid) - 1
        owner = (
            overlay.get(gpu_rid)
            or overlay.get(oob_rid)
            or entry.arena_host
            or entry.oob_host
        )
        if not owner or owner == target:
            continue
        src_to_blobs.setdefault(owner, []).append(
            os.path.basename(entry.blob_ref)
        )
    return src_to_blobs


def _compute_cross_host_pool_regions(
    sid: str, min_vars: list[str], target: str,
) -> tuple[dict[str, list[tuple[int, int]]], dict[int, int]]:
    """ARENA_POOL_DESIGN Phase 4: walk closure + overlay → foreign regions.

    Returns ``(regions_by_src, region_to_uid)``:
    - ``regions_by_src``: ``{src_host: [(region_id, expected_size), ...]}``
      bucketed for parallel ``pool_pull_regions`` RPCs. region_id encoding
      mirrors Phase 3 — GPU = unit_id, OOB = -unit_id - 1.
    - ``region_to_uid``: ``{region_id: unit_id}`` so callers can map
      a placement back to its manifest entry (useful for logging).

    Closure is computed identically to ``_compute_oob_writer_to_idxs``
    so the two helpers agree on which units are needed.

    Source-of-truth for ownership:
    1. Read the pool_owner Redis overlay (authoritative for "currently
       lives at").
    2. Fall back to ``entry.arena_host`` / ``entry.oob_host`` (origin,
       set at save) when the overlay is missing a field — covers cold
       cluster bring-up before the overlay has been populated.
    """
    from looseleaf_backend.manifest import PersistenceManifest
    from looseleaf_backend.arena_actor import pool_owner_hgetall

    redis_client = _get_placement()._redis
    manifest = PersistenceManifest.load_redis(redis_client, sid)
    if manifest is None or not manifest.units:
        return {}, {}

    overlay = pool_owner_hgetall(redis_client, sid)
    # Under "closure": region closure, not unit closure (docs/design/08
    # §Wave-2, 2.5) — a consumer's referenced SIDs live in their owner's
    # region, which must be pulled even though the owner is not
    # unpickled. Under "eager" (default): all units.
    required_uids = _migration_required_uids(
        manifest, min_vars, region_closure=True,
    )

    regions_by_src: dict[str, list[tuple[int, int]]] = {}
    region_to_uid: dict[int, int] = {}

    for uid in required_uids:
        entry = manifest.units.get(uid)
        if entry is None:
            continue

        # GPU slice (region_id = unit_id ≥ 0).
        if entry.arena_layout:
            gpu_rid = int(uid)
            gpu_host = overlay.get(gpu_rid) or entry.arena_host
            if gpu_host and gpu_host != target and entry.arena_slice_size:
                regions_by_src.setdefault(gpu_host, []).append(
                    (gpu_rid, int(entry.arena_slice_size))
                )
                region_to_uid[gpu_rid] = uid

        # OOB slice (region_id = -unit_id - 1).
        if entry.oob_range and entry.oob_range[1] > entry.oob_range[0]:
            oob_rid = -int(uid) - 1
            oob_host = overlay.get(oob_rid) or entry.oob_host
            if oob_host and oob_host != target and entry.oob_slice_size:
                regions_by_src.setdefault(oob_host, []).append(
                    (oob_rid, int(entry.oob_slice_size))
                )
                region_to_uid[oob_rid] = uid

    return regions_by_src, region_to_uid

# Strong references to fire-and-forget GPU background tasks.
# Without this, asyncio tasks created via create_task() can be GC'd
# while still pending, causing "coroutine ignored GeneratorExit".
_gpu_tasks: set[asyncio.Task[None]] = set()

LOGGER = logging.getLogger(__name__)


def _bool_env(name: str) -> bool:
    return os.getenv(name, "").lower() in {"1", "true", "yes"}


async def _wait_for_cpu_ready(pool: RedisCpuPool, container_id: str) -> bool:
    timeout_s = float(
        os.getenv("LOOSELEAF_CPU_READY_WAIT_SECONDS", "30")
    )
    if timeout_s <= 0:
        return True
    ok = await asyncio.to_thread(
        pool.wait_for_container_ready,
        container_id,
        timeout_s,
    )
    if not ok:
        LOGGER.info(
            "CPU worker ready wait timed out: container=%s",
            container_id,
        )
    return ok


def _cpu_pool_for_session(session_id: str) -> Optional[RedisCpuPool]:
    """Return the CPU pool for this session's CPU host.

    Placement decides which host (existing binding honored if present).
    Returns ``None`` if no CPU host is available in the cluster.
    """
    host_id = _resolve_cpu_host(session_id)
    if host_id is None:
        return None
    pool = host_registry.get_cpu_registry().for_host(host_id)
    pool.initialize_pool()
    start_cpu_pool_cleanup_thread()
    return pool


def _gpu_pool_for_host(host_id: str) -> RedisGpuPool:
    """Return the GPU pool for the given host, initialized."""
    pool = host_registry.get_gpu_registry().for_host(host_id)
    pool.initialize_pool()
    return pool


def _gpu_worker_url(session_id: str, pool: RedisGpuPool) -> str:
    url = pool.get_session_worker_url(session_id)
    if url:
        return url.rstrip("/")
    # Cross-machine: fall back to the host's FQDN + container port.
    # Host's own port config lives in its host.json; server-side we
    # only know fqdn. Use the pool's configured container_port (real
    # value on the local host, default 9000 for remote hosts — only
    # the remote's own bringup would hand us a real port, which we
    # don't receive). Silent localhost fallback would route to the
    # wrong machine in a multi-host deployment, so no such fallback.
    cluster = host_registry.get_cluster()
    host = cluster.get(pool._config.host_id)
    return f"http://{host.fqdn}:{pool._config.container_port}"


async def _wait_for_gpu_ready(pool: RedisGpuPool, container_id: str) -> bool:
    timeout_s = float(
        os.getenv("LOOSELEAF_GPU_READY_WAIT_SECONDS", "15")
    )
    if timeout_s <= 0:
        return True
    ok = await asyncio.to_thread(
        pool.wait_for_container_ready,
        container_id,
        timeout_s,
    )
    if not ok:
        LOGGER.info(
            "GPU worker ready wait timed out: container=%s",
            container_id,
        )
    return ok


def _serialize_imports(
    imports: list[RunImport],
) -> list[dict[str, Any]]:
    """Serialize a list of RunImport into the wire-format dicts the worker
    expects. Used for both `ref_imports` and `min_imports` on the run path."""
    if not imports:
        return []
    return [
        {
            "module": entry.module,
            "definition": entry.definition,
            "imported_symbol": entry.imported_symbol,
            "import_level": entry.import_level,
        }
        for entry in imports
    ]


# Back-compat alias — older call sites may still reference the original name.
_serialize_min_imports = _serialize_imports


@dataclass
class RunImport:
    """One import binding the analysis layer resolved for a cell.

    Mirrors the frontend ``MinImportEntry`` / marimo ``ImportData``.
    """

    module: str
    definition: str
    imported_symbol: Optional[str] = None
    import_level: Optional[int] = None

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RunImport":
        return cls(
            module=str(d.get("module", "")),
            definition=str(d.get("definition", "")),
            imported_symbol=d.get("imported_symbol"),
            import_level=d.get("import_level"),
        )


@dataclass
class RunRequest:
    """A single-cell run as the Jupyter kernel adapter sends it.

    ``refs``/``defs``/``ref_imports``/``min_imports``/``target`` come from
    the browser-side DAG daemon (S_c, I_c(a), routing tag). ``target`` is
    the static hint; ``route()`` may promote it.
    """

    session_id: str
    code: str
    cell_id: Optional[str] = None
    refs: list[str] = field(default_factory=list)
    defs: list[str] = field(default_factory=list)
    ref_imports: list[RunImport] = field(default_factory=list)
    min_imports: list[RunImport] = field(default_factory=list)
    target: Optional[str] = None  # "cpu" | "gpu" | None
    num_gpus: int = 1
    # Notebook user, for fair sharing across sessions (admission.py).
    # Optional: the kernel adapter does not send one yet, so a session
    # stands for its user.
    user: Optional[str] = None

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RunRequest":
        return cls(
            session_id=str(d["session_id"]),
            code=str(d.get("code", "")),
            cell_id=d.get("cell_id"),
            refs=list(d.get("refs") or []),
            defs=list(d.get("defs") or []),
            ref_imports=[RunImport.from_dict(x) for x in (d.get("ref_imports") or [])],
            min_imports=[RunImport.from_dict(x) for x in (d.get("min_imports") or [])],
            target=d.get("target"),
            num_gpus=int(d.get("num_gpus") or 1),
            user=d.get("user") or d.get("userId"),
        )


class DispatchError(RuntimeError):
    """A run could not be placed on any worker (surfaced as an error event)."""


@dataclass
class AcquiredWorker:
    """A worker ready to run one cell, plus how to give it back."""

    url: str
    kind: str  # "gpu" | "cpu"
    session_id: str
    # Called once after the run finishes (ok or not). Ports the old
    # per-run ``finally`` blocks: GPU keeps the worker warm on success,
    # releases device/port if the worker crashed, and in strict-serverless
    # mode releases after every run; CPU releases-and-retries elsewhere.
    finish: Callable[[bool], None]


# ═══════════════════════════════════════════════════════════════════════
# Manifest-aware promotion + routing (was the top of dispatch_run)
# ═══════════════════════════════════════════════════════════════════════


def _placement_keys(req: RunRequest) -> tuple[str, ...]:
    """Zygote fitness keys: module names + ``module:definition`` class keys.

    Both are sent so cross-host placement is not blind to per-class node
    growth (see zygote.py ScoreRequest).
    """
    keys: set[str] = set()
    for e in req.ref_imports or []:
        if e.module:
            keys.add(e.module)
            if e.definition and e.definition != e.module:
                keys.add(f"{e.module}:{e.definition}")
    return tuple(sorted(keys))


@dataclass
class RouteDecision:
    target: str  # "gpu" | "cpu"
    reason: str
    # GPU-only: the placement outcome so acquire does not re-place.
    placement: Optional[PlacementResult] = None
    pool: Optional[RedisGpuPool] = None


async def route(req: RunRequest) -> RouteDecision:
    """Decide gpu/cpu for this run (the routing half of the old dispatch_run).

    Order: static tag → GPU placement (warm worker wins;
    else PlacementService, with GreedyDual eviction if it says so) → CPU
    fallthrough when nothing asked for GPU. Routing is static (docs/design/04
    §1); there is no value-side manifest promotion (04 §1.3, 06 §2).
    """
    sid = req.session_id
    # (The marimo-era LOOSELEAF_CPU_FORCE meant "no in-process fallback for
    # CPU cells"; this runtime has no in-process execution at all, so the
    # knob is gone. Routing is the static target.)
    if req.target == "cpu":
        return RouteDecision(target="cpu", reason="static-cpu")

    required_pkgs = _placement_keys(req)
    placement_res: Optional[PlacementResult] = None
    pool: Optional[RedisGpuPool] = None
    try:
        placement_res = _resolve_gpu_placement(sid, required_pkgs)
        if placement_res is None:
            raise RuntimeError("no GPU host available")
        pool = _gpu_pool_for_host(placement_res.host_id)
    except Exception as exc:
        LOGGER.info("GPU placement unavailable: %s", exc)
        if req.target == "gpu":
            raise DispatchError(f"GPU placement unavailable: {exc}") from exc
        return RouteDecision(target="cpu", reason=f"no-gpu-host: {exc}")

    # GreedyDual eviction: placement chose a saturated host with a victim.
    if placement_res.evict_target is not None:
        placement_res, pool, _ = await _evict_and_maybe_replace(
            sid, required_pkgs, placement_res, pool,
        )
        if placement_res is None or pool is None:
            if req.target == "gpu":
                raise DispatchError("no GPU host available after eviction")
            return RouteDecision(target="cpu", reason="no-gpu-after-evict")

    try:
        pool.set_last_access(sid)  # LRU tiebreak signal
    except Exception:
        pass

    # Routing is decided statically (effective-import walk, docs/design/04
    # §1); no value-side "manifest promotion" here (04 §1.3, 06 §2) —
    # a CPU worker that meets GPU-backed state fails explicitly and the
    # dispatcher re-runs on GPU (04 §1.4, pending).
    if req.target != "gpu":
        return RouteDecision(target="cpu", reason="static-cpu")
    return RouteDecision(
        target="gpu", reason="static-gpu",
        placement=placement_res, pool=pool,
    )


# ═══════════════════════════════════════════════════════════════════════
# Acquire (was the first half of _dispatch_gpu_cell / _dispatch_to_cpu_worker)
# ═══════════════════════════════════════════════════════════════════════


async def acquire_gpu_worker(req: RunRequest, pool: RedisGpuPool) -> AcquiredWorker:
    """Warm-hit → reuse; miss → arena pull ∥ zygote spawn → ready → warm.

    Faithful to the old ``_dispatch_gpu_cell`` up to the point where the
    worker URL is known, then the pre-run steps (await arena pull, flush
    CPU commits). Raises DispatchError when no worker can be had.
    """
    sid = req.session_id
    manager: Optional[GpuWorkerManager] = None
    worker_url: Optional[str] = None
    container_id: Optional[str] = None
    device_ids: Optional[str] = None
    port: Optional[int] = None
    arena_pull_task: Optional[asyncio.Task[Any]] = None

    state = pool.get_transition_state(sid)
    if state is not None:
        LOGGER.info("Waiting for transition (%s): session=%s", state, sid)
        await asyncio.to_thread(pool.wait_for_transition_done, sid)

    warm = pool.get_warm_worker(sid)
    if warm is not None:
        worker_url = warm["url"]
        device_ids = warm.get("devices")
        port = warm.get("port")
        # The Run consumes the speculation: reserved → busy (worker-side
        # BUSY marker) for the duration of /run.
        pool.clear_reserved(sid)
        LOGGER.info("Reusing warm worker: session=%s url=%s device=%s", sid, worker_url, device_ids)
    else:
        num_gpus = req.num_gpus if req.num_gpus > 1 else 1
        existing_num = pool.get_session_num_gpus(sid)
        if existing_num is not None and existing_num > 1:
            num_gpus = existing_num

        # Cross-host: pull this cell's closure in parallel with spawn.
        arena_pull_task = _maybe_kickoff_arena_pull(
            sid, pool._config.host_id, min_vars=list(req.refs or []),
        )

        container_id = pool.acquire(sid, num_gpus=num_gpus)
        if container_id is None:
            try:
                manager = _get_gpu_container_manager(pool._config.host_id)
            except Exception as exc:
                raise DispatchError(f"GPU container manager unavailable: {exc}") from exc
            # Zygote node selection hints: run path uses the broader
            # min_imports (cell's own fresh imports included).
            if hasattr(manager, "set_required_packages") and req.min_imports:
                pkg_keys: set[str] = set()
                for entry in req.min_imports:
                    if entry.module:
                        pkg_keys.add(entry.module)
                        if entry.definition and entry.definition != entry.module:
                            pkg_keys.add(f"{entry.module}:{entry.definition}")
                manager.set_required_packages(sorted(pkg_keys))
            if hasattr(manager, "set_session_data_mounts"):
                manager.set_session_data_mounts(sid)
            container_id = await pool.acquire_with_start_lock(
                sid, container_manager=manager, num_gpus=num_gpus,
            )
        if container_id is None:
            raise DispatchError("No GPU containers available")

        if not pool.is_container_ready(container_id):
            LOGGER.info("Waiting for GPU worker ready: container=%s", container_id)
            ready_ok = await _wait_for_gpu_ready(pool, container_id)
            LOGGER.info("GPU worker ready: container=%s ok=%s", container_id, ready_ok)

        worker_url = pool.get_session_worker_url(sid)
        if worker_url:
            worker_url = worker_url.rstrip("/")
        device_ids = pool._decode(pool._redis.get(pool._session_device_key(sid)))
        if not worker_url:
            if device_ids:
                worker_url = _gpu_worker_url(sid, pool)
            else:
                raise DispatchError("GPU worker failed to start (stale session state)")
        port = pool.get_container_port(container_id)
        if worker_url and port is not None:
            pool.set_warm_worker(sid, worker_url, device_ids or "", port)
        LOGGER.info(
            "Dispatching to GPU worker: %s (container=%s device=%s port=%s)",
            worker_url, container_id, device_ids, port,
        )

    if arena_pull_task is not None:
        try:
            await arena_pull_task
        except Exception as exc:
            LOGGER.warning("arena-pull kickoff failed (worker will retry): sid=%s err=%s", sid, exc)

    def _finish(ok: bool) -> None:
        # Keep-alive: worker owns its lifecycle on success. If it crashed
        # it cannot release — we do. Strict serverless: release after
        # every successful run (eager save already committed state).
        if not ok:
            try:
                pool.release_after_cell(sid)
            except Exception:
                LOGGER.debug("release_after_cell failed", exc_info=True)
        elif _bool_env("LOOSELEAF_EVAL_RELEASE_PER_CELL"):
            # Eval-only knob: tear the worker down after every run to
            # reproduce the paper's per-cell cold-start measurement
            # mode. Never set in normal deployments (09-config-contract
            # 1.1; the old name was LOOSELEAF_STRICT_SERVERLESS).
            try:
                cm = _get_gpu_container_manager(pool._config.host_id)
                pool.release(sid, container_manager=cm)
            except Exception as exc:
                LOGGER.warning("Strict-mode release failed: session=%s err=%s", sid, exc)

    assert worker_url is not None
    return AcquiredWorker(url=worker_url, kind="gpu", session_id=sid, finish=_finish)


async def acquire_cpu_worker(req: RunRequest) -> AcquiredWorker:
    """CPU pool acquire for the run path. Waits for a still-running
    connect-time prewarm first so it reuses that container instead of
    racing it into a double-spawn, then does the actual acquire."""
    await _await_prewarm(req.session_id)
    return await _acquire_cpu_worker_core(req)


async def _acquire_cpu_worker_core(req: RunRequest) -> AcquiredWorker:
    """The actual CPU pool acquire (with the old one-shot release-and-retry
    folded into ``finish``), or the env-configured single worker URL. No
    prewarm await — the prewarm path itself calls this directly, so it must
    not wait on its own task."""
    sid = req.session_id
    pool = _cpu_pool_for_session(sid)
    if pool is None:
        raise DispatchError("no CPU host available for this session")
    # Only this server's own host may docker-run; other hosts' containers
    # are pre-started by their agents and found via Redis.
    manager: Optional[CpuContainerManager]
    if _is_local_host(pool._config.host_id):
        try:
            manager = CpuContainerManager.from_env()
        except Exception as exc:
            raise DispatchError(f"CPU container manager unavailable: {exc}") from exc
    else:
        manager = None

    async def _acquire() -> Optional[str]:
        existing_id = pool.get_session_container(sid)
        container_id = pool.acquire(sid, container_manager=manager)
        if container_id is None:
            return None
        is_new = existing_id is None or existing_id != container_id
        pool.heartbeat(sid)
        url = pool.get_session_worker_url(sid)
        if url is None:
            pool.release(sid, container_manager=manager)
            return None
        if is_new and not await _wait_for_cpu_ready(pool, container_id):
            LOGGER.info("CPU worker ready wait failed; releasing container")
            pool.release(sid, container_manager=manager)
            return None
        return url

    url = await _acquire()
    if url is None:
        # One retry after a release (old behavior).
        pool.release(sid, container_manager=manager)
        url = await _acquire()
    if url is None:
        raise DispatchError("CPU pool exhausted")

    def _finish(ok: bool) -> None:
        if not ok:
            try:
                pool.release(sid, container_manager=manager)
            except Exception:
                LOGGER.debug("cpu release after failure failed", exc_info=True)

    return AcquiredWorker(url=url, kind="cpu", session_id=sid, finish=_finish)


# Per-session prewarm task, so the run path can wait for a still-running
# connect-time prewarm before its own CPU acquire — otherwise the two
# acquires race, both see "no container for this session", and each spawns
# one (double-spawn). Mirrors marimo's ``session._cpu_prewarm_task`` +
# dispatcher await.
_PREWARM_TASKS: dict[str, "asyncio.Task"] = {}


def register_prewarm_task(session_id: str, task: "asyncio.Task") -> None:
    _PREWARM_TASKS[session_id] = task
    task.add_done_callback(lambda _t: _PREWARM_TASKS.pop(session_id, None))


async def _await_prewarm(session_id: str) -> None:
    task = _PREWARM_TASKS.get(session_id)
    if task is not None and not task.done():
        LOGGER.info("Waiting for CPU prewarm to complete: %s", session_id)
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=30)
        except Exception as exc:
            LOGGER.warning("CPU prewarm wait failed for %s: %s", session_id, exc)


async def prewarm_cpu_worker(session_id: str) -> Optional[str]:
    """Session-connect CPU prewarm (port of the marimo ws.py connect hook).

    Spawns/acquires the session's CPU worker now and calls its ``/warmup``
    so the first CPU cell does not pay container boot + the save-path
    imports (``unit_graph`` → ``checkpoint`` → torch, ~2.5 s in the CPU
    image). Gated by ``LOOSELEAF_CPU_PREWARM_ON_CONNECT`` (default on) and
    the CPU pool being enabled. Best-effort: returns the worker URL or
    None; never raises.
    """
    if os.getenv("LOOSELEAF_CPU_PREWARM_ON_CONNECT", "true").lower() not in {"1", "true", "yes"}:
        return None
    try:
        req = RunRequest(session_id=session_id, code="", cell_id=None, refs=[], defs=[],
                         ref_imports=[], min_imports=[], target="cpu", num_gpus=0)
        worker = await _acquire_cpu_worker_core(req)
    except Exception as exc:
        LOGGER.info("CPU prewarm: acquire failed for %s: %s", session_id, exc)
        return None
    try:
        import httpx
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(f"{worker.url}/warmup", params={"session_id": session_id})
            LOGGER.info("CPU prewarm: %s → %s", session_id, resp.json())
    except Exception as exc:
        LOGGER.info("CPU prewarm: warmup call failed for %s: %s", session_id, exc)
    return worker.url


async def acquire_worker(req: RunRequest) -> AcquiredWorker:
    """route() then acquire on the chosen side.

    With a scheduling policy configured (``LOOSELEAF_SCHED_POLICY``, see
    admission.py), a GPU-targeted run that finds the pool exhausted waits
    in the admission queue instead of failing; the policy picks which
    waiting run acquires next. Unset (the default), this is exactly the
    old path.
    """
    if req.target == "gpu":
        from looseleaf_backend.admission import get_admission
        adm = get_admission()
        if adm is not None:
            return await adm.acquire(req, lambda: _route_and_acquire(req))
    return await _route_and_acquire(req)


async def _route_and_acquire(req: RunRequest) -> AcquiredWorker:
    decision = await route(req)
    if decision.target == "gpu":
        assert decision.pool is not None
        return await acquire_gpu_worker(req, decision.pool)
    return await acquire_cpu_worker(req)


# ═══════════════════════════════════════════════════════════════════════
# Run: stream the worker's SSE through (no synthesis)
# ═══════════════════════════════════════════════════════════════════════


def worker_run_payload(req: RunRequest) -> dict[str, Any]:
    """Body POSTed to a worker's /run (both worker kinds accept it)."""
    return {
        "session_id": req.session_id,
        "cell_id": req.cell_id,
        "code": req.code,
        "refs": req.refs,
        "defs": req.defs,
        # ref_imports drives warmup binding; min_imports is shipped once to
        # the zygote at exec time so the tree learns fresh imports.
        "ref_imports": _serialize_imports(req.ref_imports),
        "min_imports": _serialize_imports(req.min_imports),
    }


async def run_cell_stream(req: RunRequest) -> AsyncIterator[bytes]:
    """Acquire a worker and yield its /run stream as the Jupyter SSE contract.

    Both workers speak the Jupyter contract natively (Stage C/D put IPython
    on both), so this is a passthrough plus acquire/finish bookkeeping. A
    DispatchError before any byte is streamed is raised to the caller
    (server turns it into an ``error`` event); a failure mid-stream is
    reported via finish(False) and re-raised.
    """
    import httpx

    worker = await acquire_worker(req)
    acquired_at = time.monotonic()
    ok = False
    try:
        async with httpx.AsyncClient(timeout=None) as client:
            async with client.stream(
                "POST", f"{worker.url}/run", json=worker_run_payload(req),
            ) as resp:
                if resp.status_code >= 400:
                    body = await resp.aread()
                    raise DispatchError(
                        f"{worker.kind} worker returned HTTP {resp.status_code}: "
                        f"{body[:200]!r}"
                    )
                async for chunk in resp.aiter_bytes():
                    yield chunk
        ok = True
    finally:
        try:
            worker.finish(ok)
        except Exception:
            LOGGER.debug("worker.finish failed", exc_info=True)
        if worker.kind == "gpu":
            try:
                from looseleaf_backend.admission import cell_from_run, get_admission
                adm = get_admission()
                if adm is not None:
                    adm.record_completion(req, cell_from_run(req), ok, time.monotonic() - acquired_at)
            except Exception:
                LOGGER.debug("admission completion hook failed", exc_info=True)
