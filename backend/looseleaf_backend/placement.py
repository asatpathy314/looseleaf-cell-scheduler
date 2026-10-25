# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""Session → host placement.

Phase 1 stub: a lightweight service that picks one alive host for a
session. The real affinity + zygote-tier + least-loaded policy is
Phase 4.

Current policy (Phase 1):

- **place_gpu**: if ``gpu_arena_last_home`` is set in Redis for this
  session and that host is still alive, return it (cheap same-host
  resume). Otherwise ``hash(sid) % alive_gpu_hosts``.
- **place_cpu**: if ``cpu_worker_host`` is set for this session, return
  it (CPU workers are persistent; rebinding is an error). Otherwise
  ``hash(sid) % alive_cpu_hosts``.

``alive_*_hosts`` reads the heartbeat keys the per-host ``HostAgent``
publishes. If no heartbeats exist yet (bootstrap, or agents not yet
started), the service falls back to the cluster config's host list —
this preserves single-host behavior on fresh clusters where the agent
has not yet run.
"""
from __future__ import annotations

import hashlib
import logging
import os
import threading
from dataclasses import dataclass, field
from typing import Any, Optional

from looseleaf_backend.cluster_config import ClusterConfig

LOGGER = logging.getLogger("looseleaf.placement")


# Max wall time spent fanning out zygote score probes to candidate
# hosts. One dead host can't inflate placement latency by N * timeout
# because probes run in parallel — deadline bounds the worst case.
_ZYGOTE_PROBE_DEADLINE_S = 1.5


HEARTBEAT_KEY_FMT = "looseleaf:host:{host_id}:heartbeat"
SESSION_CPU_HOME_KEY_FMT = (
    "looseleaf:session:{sid}:cpu_worker_host"
)
SESSION_GPU_HOME_KEY_FMT = (
    "looseleaf:session:{sid}:gpu_arena_last_home"
)


@dataclass(frozen=True)
class PlacementRequest:
    session_id: str
    required_packages: tuple[str, ...] = ()
    num_gpus: int = 1


@dataclass(frozen=True)
class PlacementResult:
    host_id: str
    reason: str  # see below
    evict_target: Optional[str] = None  # Phase 3: sid to evict before spawning

    # Reason vocabulary (Phase 3):
    #   "affinity_free"        — last_home alive and has free GPU; no evict
    #   "affinity_local_evict" — last_home alive but full; evict_target on it
    #                            (affinity policy only)
    #   "spread_free"          — picked from free-GPU candidates by zygote score
    #                            (affinity policy)
    #   "fill_first"           — most-loaded free-GPU candidate (consolidate)
    #   "evict_cross_host"     — no free GPU anywhere; evict_target's host is the winner
    # (Old "affinity" / "base_tier" / "tier:..." strings collapsed
    # into the above; "hash" / "last_home" were aspirational and
    # never returned in practice.)


class PlacementService:
    def __init__(
        self,
        cluster: ClusterConfig,
        redis_client: Any,
        policy: Optional[str] = None,
    ) -> None:
        self._cluster = cluster
        self._redis = redis_client
        # Placement policy for the miss path (a session's existing warm
        # worker is always reused upstream in ``gpu_pool.acquire`` — the
        # policy only decides where a NEW container spawns):
        #   "affinity"    — locality-first (current deployed behavior):
        #                   last_home wins even at the cost of evicting
        #                   on it while other hosts have free slots;
        #                   free candidates ranked to SPREAD.
        #   "consolidate" — fill-first with last_home preference kept:
        #                   a free slot anywhere beats evicting, free
        #                   candidates ranked most-loaded first so the
        #                   tail of hosts stays empty and can
        #                   drain/scale-in. (Baseline in the paper sim.)
        #   "hitfirst"    — the paper's ADOPTED Alg. 1 (sim
        #                   migrate/place stack, engine.py): NO home
        #                   preference at all on a miss — fill-first
        #                   over hosts with a free slot ("a free slot
        #                   anywhere beats evicting"), else evict the
        #                   cluster-wide min-L idle victim. Pairs with
        #                   LOOSELEAF_MIGRATION_POLICY=eager, which
        #                   moves the whole session to wherever
        #                   placement lands it.
        if policy is None:
            policy = os.getenv("LOOSELEAF_PLACEMENT_POLICY", "hitfirst")
        if policy not in ("affinity", "consolidate", "hitfirst"):
            LOGGER.warning(
                "unknown LOOSELEAF_PLACEMENT_POLICY=%r; using 'hitfirst'",
                policy,
            )
            policy = "hitfirst"
        self._policy = policy

    # ------------------------------------------------------------------
    # Liveness
    # ------------------------------------------------------------------

    def alive_gpu_hosts(self) -> list[str]:
        return self._alive_filter(
            [h.host_id for h in self._cluster.gpu_hosts()]
        )

    def alive_cpu_hosts(self) -> list[str]:
        return self._alive_filter(
            [h.host_id for h in self._cluster.cpu_hosts()]
        )

    def _alive_filter(self, candidate_host_ids: list[str]) -> list[str]:
        """Filter by heartbeat presence; bootstrap-fallback to all.

        If *no* heartbeats exist for any candidate, we assume the
        HostAgent has not yet started (fresh cluster, test harness) and
        return the full cluster list. This keeps single-host behavior
        working without requiring an agent heartbeat.
        """
        if not candidate_host_ids:
            return []
        alive: list[str] = []
        for host_id in candidate_host_ids:
            try:
                if self._redis.exists(
                    HEARTBEAT_KEY_FMT.format(host_id=host_id)
                ):
                    alive.append(host_id)
            except Exception:
                # Redis hiccup: treat as unknown, don't panic here.
                pass
        if not alive:
            return list(candidate_host_ids)
        return alive

    # ------------------------------------------------------------------
    # Session → host bindings
    # ------------------------------------------------------------------

    def host_for_session_cpu(self, session_id: str) -> Optional[str]:
        return self._read_session_host(
            SESSION_CPU_HOME_KEY_FMT.format(sid=session_id)
        )

    def host_for_session_gpu(self, session_id: str) -> Optional[str]:
        return self._read_session_host(
            SESSION_GPU_HOME_KEY_FMT.format(sid=session_id)
        )

    def _read_session_host(self, key: str) -> Optional[str]:
        try:
            raw = self._redis.get(key)
        except Exception:
            return None
        if raw is None:
            return None
        if isinstance(raw, bytes):
            return raw.decode("utf-8")
        return str(raw)

    # ------------------------------------------------------------------
    # Placement
    # ------------------------------------------------------------------

    def place_gpu(
        self, request: PlacementRequest
    ) -> Optional[PlacementResult]:
        """Phase 3 placement with GreedyDual eviction. Stages:

        1.  Affinity — last_home alive AND has free GPU → return.
        1b. NEW: Affinity local evict — last_home alive, no free GPU,
            but has IDLE worker → return last_home + evict_target.
        2.  Capacity filter — hosts with free GPU OR IDLE worker AND
            pool byte budget for the session's footprint.
        3a. Spread free — if any candidate has free GPU, rank by
            zygote score + hash tiebreak (existing logic).
        3b. NEW: Cross-host evict — no candidate has free GPU; pick
            the host whose min-L IDLE worker has the lowest cost.

        The function stays pure (no Redis writes, no /evict RPC).
        ``PlacementResult.evict_target`` carries the victim sid;
        callers route through ``orchestrate_evict_and_advance_clock``
        to actually perform the eviction.
        """
        sid = request.session_id
        n = request.num_gpus

        alive = self.alive_gpu_hosts()
        if not alive:
            return None

        # --- Stage 1 & 1b: Affinity ---
        # hitfirst skips home preference entirely: the HIT (warm worker
        # reuse) already happened upstream, and on a miss Alg. 1 ranks
        # every free-slot host fill-first — eager migration carries the
        # state to wherever that lands.
        last = (
            None if self._policy == "hitfirst"
            else self.host_for_session_gpu(sid)
        )
        if last and last in alive:
            free_gpu = self._free_gpu_count(last)
            if free_gpu >= n:
                free_bytes = self._pool_free_bytes(last)
                LOGGER.info(
                    "placement: sid=%s winner=%s reason=affinity_free "
                    "(last_home pool_free_gib=%s)",
                    sid, last,
                    (
                        f"{free_bytes/(1<<30):.1f}"
                        if free_bytes is not None else "none"
                    ),
                )
                return PlacementResult(
                    host_id=last, reason="affinity_free",
                )

            # Stage 1b: last_home full but has IDLE worker → local evict.
            # affinity-only: under consolidate a free slot anywhere in
            # the cluster always beats evicting (falls through to the
            # capacity filter / fill-first ranking below).
            if self._policy == "affinity":
                local_victims = self._idle_victims_on(last)
                if local_victims:
                    v_sid, v_L, v_last = local_victims[0]
                    LOGGER.info(
                        "placement: sid=%s winner=%s reason=affinity_local_evict "
                        "victim=%s victim_L=%d (free_gpu=%d need=%d)",
                        sid, last, v_sid, v_L, free_gpu, n,
                    )
                    return PlacementResult(
                        host_id=last,
                        reason="affinity_local_evict",
                        evict_target=v_sid,
                    )

            LOGGER.info(
                "placement: sid=%s last_home=%s full + all BUSY "
                "(free_gpu=%d need=%d) → cross-host",
                sid, last, free_gpu, n,
            )

        # --- Stage 2: capacity filter ---
        session_footprint = self._session_pool_footprint_bytes(sid)
        required_bytes = int(session_footprint * 1.05)  # 5% pad

        # A host is eligible if its pool can fit the footprint AND it
        # either has a free GPU or has an IDLE worker we could evict.
        # Hosts with free GPU and IDLE worker pass both predicates;
        # downstream logic picks the cheaper path (free first).
        free_candidates: list[str] = []
        evict_candidates: list[str] = []
        for h in alive:
            if not _pool_has_capacity(
                self._pool_free_bytes(h), required_bytes,
            ):
                continue
            if self._free_gpu_count(h) >= n:
                free_candidates.append(h)
            elif self._idle_victims_on(h):
                evict_candidates.append(h)

        if not free_candidates and not evict_candidates:
            LOGGER.warning(
                "placement: sid=%s NO candidates (alive=%d need=%d gpus "
                "footprint_gib=%.2f) → caller retries",
                sid, len(alive), n,
                session_footprint / (1 << 30),
            )
            return None

        # --- Stage 3a: place on a free-GPU candidate (no evict cost) ---
        # affinity: rank by zygote score, then MORE free GPUs (spread).
        # consolidate: rank by FEWEST free GPUs (fill-first — pack the
        # most-loaded host so the empty tail stays drainable), zygote
        # score demoted to tiebreak.
        if free_candidates:
            scores = self._score_candidates_parallel(
                free_candidates, request.required_packages,
            )

            if self._policy in ("consolidate", "hitfirst"):
                def _rank(h: str) -> tuple[int, int, int, int]:
                    overlap, total = scores[h]
                    return (
                        -self._free_gpu_count(h), overlap, total,
                        _hash_tiebreak(sid, h),
                    )
            else:
                def _rank(h: str) -> tuple[int, int, int, int]:
                    overlap, total = scores[h]
                    return (
                        overlap, total, self._free_gpu_count(h),
                        _hash_tiebreak(sid, h),
                    )

            winner = max(free_candidates, key=_rank)
            overlap, total = scores[winner]
            _reason_head = {
                "consolidate": "fill_first",
                "hitfirst": "hitfirst_fill",
            }.get(self._policy, "spread_free")
            reason = (
                f"{_reason_head}:overlap={overlap},total={total}"
                if (overlap > 0 or total > 0)
                else _reason_head
            )
            LOGGER.info(
                "placement: sid=%s winner=%s reason=%s "
                "candidates=%d required=%s footprint_gib=%.2f scores=%s",
                sid, winner, reason, len(free_candidates),
                list(request.required_packages),
                session_footprint / (1 << 30),
                ", ".join(
                    _format_candidate(h, scores, self, h == winner)
                    for h in free_candidates
                ),
            )
            l1_detail = ", ".join(
                self._format_l1_state(h) for h in free_candidates
            )
            if l1_detail:
                LOGGER.info(
                    "placement: sid=%s l1=%s", sid, l1_detail,
                )
            return PlacementResult(host_id=winner, reason=reason)

        # --- Stage 3b: cross-host evict ---
        # Pick the host whose min-L IDLE worker has the lowest cost.
        # Tie-break by LRU (older last_access first). Final tie-break
        # by hash(sid, host) so different sessions spread out.
        best: Optional[tuple[str, str, int, float]] = None  # (host, victim, L, last_access)
        for h in evict_candidates:
            victims = self._idle_victims_on(h)
            if not victims:
                continue
            v_sid, v_L, v_last = victims[0]
            la = v_last if v_last is not None else 0.0
            tiebreak = _hash_tiebreak(sid, h)
            cand = (h, v_sid, v_L, la, tiebreak)
            if best is None:
                best = (h, v_sid, v_L, la)
                best_tiebreak = tiebreak
            else:
                # Compare (L, last_access, hash_tiebreak) lex
                if (v_L, la, tiebreak) < (
                    best[2], best[3], best_tiebreak,
                ):
                    best = (h, v_sid, v_L, la)
                    best_tiebreak = tiebreak

        if best is None:
            LOGGER.warning(
                "placement: sid=%s evict_candidates=%d but no IDLE "
                "victim found → caller retries",
                sid, len(evict_candidates),
            )
            return None

        winner_h, victim_sid, victim_L, victim_la = best
        LOGGER.info(
            "placement: sid=%s winner=%s reason=evict_cross_host "
            "victim=%s victim_L=%d victim_last_access=%.1f "
            "evict_candidates=%d",
            sid, winner_h, victim_sid, victim_L, victim_la,
            len(evict_candidates),
        )
        return PlacementResult(
            host_id=winner_h,
            reason="evict_cross_host",
            evict_target=victim_sid,
        )

    def _idle_victims_on(
        self, host_id: str,
    ) -> list[tuple[str, int, Optional[float]]]:
        """Return ``list_idle_workers(host)`` from the host's pool.

        Wraps the pool helper so tests can override without seeding
        Redis. Returns empty list on any error.
        """
        try:
            from looseleaf_backend import host_registry
            pool = host_registry.get_gpu_registry().for_host(host_id)
        except Exception:
            return []
        try:
            return pool.list_idle_workers(host_id)
        except Exception:
            return []

    def _score_candidates_parallel(
        self,
        candidates: list[str],
        required_packages: tuple[str, ...],
        deadline_s: float = _ZYGOTE_PROBE_DEADLINE_S,
    ) -> dict[str, tuple[int, int]]:
        """Fan out zygote probes over ``candidates`` on threads with a
        total wall-time deadline. One dead host adds at most its own
        per-probe timeout to the critical path — not N times.

        Hosts whose probe doesn't finish by the deadline (dead zygote,
        slow network, raised exception) keep the default ``(0, 0)``
        score. Placement then ranks them as base tier, which is the
        same fallback sync probes gave, but without the serialization
        penalty. GIL atomicity of ``dict[key] = value`` removes the
        need for a results lock.
        """
        results: dict[str, tuple[int, int]] = {h: (0, 0) for h in candidates}
        if not candidates:
            return results

        def _probe(host: str) -> None:
            try:
                results[host] = self._zygote_score(host, required_packages)
            except Exception:
                pass  # leave default (0, 0)

        threads: list[threading.Thread] = []
        for h in candidates:
            t = threading.Thread(
                target=_probe, args=(h,),
                daemon=True, name=f"zygote-probe-{h}",
            )
            t.start()
            threads.append(t)

        # Bound total wall-time by ``deadline_s``. All threads already
        # run concurrently (started above); each ``join`` waits only
        # the remaining global budget so slow threads don't serialize.
        import time
        start = time.monotonic()
        for t in threads:
            remaining = max(0.001, deadline_s - (time.monotonic() - start))
            t.join(timeout=remaining)

        return results

    # ------------------------------------------------------------------
    # Phase 4 helpers (overridable for tests)
    # ------------------------------------------------------------------

    def _free_gpu_count(self, host_id: str) -> int:
        """Free GPU device count on ``host_id``. Reads the host's
        ``pool:devices:available`` Redis LIST (LLEN). Overridden in
        tests by passing a mock registry / subclassing."""
        try:
            from looseleaf_backend import host_registry
            pool = host_registry.get_gpu_registry().for_host(host_id)
        except Exception:
            return 0
        return pool.free_gpu_count()

    def _session_pool_footprint_bytes(self, session_id: str) -> int:
        """Sum of ``arena_slice_size + oob_slice_size`` across every
        unit in the session's manifest. Returns 0 for cold sessions
        (no manifest, or manifest with no units).

        Lifted onto the service (vs the module-level helper used to
        bootstrap the design) so test stubs can override it without
        having to seed a fake manifest into Redis."""
        return _session_pool_footprint_bytes(self._redis, session_id)

    def _pool_free_bytes(self, host_id: str) -> Optional[int]:
        """Read ``looseleaf:host:{host_id}:pool_free_bytes`` published by
        the host's ArenaOwnerActor on every pool mutation (alloc / free
        / pull). Returns ``None`` when the key is missing — either the
        actor hasn't booted yet (rare; init-time publish makes this a
        narrow window) or there's no pool configured on this host.

        ``None`` is treated by ``_pool_has_capacity`` as "no signal,
        pass through" — same backward-compat semantics as the legacy
        ``_free_arena_slots`` so test harnesses / single-host setups
        that don't run the actor keep working.
        """
        from looseleaf_backend.arena_actor import (
            POOL_FREE_BYTES_KEY_FMT,
        )
        try:
            raw = self._redis.get(
                POOL_FREE_BYTES_KEY_FMT.format(host_id=host_id),
            )
        except Exception:
            return None
        if raw is None:
            return None
        try:
            return int(raw if isinstance(raw, (int, str)) else raw.decode())
        except (ValueError, AttributeError):
            return None

    def _format_l1_state(self, host_id: str) -> str:
        """Phase 1 diagnostic: snapshot of L1 cache state on ``host_id``.

        Returns a short string like ``"host_a=[L=12.3,4.5GiB n=2]"`` or
        ``"host_a=empty"`` listing the L values (in GiB) of every
        session currently L1-resident on the host. Read-only;
        purpose is to verify the worker→Redis mirror is producing
        coherent data before Phase 3 starts consuming it for
        eviction decisions.

        Phase 3 will replace this with the real victim-selection
        helper; Phase 2 will add BUSY filtering.
        """
        try:
            from looseleaf_backend import host_registry

            pool = host_registry.get_gpu_registry().for_host(host_id)
        except Exception:
            return f"{host_id}=err"

        try:
            sids = pool.list_sessions_on_host(host_id)
        except Exception:
            return f"{host_id}=err"

        if not sids:
            return f"{host_id}=empty"

        ls: list[float] = []
        for sid in sids:
            L = pool.compute_L(host_id, sid)
            if L is None:
                continue
            ls.append(L / (1 << 30))  # bytes → GiB

        if not ls:
            return f"{host_id}=n{len(sids)}-noL"

        ls_sorted = sorted(ls, reverse=True)
        ls_str = ",".join(f"{v:.1f}" for v in ls_sorted)
        return f"{host_id}=[L={ls_str}GiB n={len(ls)}]"

    def _zygote_score(
        self, host_id: str, required_packages: tuple[str, ...],
    ) -> tuple[int, int]:
        """Per-host zygote probe. Returns ``(overlap, total)``.
        Errors / timeouts collapse to ``(0, 0)`` (base tier)."""
        try:
            from looseleaf_backend import host_registry
            mgr = host_registry.get_zygote_registry().for_host(host_id)
        except Exception:
            return (0, 0)
        return mgr.get_zygote_score(list(required_packages))

    def place_cpu(
        self, request: PlacementRequest
    ) -> Optional[PlacementResult]:
        alive = self.alive_cpu_hosts()
        if not alive:
            return None
        # CPU workers are persistent — never re-place once bound.
        bound = self.host_for_session_cpu(request.session_id)
        if bound and bound in alive:
            return PlacementResult(host_id=bound, reason="affinity")
        return PlacementResult(
            host_id=_hash_pick(request.session_id, alive),
            reason="hash",
        )


def _format_candidate(
    host: str, scores: dict[str, tuple[int, int]],
    service: "PlacementService", is_winner: bool,
) -> str:
    """One-line per-host detail in the placement log. Kept as a helper
    so the f-string inside ``resolve`` doesn't grow into a multi-line
    expression that hides the data plane it's reporting."""
    free_bytes = service._pool_free_bytes(host)
    pool_str = (
        f"{free_bytes/(1<<30):.1f}gib"
        if free_bytes is not None else "-"
    )
    return (
        f"{host}=ov{scores[host][0]}/tot{scores[host][1]}"
        f" free_gpu={service._free_gpu_count(host)}"
        f" pool={pool_str}"
        f"{'[winner]' if is_winner else ''}"
    )


def _pool_has_capacity(
    free_bytes: Optional[int],
    required_bytes: int,
) -> bool:
    """Capacity-filter predicate for the arena pool byte dimension.

    Replaces the legacy slot-count check. ``free_bytes`` is the host's
    pool free byte budget published to Redis by the ArenaOwnerActor.
    ``required_bytes`` is summed from the session's manifest (sum of
    ``arena_slice_size + oob_slice_size`` across all units) — that's
    the session's current physical footprint as of the last save.

    Cold sessions (no manifest yet) pass ``required_bytes=0``, so the
    filter degenerates to "host has any pool capacity at all" — a
    streaming-friendly sanity floor that doesn't try to predict
    future cell allocations (impossible without seeing the cells).

    ``None`` free_bytes means the host's actor hasn't published yet
    (no Redis key) — treat as unbounded so test harnesses /
    single-host clusters without the actor running keep working.
    """
    return free_bytes is None or free_bytes >= required_bytes


def _session_pool_footprint_bytes(
    redis_client: Any, session_id: str,
) -> int:
    """Sum of ``arena_slice_size + oob_slice_size`` across every unit
    in the session's manifest. Returns 0 for cold sessions (no
    manifest, or manifest with no units).

    Used by ``PlacementService.resolve`` to size the per-host capacity
    filter. The 5% buffer applied at the call site absorbs dlmalloc
    bookkeeping overhead + alignment padding.
    """
    try:
        from looseleaf_backend.manifest import PersistenceManifest
        manifest = PersistenceManifest.load_redis(redis_client, session_id)
    except Exception:
        return 0
    if manifest is None or not manifest.units:
        return 0
    return sum(
        int(getattr(e, "arena_slice_size", None) or 0)
        + int(getattr(e, "oob_slice_size", None) or 0)
        for e in manifest.units.values()
    )


def _hash_pick(session_id: str, hosts: list[str]) -> str:
    """Deterministic host pick from a hash of session_id.

    Built-in ``hash()`` is randomized across processes; use sha256 so
    different looseleaf-server processes agree on placement for the same
    session_id.
    """
    if not hosts:
        raise ValueError("_hash_pick called with empty host list")
    ordered = sorted(hosts)
    digest = hashlib.sha256(session_id.encode("utf-8")).digest()
    idx = int.from_bytes(digest[:8], "big") % len(ordered)
    return ordered[idx]


def _hash_tiebreak(session_id: str, host_id: str) -> int:
    """Scalar per-(sid, host) hash used as the lowest-priority rank key
    in ``place_gpu``. Deterministic per session (so re-placement of the
    same session lands at the same host when all earlier keys tie) and
    uniformly distributed across hosts (so distinct sessions spread
    instead of piling onto the first-configured host).

    Built-in ``hash()`` is process-randomized; sha256 gives the same
    ordering across looseleaf-server processes and restarts.
    """
    digest = hashlib.sha256(
        f"{session_id}|{host_id}".encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:8], "big")


async def orchestrate_evict_and_advance_clock(
    pool: Any,
    host_id: str,
    victim_sid: str,
    reason: str = "placement",
) -> bool:
    """Acquire evict_lock, POST ``/evict`` to the victim's worker,
    advance the host's GreedyDual clock on success, release the lock.

    Returns ``True`` if the eviction completed end-to-end (worker
    accepted the RPC and is shutting down). Returns ``False`` for any
    failure mode that the caller should treat as "try a different
    victim" (or re-run placement):

      - ``acquire_evict_lock`` failed (another placement is evicting
        the same victim — R1 race);
      - victim's worker URL is missing (already torn down);
      - ``/evict`` RPC returned ``busy=true`` (victim flipped BUSY
        between server decision and RPC arrival — R2 race);
      - ``/evict`` RPC returned ``deferred=true`` (victim has a
        ``starting`` transition_lock — rare);
      - HTTP / network error during RPC.

    Side effects on success:
      - victim's L1 Redis state (anchor / loaded_sids / last_access /
        host:sessions) is already cleaned by the worker's
        ``_perform_shutdown`` phase 4b — server side does not need
        to redundantly DEL.
      - ``clock[host_id] := L[victim]`` is advanced; subsequent
        admits compute fresh L values against the new clock.
    """
    LOGGER.info(
        "evict: starting sid=%s host=%s reason=%s",
        victim_sid, host_id, reason,
    )

    # Read victim's L BEFORE evicting — phase 4b will clean it up,
    # so we must snapshot now to advance the clock with the right
    # value afterwards.
    try:
        victim_L = pool.compute_L(host_id, victim_sid)
    except Exception as exc:
        LOGGER.warning(
            "evict: compute_L failed sid=%s err=%s",
            victim_sid, exc,
        )
        return False
    if victim_L is None:
        LOGGER.info(
            "evict: victim has no L state (already gone?) sid=%s",
            victim_sid,
        )
        return False

    # Acquire evict_lock (R1 race protection).
    token = pool.acquire_evict_lock(victim_sid, ttl=20)
    if not token:
        LOGGER.info(
            "evict: lock contention sid=%s (another placement is "
            "evicting this victim — caller should retry)",
            victim_sid,
        )
        return False

    try:
        # Look up victim's worker URL — sourced from Redis routing
        # state. If absent, the worker has already been torn down
        # by some other path.
        try:
            worker_url = pool.get_session_worker_url(victim_sid)
        except Exception as exc:
            LOGGER.warning(
                "evict: get_session_worker_url failed sid=%s err=%s",
                victim_sid, exc,
            )
            return False
        if worker_url is None:
            LOGGER.info(
                "evict: no worker_url for victim sid=%s (already torn down)",
                victim_sid,
            )
            return False

        # POST /evict and parse response.
        import httpx
        timeout_s = float(os.getenv(
            "LOOSELEAF_GPU_EVICT_TIMEOUT_SECONDS", "15",
        ))
        try:
            async with httpx.AsyncClient(timeout=timeout_s) as client:
                response = await client.post(
                    f"{worker_url.rstrip('/')}/evict",
                    json={"session_id": victim_sid, "reason": reason},
                )
        except Exception as exc:
            LOGGER.warning(
                "evict: RPC failed sid=%s url=%s err=%s",
                victim_sid, worker_url, exc,
            )
            return False

        if response.status_code >= 400:
            LOGGER.warning(
                "evict: HTTP status=%d sid=%s",
                response.status_code, victim_sid,
            )
            return False
        try:
            data = response.json()
        except Exception:
            LOGGER.warning(
                "evict: response not JSON sid=%s body=%s",
                victim_sid, response.text[:200],
            )
            return False

        if not data.get("ok"):
            # Worker rejected: busy / deferred / other. Caller retries
            # placement with a different victim.
            LOGGER.info(
                "evict: worker rejected sid=%s response=%s",
                victim_sid, data,
            )
            return False

        # Worker accepted; advance clock to victim's L value.
        try:
            pool.advance_clock(host_id, victim_L)
        except Exception as exc:
            # Best-effort: failure here just leaves clock stale;
            # next evict will eventually advance it. Don't fail
            # the orchestration on this account.
            LOGGER.warning(
                "evict: advance_clock failed host=%s value=%d err=%s",
                host_id, victim_L, exc,
            )

        # Phase 4: warm_worker keys are persistent (no TTL). Delete on
        # successful eviction so a future ``get_warm_worker`` for this
        # sid returns None — otherwise stale routing would point at a
        # now-dead worker. Best-effort: a redis hiccup here just leaves
        # a stale key (next /spawn for the sid overwrites it anyway).
        try:
            pool.delete_warm_worker(victim_sid)
        except Exception as exc:
            LOGGER.warning(
                "evict: delete_warm_worker failed sid=%s err=%s",
                victim_sid, exc,
            )

        LOGGER.info(
            "evict: completed sid=%s host=%s L=%d clock_advanced",
            victim_sid, host_id, victim_L,
        )
        return True
    finally:
        try:
            pool.release_evict_lock(victim_sid, token)
        except Exception:
            pass


__all__ = [
    "HEARTBEAT_KEY_FMT",
    "SESSION_CPU_HOME_KEY_FMT",
    "SESSION_GPU_HOME_KEY_FMT",
    "PlacementRequest",
    "PlacementResult",
    "PlacementService",
    "orchestrate_evict_and_advance_clock",
]
