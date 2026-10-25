# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
from __future__ import annotations

# Fix __main__ module early to prevent inspect.getfile() errors in transformers/torch
# This must happen before any transformers/torch imports
# In uvicorn worker mode, __main__.__file__ is None which causes TypeError
# when torch/transformers call inspect.getframeinfo() during import
import sys
_main = sys.modules.get("__main__")
if _main is not None and getattr(_main, "__file__", None) is None:
    # Set a dummy file path to prevent TypeError in inspect.getfile()
    _main.__file__ = "<gpu_worker>"

import asyncio
import contextlib
import importlib
import json
import logging
import os
import time
import types as _types
from dataclasses import dataclass
from typing import Any, Optional

from looseleaf_backend._log import (
    cell_start as _dlog_cell_start,
    dlog,
)

# ---------------------------------------------------------------------------
# Zero marimo imports.  GPU worker is a pure compute backend:
#   exec(code, globals_dict) + Ray/Redis state sharing.
# All marimo-free dependencies (runtime, package_layer, eval_stats, jupyter_exec)
# use only stdlib + ray/redis (preloaded in zygote).
# ---------------------------------------------------------------------------
from looseleaf_backend import jupyter_exec
from looseleaf_backend.runtime import cleanup_session_state, get_runtime
from looseleaf_backend.eval_stats import (
    BaselineStats,
    CellEvalStats,
    CheckpointStats,
    FetchStats,
    ForkStats,
    SaveStats,
    WarmupStats,
    get_collector,
    get_object_size,
    is_bloat_mode,
    check_gpu_usage,
)


def cleanup_gpu_memory() -> tuple[int, int]:
    """Clean up GPU memory after session release.

    Returns (memory_before, memory_after) in bytes.
    """
    import gc

    memory_before = 0
    memory_after = 0

    try:
        import torch

        if torch.cuda.is_available():
            memory_before = torch.cuda.memory_allocated()

            # Clear PyTorch CUDA cache
            torch.cuda.empty_cache()

            # Force garbage collection
            gc.collect()

            # Clear cache again after gc
            torch.cuda.empty_cache()

            memory_after = torch.cuda.memory_allocated()

            LOGGER.info(
                "[GPU] Memory cleanup: before=%dMB after=%dMB freed=%dMB",
                memory_before // (1024 * 1024),
                memory_after // (1024 * 1024),
                (memory_before - memory_after) // (1024 * 1024),
            )
    except ImportError:
        pass
    except Exception as e:
        LOGGER.warning("[GPU] Memory cleanup failed: %s", e)

    return memory_before, memory_after


def _measure_baseline(
    globals_dict: dict[str, Any],
    gpu_keys: set[str],
) -> Optional[BaselineStats]:
    """Measure NotebookOS baseline: torch.save / torch.load for GPU state.

    Only runs in bloat mode.  Saves all GPU tensors via torch.save to a
    tmpfile, then loads them back.  This represents the naive approach that
    a system without dirty tracking or arena DMA would use.

    Strategy: try torch.save(obj) directly first (the real-world baseline).
    If that fails (e.g. QLoRA models with unpicklable hooks), fall back to
    state_dict() and record method="state_dict" so results are transparent.
    """
    if not gpu_keys:
        return None
    try:
        import io as _io
        import torch

        state: dict[str, Any] = {}
        for k in gpu_keys:
            v = globals_dict.get(k)
            if v is not None:
                state[k] = v

        if not state:
            return None

        method = "full"

        # Try torch.save with raw objects first (fair baseline)
        buf = _io.BytesIO()
        t0 = time.perf_counter()
        try:
            torch.save(state, buf)
        except Exception as e:
            # Raw save failed (unpicklable hooks etc.) — fall back to state_dict
            dlog(
                level=2, depth=2, tag="BASELINE",
                msg=(
                    f"torch.save(raw) failed ({type(e).__name__}), "
                    f"falling back to state_dict()"
                ),
            )
            method = "state_dict"
            state_sd: dict[str, Any] = {}
            for k in gpu_keys:
                v = globals_dict.get(k)
                if v is None:
                    continue
                if isinstance(v, torch.nn.Module):
                    state_sd[k] = v.state_dict()
                else:
                    state_sd[k] = v
            buf = _io.BytesIO()
            t0 = time.perf_counter()
            torch.save(state_sd, buf)

        save_ms = (time.perf_counter() - t0) * 1000
        torch_bytes = buf.tell()

        # torch.load from memory buffer
        buf.seek(0)
        t1 = time.perf_counter()
        torch.load(buf, weights_only=False)
        load_ms = (time.perf_counter() - t1) * 1000

        return BaselineStats(
            torch_save_ms=save_ms,
            torch_load_ms=load_ms,
            torch_bytes=torch_bytes,
            method=method,
        )
    except Exception as e:
        import traceback
        dlog(
            level=0, depth=2, tag="BASELINE",
            msg=f"FAILED {type(e).__name__}: {e}",
        )
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        return None


try:
    from pydantic import BaseModel
except Exception:  # pragma: no cover - handled at runtime in create_app
    BaseModel = object  # type: ignore[misc,assignment]

LOGGER = logging.getLogger("looseleaf.gpu_worker")
_FIRST_CELL_EXECUTED = False


def _previous_home_for(session_id: str, runtime: Any) -> str | None:
    """Look up the session's prior GPU home in Redis (no network pull).

    Phase 5 replaces the legacy worker-side fallback ``_pull_arena_if_remote``
    with this read-only helper: the dispatcher kickoff
    (``_maybe_kickoff_pool_pull``) is now authoritative for per-region
    transport. The previous host id is still returned so the post-restore
    transition recorder can flip ``gpu_arena_last_home`` from old → self.
    Returns ``None`` when there's no prior home, the prior home is self,
    or host plumbing is absent.
    """
    host_id = os.environ.get("LOOSELEAF_HOST_ID", "").strip()
    if not host_id:
        return None
    state_store = getattr(runtime, "_state_store", None)
    redis_client = getattr(state_store, "_redis", None) if state_store else None
    if redis_client is None:
        return None
    try:
        from looseleaf_backend.placement import (
            SESSION_GPU_HOME_KEY_FMT,
        )
        raw = redis_client.get(
            SESSION_GPU_HOME_KEY_FMT.format(sid=session_id)
        )
    except Exception:
        return None
    if raw is None:
        return None
    last_home = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
    if last_home == host_id:
        return None
    return last_home


def _record_arena_home_transition(
    session_id: str,
    runtime: Any,
    previous_home: str | None,
) -> None:
    """Phase 2 Commit D: after a worker-driven cross-host pull
    succeeds, flip ``gpu_arena_last_home`` and release the old copy.

    Called from ``_do_semantic_restore`` after ``restore_semantic_units``
    returns a non-empty result. No-op when ``previous_home`` is ``None``
    (same-host resume OR dispatcher already flipped ownership for us).
    """
    host_id = os.environ.get("LOOSELEAF_HOST_ID", "").strip()
    if not host_id:
        return
    if previous_home is None or previous_home == host_id:
        return  # nothing to transition — dispatcher handled it, or same-host

    state_store = getattr(runtime, "_state_store", None)
    redis_client = getattr(state_store, "_redis", None) if state_store else None

    from looseleaf_backend.arena_actor import flip_arena_ownership
    flip_arena_ownership(
        redis_client=redis_client,
        sid=session_id,
        old_home=previous_home,
        new_host_id=host_id,
    )


def _load_manifest(session_id: str, runtime: Any) -> Any:
    """Load manifest from Redis (source of truth).

    Returns PersistenceManifest (never None — returns empty if not found).
    """
    from looseleaf_backend.manifest import PersistenceManifest
    _t0 = time.perf_counter()
    _state_store_t = "?"
    _redis_t = "?"
    try:
        _state_store = getattr(runtime, '_state_store', None)
        _state_store_t = type(_state_store).__name__ if _state_store else "None"
        _redis = getattr(_state_store, '_redis', None) if _state_store else None
        _redis_t = type(_redis).__name__ if _redis else "None"
        if _redis is not None:
            m = PersistenceManifest.load_redis(_redis, session_id)
            elapsed_ms = (time.perf_counter() - _t0) * 1000
            if m is not None:
                # L1 — single-line success summary. The previous 7-step
                # debug trace was kept around to diagnose
                # state_store/redis wiring during a past incident; the
                # diag info is preserved here as one line at L2.
                dlog(
                    level=1, depth=1, tag="MANIFEST",
                    msg=(
                        f"loaded sid={session_id} units={len(m.units)} "
                        f"elapsed={elapsed_ms:.0f}ms"
                    ),
                )
                dlog(
                    level=2, depth=2, tag="MANIFEST-WIRING",
                    msg=(
                        f"state_store={_state_store_t} redis={_redis_t} "
                        f"key=looseleaf:manifest:{session_id}"
                    ),
                )
                return m
    except Exception as _mf_exc:
        # L0 — hard failure surfaces at default level so it isn't lost.
        dlog(
            level=0, depth=1, tag="MANIFEST",
            msg=(
                f"LOAD-ERROR sid={session_id} state_store={_state_store_t} "
                f"redis={_redis_t} err={_mf_exc!r}"
            ),
        )

    elapsed_ms = (time.perf_counter() - _t0) * 1000
    # L1 — empty-manifest path is normal on first cell (cold session)
    # but worth surfacing so you can see "we tried to restore but had
    # nothing to restore from".
    dlog(
        level=1, depth=1, tag="MANIFEST",
        msg=f"empty sid={session_id} elapsed={elapsed_ms:.0f}ms (cold session)",
    )
    return PersistenceManifest.empty()


def _do_semantic_restore(
    session_id: str,
    session_key: str,
    runtime: Any,
    missing_refs: list[str],
    session: Any = None,
    label: str = "RESTORE",
) -> tuple[Any, Any] | None:
    """Shared restore logic for both warmup and exec paths.

    Returns (SemanticRestoreResult, manifest) or None.
    Stores manifest on session (for live_storages propagation to save).
    """
    import time as _time
    _t0 = _time.perf_counter()

    try:
        manifest = _load_manifest(session_id, runtime)

        if not manifest.units:
            # L1 — empty manifest is normal on cold session; visible
            # at L1 so the [RESTORE] start/end pair is balanced.
            dlog(
                level=1, depth=2, tag="RESTORE",
                msg=(
                    f"empty-manifest sid={session_id} label={label} "
                    f"elapsed={(_time.perf_counter()-_t0)*1000:.0f}ms"
                ),
            )
            return (None, manifest)

        # Phase 5: dispatcher kickoff (``_maybe_kickoff_pool_pull``) is
        # authoritative for cross-host region transport. Worker only
        # needs to know the prior home so the post-restore transition
        # recorder can flip ``gpu_arena_last_home``.
        previous_home = _previous_home_for(session_id, runtime)

        _self_host_id_rs = os.environ.get(
            "LOOSELEAF_HOST_ID", "",
        ).strip() or None

        from looseleaf_backend.checkpoint import (
            restore_semantic_units,
            reload_fingerprints,
            attach_pool_for_worker,
        )
        import torch
        store = _get_checkpoint_store()
        # ARENA_POOL_DESIGN Phase 3: lazy worker-side attach to the host
        # pool, post-fork. Idempotent; no-op on flag-off.
        attach_pool_for_worker(store)
        su_result = restore_semantic_units(
            manifest,
            min_vars=set(missing_refs),
            var_store=store,
            gpu_device=torch.device("cuda:0"),
            shm_dir=store._session_dir(session_id),
            object_store=runtime._object_store,
            session_key=session_key,
            self_host_id=_self_host_id_rs,
        )
        # Phase 2 Commit D: only stamp ownership when the restore
        # actually produced units — matches the plan's "non-empty"
        # invariant and keeps last_home pointing at the source host
        # if restore silently no-op'd.
        if su_result.units_restored > 0:
            _record_arena_home_transition(
                session_id, runtime, previous_home,
            )
        _ms = (_time.perf_counter() - _t0) * 1000
        dlog(
            level=1, depth=2, tag="RESTORE-SU",
            msg=(
                f"session={session_id} "
                f"vars={len(su_result.globals_dict)} "
                f"units={su_result.units_restored} "
                f"skipped={su_result.units_skipped} "
                f"elapsed={_ms:.0f}ms"
            ),
        )
        # Reload fingerprints for dirty tracking. Fingerprints now live
        # in Redis (``looseleaf:session:{sid}:fingerprints``); cross-host
        # migration target sees them directly without a fs bundle.
        if su_result.gpu_sid_storages:
            try:
                _runtime = get_runtime()
                _state_store = getattr(_runtime, "_state_store", None)
                _redis = (
                    getattr(_state_store, "_redis", None)
                    if _state_store else None
                )
                _fp_loaded = reload_fingerprints(
                    session_id, _get_checkpoint_tracker(),
                    su_result.gpu_sid_storages, _redis,
                )
                dlog(
                    level=2, depth=2, tag="WARMUP",
                    msg=(
                        f"fingerprints reloaded: loaded={_fp_loaded} "
                        f"available_sids={len(su_result.gpu_sid_storages)}"
                    ),
                )
            except Exception:
                pass

        # Store manifest (with live_storages) on session for save path
        if session is not None:
            session.manifest = manifest
        return (su_result, manifest)
    except Exception:
        import traceback
        dlog(
            level=0, depth=2, tag="RESTORE",
            msg=(
                f"FAILED session={session_id}\n"
                f"{traceback.format_exc()}"
            ),
        )
        return None


def _save_manifest_everywhere(
    manifest: Any, session_id: str, runtime: Any, ckpt_store: Any = None,
) -> None:
    """Save manifest to Redis (source of truth).

    Raises on failure: a manifest that fails to persist after the pool
    bytes landed means the NEXT restore silently sees the previous
    generation while ``done`` already claimed durability. The caller's
    save except-path routes the raise into ``_LAST_SAVE_ERROR`` →
    ``done{status=error}`` (docs/design/06 §3.1; review 15·D4).
    """
    _state_store = getattr(runtime, '_state_store', None)
    _redis = getattr(_state_store, '_redis', None) if _state_store else None
    if _redis is None:
        raise RuntimeError(
            "manifest not persisted: no Redis client on runtime state store "
            f"(session={session_id}) — state would be silently non-durable"
        )
    manifest.save_redis(_redis, session_id)


# Per-session warmup timing, populated by warmup_container(), consumed by execute_cell()
# Key: session_id, Value: {"prepare_ms": float, "import_ms": float, "import_packages": list, "fetch_ms": float, "fetch_refs": list}
_WARMUP_STATS: dict[str, dict[str, Any]] = {}

# Per-session save failure from the last /run (docs/design/06 §3.1). The
# /run stream emits it after the result line so the dispatcher's shim can
# flip ``done`` to status=error.
_LAST_SAVE_ERROR: dict[str, str] = {}

# Per-session not-persisted report from the last save (docs/design/06 §5):
# name → reason. Set by _save() when save_semantic_units skipped units
# (unpicklable / process-bound / contagion); drained by /run's stream
# generator into a stderr warning + ``done.not_persisted``.
_LAST_NOT_PERSISTED: dict[str, dict[str, str]] = {}

# Per-session warmup completion signal.
# warmup_container() creates & sets the event; execute_cell() waits on it
# so that refs loaded during warmup are visible before the cell runs.
_WARMUP_EVENTS: dict[str, asyncio.Event] = {}


# Per-session {var: owning unit_id} for what THIS worker last restored or
# defined — the run-time speculation-staleness check (docs/design/04 §3,
# 06 §4.1, uid tier). A ref present in globals whose manifest unit id has
# changed was redefined on another worker (a rebind → fresh uid) and must
# be re-pulled, even though it is present. Missed here: an in-place
# mutation that keeps the same uid (06 §4.1 content-signature tier, TODO).
_VAR_UNITS: dict[str, dict[str, int]] = {}


def _record_unit_ids(session_id: str, var_to_uid: dict[str, int]) -> None:
    _VAR_UNITS.setdefault(session_id, {}).update(var_to_uid)


def _stale_or_missing_refs(
    session_id: str,
    refs: list[str],
    globals_dict: dict[str, Any],
    runtime: Any,
) -> list[str]:
    """Refs the restore must (re)bring in.

    A ref is fetched when it is either **absent** from this worker's
    namespace, or **present but stale**: the manifest's owning unit id
    differs from the uid this worker recorded when it last restored or
    defined the name (cross-worker rebind — the redefinition allocated a
    fresh uid). A present ref whose manifest uid matches, or that has no
    manifest unit at all (never saved), keeps its warm copy — so an
    unchanged ref is never re-pulled.
    """
    absent = [r for r in refs if r not in globals_dict]
    present = [r for r in refs if r in globals_dict]
    if not present:
        return absent
    recorded = _VAR_UNITS.get(session_id, {})
    manifest = _load_manifest(session_id, runtime)
    r2u = getattr(manifest, "root_to_unit", {}) if manifest is not None else {}
    stale = [
        r for r in present
        if r2u.get(r) is not None and recorded.get(r) != r2u.get(r)
    ]
    return absent + stale


# ---------------------------------------------------------------------------
# Checkpoint singletons (process-lifetime, shared across sessions)
# ---------------------------------------------------------------------------
_CHECKPOINT_STORE: Any = None  # VariableStore (lazy init)
# Liveness lease renewing this worker's ready_flag (+, later, its BUSY /
# reserved markers) — see _liveness.py. Started by _publish_ready;
# stopped in _perform_shutdown (and self-stops when the flag is gone).
_LIVENESS_LEASE: Any = None
_CHECKPOINT_TRACKER: Any = None  # ChunkedDirtyTracker (lazy init)
# Persistence is unconditional: ``done`` means the state is durable
# (docs/design/06 §3.1). The old LOOSELEAF_CHECKPOINT_ENABLE master
# switch (import-time, default OFF, set only by start_zygote.sh) let a
# worker started outside the bringup scripts silently report ok while
# persisting nothing — deleted 2026-08-31.


def _get_checkpoint_store() -> Any:
    """Lazily initialize the VariableStore singleton."""
    global _CHECKPOINT_STORE
    if _CHECKPOINT_STORE is None:
        from looseleaf_backend.checkpoint import VariableStore
        _CHECKPOINT_STORE = VariableStore()
    return _CHECKPOINT_STORE


def _get_checkpoint_tracker() -> Any:
    """Lazily initialize the ChunkedDirtyTracker singleton."""
    global _CHECKPOINT_TRACKER
    if _CHECKPOINT_TRACKER is None:
        from looseleaf_backend.checkpoint import ChunkedDirtyTracker
        _CHECKPOINT_TRACKER = ChunkedDirtyTracker()
    return _CHECKPOINT_TRACKER




class WarmupRequestModel(BaseModel):
    session_id: str
    # ref-closure-driven imports (graph.get_min_imports). Drives
    # _ensure_min_imports — only re-establishes things some upstream cell
    # has already imported. The broader min_imports does NOT travel on the
    # prefetch path; warmup never speculates on cell-body fresh imports.
    ref_imports: list["MinImportModel"] = []
    refs: list[str] = []
    cell_id: Optional[str] = None
    skip_fetch: bool = False


class DrainRequestModel(BaseModel):
    session_id: str


class MinImportModel(BaseModel):
    module: str
    definition: str
    imported_symbol: Optional[str] = None
    import_level: Optional[int] = None


class RunRequestModel(BaseModel):
    session_id: str
    code: str
    refs: list[str] = []
    defs: list[str] = []
    # ref-closure-driven (drives warmup binding) vs. broader minImports
    # (shipped once to zygote at exec time for tree growth). See the
    # docstring on the field counterparts in marimo/_server/models/models.py.
    ref_imports: list[MinImportModel] = []
    min_imports: list[MinImportModel] = []
    cell_id: Optional[str] = None


class ResetRequestModel(BaseModel):
    session_id: Optional[str] = None
    cleanup_ray: bool = False  # If True, delete Ray objects (permanent cleanup)


class EvictRequestModel(BaseModel):
    """Server-triggered eviction RPC (Buffer Pool Design, Phase 2).

    ``reason`` is for log/diagnostic only — placement uses different
    reason strings for affinity-local vs cross-host evicts. No
    ``expected_L`` CAS field: with server-authoritative先验 mirror
    and a single looseleaf-server replica, the L value placement reads
    is the same one it writes, so there's no stale-snapshot race
    to detect (multi-replica deployments would need Redis WATCH or
    similar; out of scope for prototype).
    """
    session_id: Optional[str] = None
    reason: str = "evict"


# ---------------------------------------------------------------------------
# SessionState replaces SessionKernel — no Kernel, no Stream, no context.
# Just a globals dict and a lock.
# ---------------------------------------------------------------------------

@dataclass
class SessionState:
    globals_dict: dict[str, Any]
    session_id: str
    lock: asyncio.Lock
    manifest: Any = None  # PersistenceManifest (with live_storages from restore)
    shell: Any = None  # jupyter_exec.IPythonExecutor (lazy, user_ns is globals_dict)


def _new_cell_namespace() -> dict[str, Any]:
    """Per-session execution namespace.

    Mirrors upstream ``marimo._runtime.patches.create_main_module``
    (which gpu_worker can't import without violating the "no marimo
    runtime deps" boundary at the top of this file). The key bit is
    ``__name__ == "__main__"``: functions/classes defined in cells
    inherit ``__module__ == "__main__"``, which (a) matches Jupyter /
    local marimo semantics and (b) lets cloudpickle's ``_whichmodule``
    fast-path return immediately on save, instead of iterating
    ``sys.modules`` and triggering transformers' image_processor
    alias ``__getattr__`` warning storm (2+ seconds per cell save).
    """
    m = _types.ModuleType(
        "__main__",
        doc="Created for the looseleaf serverless cell namespace.",
    )
    m.__dict__.setdefault("__builtin__", __builtins__)
    m.__dict__.setdefault("__builtins__", __builtins__)
    return m.__dict__


def _ensure_shell(session: "SessionState") -> Any:
    """The session's IPython executor, built lazily over its globals dict
    (``shell.user_ns is session.globals_dict`` — restore/save operate on it
    directly). Created after the first restore so it wraps the restored
    namespace."""
    if session.shell is None:
        session.shell = jupyter_exec.make_executor(session.globals_dict)
    return session.shell


class SessionRegistry:
    """Registry for per-session execution state (replaces KernelRegistry)."""

    def __init__(self) -> None:
        self._sessions: dict[str, SessionState] = {}
        self._lock = asyncio.Lock()

    async def get(self, session_id: str) -> SessionState:
        async with self._lock:
            existing = self._sessions.get(session_id)
            if existing is not None:
                return existing
            session = SessionState(
                globals_dict=_new_cell_namespace(),
                session_id=session_id,
                lock=asyncio.Lock(),
            )
            self._sessions[session_id] = session
            return session

    async def reset(self, session_id: Optional[str] = None) -> None:
        async with self._lock:
            if session_id is None:
                # Clear all sessions' globals first to release references
                for _sid, session in self._sessions.items():
                    try:
                        session.globals_dict.clear()
                    except Exception:
                        pass
                self._sessions.clear()
                _VAR_UNITS.clear()
                from looseleaf_backend.segments import REGISTRY as _SEG
                _SEG.drop_all()
            else:
                session = self._sessions.pop(session_id, None)
                if session is not None:
                    # Clear globals to release references (especially GPU tensors)
                    try:
                        session.globals_dict.clear()
                    except Exception:
                        pass
                _VAR_UNITS.pop(session_id, None)
                try:
                    from looseleaf_backend.segments import REGISTRY as _SEG
                    _SEG.drop_session(get_runtime().session_key_for_id(session_id))
                except Exception:
                    pass


_SESSIONS = SessionRegistry()

# ---------------------------------------------------------------------------
# Phase 4 (BUFFER_POOL_IMPLEMENTATION_PLAN §10): idle-timer retired.
# Workers terminate only via /evict (pressure-driven cache eviction;
# see _perform_shutdown) or WS-disconnect (explicit close) or crash
# (recover_leaked_devices). No timer-based reclaim path.
# ---------------------------------------------------------------------------
_current_session_id: Optional[str] = None  # Track session for cleanup on exit
_SHUTDOWN_DONE = False  # _perform_shutdown ran; keys released — never release twice
_cell_executed: bool = False  # Set True after first /run — worker exits after
_current_event_queue: Optional[Any] = None  # (kind, data) contract events, set during execute_cell
# _IMPORTED_PACKAGES (the per-warmup accumulator) was removed. Feedback to
# the zygote tree now comes directly from the run request's `min_imports`,
# shipped once at exec time via _report_packages_to_tree(min_imports=...).

# Keep-alive: exec/save split state
_exec_done_event: Optional[Any] = None   # threading.Event, set when exec finishes
_exec_cell_result: list = [None]         # [RunOutcome] holder for SSE to read
_bg_tasks: set = set()  # prevent GC of background tasks
# ``_pending_save_fn`` was the module-level closure that deferred
# checkpoint save to idle-shutdown / /flush. Removed in Phase 2 of
# the Buffer Pool plan: save now runs eagerly at the end of
# execute_cell, inside the /run BUSY window. See
# BUFFER_POOL_IMPLEMENTATION_PLAN §8 (Phase 2 / Task 7).


@contextlib.asynccontextmanager
async def _maybe_async_lock(lock):
    """Acquire ``lock`` (an ``asyncio.Lock``) if non-None; otherwise
    a no-op context. Used to conditionally serialize on
    ``session.lock`` when a session is registered.
    """
    if lock is None:
        yield
    else:
        async with lock:
            yield


async def _perform_shutdown(reason: str) -> bool:
    """Run the orderly shutdown sequence (phases 1-4 + L1 cleanup).

    Used by ``/evict`` (server-triggered cache eviction). Phase 4 of
    the buffer-pool plan removed the only other caller (the TTL-driven
    ``_idle_shutdown``), so this is now reached exclusively on the
    cache-eviction path. WS-disconnect close has its own cleanup
    surface and does not route through here.

    Returns ``True`` on completion. Returns ``False`` only when the
    session has a concurrent ``"starting"`` transition lock — caller
    propagates ``deferred=True`` to the placement server.

    Phase 3 race fix (Q1): wraps phases 1-4 in the per-session
    ``asyncio.Lock`` held by /run, /warmup, /drain via execute_cell /
    warmup_container. If /run is in flight when /evict starts,
    /evict waits for it to complete (eager save runs first, state
    durable) and then proceeds. Worst case: /evict's HTTP ack is
    delayed by the in-flight cell's duration; placement caller waits
    correspondingly. Better than killing /run mid-flight.

    Does NOT call ``os._exit`` — the caller (the wrapper or the
    /evict response path) decides when to exit so the HTTP response
    can be sent first.
    """
    sid = _current_session_id
    pool = None
    token = None

    # Stop renewing the liveness lease first: from here on this worker
    # is dying deliberately, and the clean path deletes its keys — the
    # renewal thread must not race those deletes.
    if _LIVENESS_LEASE is not None:
        _LIVENESS_LEASE.stop()

    if sid:
        try:
            from looseleaf_backend.gpu_pool import RedisGpuPool

            pool = RedisGpuPool.from_env()
            token = pool.acquire_transition_lock(sid, "stopping", ttl=120)
        except Exception as exc:
            # L0 — transition lock failure is rare but signals
            # session pool / Redis unavailability; surface at default.
            dlog(
                level=0, depth=2, tag="WORKER",
                msg=f"transition-lock-failed err={exc!r} reason={reason}",
            )

        if token is None and pool is not None:
            state = pool.get_transition_state(sid)
            if state == "starting":
                # L1 — informational; explains why an idle worker
                # didn't shut down on schedule.
                dlog(
                    level=1, depth=1, tag="WORKER",
                    msg=f"spawn-in-progress deferring-shutdown reason={reason}",
                )
                return False

    device = os.getenv("LOOSELEAF_GPU_DEVICE")
    port_raw = os.getenv("LOOSELEAF_GPU_PORT")
    port = int(port_raw) if port_raw else None
    container_id = str(os.getpid())

    # Look up the per-session asyncio.Lock for in-worker-process
    # serialization. /run, /warmup, /drain hold this lock via
    # execute_cell / warmup_container. By acquiring it here we
    # ensure phases 1-4 don't race with in-flight cell execution.
    session_lock = None
    if sid:
        try:
            session_for_lock = await _SESSIONS.get(sid)
            session_lock = session_for_lock.lock
        except Exception:
            session_lock = None

    try:
        async with _maybe_async_lock(session_lock):
            # Phase 1: delete ALL routing keys — worker becomes unreachable
            if pool is not None and sid:
                try:
                    pool.delete_session_routing(sid, container_id=container_id)
                    dlog(
                        level=1, depth=2, tag="WORKER",
                        msg="phase-1 routing keys deleted",
                    )
                except Exception:
                    pass

            # Phase 2: NO-OP since the buffer-pool refactor.
            # Save is now eager (runs inline at end of execute_cell,
            # inside the /run BUSY window — see BUFFER_POOL_DESIGN §3.8).
            # By the time we reach shutdown the manifest is already
            # durable; nothing to flush here.
            #
            # Tree feedback (_report_packages_to_tree) used to fire here
            # too, but it was redundant — feedback now ships once at
            # exec time and a dying worker's last gasp helps nobody.
            dlog(
                level=2, depth=2, tag="WORKER",
                msg="phase-2 noop (eager save)",
            )

            # Phase 3: unpin CUDA host memory BEFORE device release
            try:
                from looseleaf_backend.checkpoint import unpin_all

                unpin_all()
                dlog(
                    level=1, depth=2, tag="WORKER",
                    msg="phase-3 CUDA memory unpinned",
                )
            except Exception:
                pass

            # Phase 4: return device/port to pool
            if pool is not None:
                try:
                    pool.release_device_and_port(device, port)
                    dlog(
                        level=1, depth=2, tag="WORKER",
                        msg=f"phase-4 released device={device} port={port}",
                    )
                except Exception:
                    pass

            # Phase 4b: clean up L1 state in Redis (Buffer Pool Design).
            # The worker is going away; this session is no longer L1-
            # resident on this host. Mirrors the ``on_session_close``
            # operation from BUFFER_POOL_DESIGN §12. Best-effort: a
            # failure here just leaves stale keys for the next mirror /
            # recovery sweep to overwrite.
            if pool is not None and sid:
                host_id_raw = os.environ.get(
                    "LOOSELEAF_HOST_ID", "",
                ).strip()
                host_id = host_id_raw if host_id_raw else None
                try:
                    pool.remove_session_from_host(host_id, sid)
                    pool.delete_anchor(host_id, sid)
                    pool.delete_loaded_sids(sid)
                    pool.delete_last_access(sid)
                except Exception:
                    pass
                _clear_mirror_cache(sid)
    finally:
        if pool is not None and token is not None and sid:
            try:
                pool.release_transition_lock(sid, token)
            except Exception:
                pass

    global _SHUTDOWN_DONE
    _SHUTDOWN_DONE = True
    dlog(
        level=1, depth=1, tag="WORKER",
        msg=f"shutdown-done reason={reason}",
    )
    return True


def _normalize_min_imports_to_pairs(
    min_imports: list["MinImportModel"],
) -> set[tuple[str, str]]:
    """Convert MinImportModel list to (module, class) pair set.

    Strips the "{module}." prefix from imported_symbol so the tuple
    matches grow_from_feedback's expected (module, class) shape.
    Drops entries with no class symbol (plain `import X`).
    """
    pairs: set[tuple[str, str]] = set()
    for entry in min_imports:
        module = entry.module
        if not module:
            continue
        symbol = entry.imported_symbol
        normalized: Optional[str] = symbol
        if normalized:
            module_prefix = f"{module}."
            if normalized == module:
                normalized = None
            elif normalized.startswith(module_prefix):
                normalized = normalized[len(module_prefix):]
        if not normalized:
            continue
        pairs.add((module, str(normalized)))
    return pairs


def _report_packages_to_tree(
    declared: list["MinImportModel"],
    discovered: list[tuple[str, str]] | None = None,
    session_id: str = "",
) -> None:
    """Report cell-body imports to the zygote tree.

    Two channels carry the (module, class) pairs separately so the tree
    can apply different key-set rules:

      - ``declared``: ``MinImportModel`` entries from the cell's static
        analysis. Both the bare-module key and the ``module:class`` key
        flow into the new node's ``extra_packages`` claim — a sibling
        cell with the same declared imports will hit strict-subset
        match.

      - ``discovered``: ``(module, class)`` tuples that surfaced at
        unpickle time via slow ``find_class`` calls (e.g.
        ``bitsandbytes.nn.modules.Linear4bit`` reached through a
        transformers 4bit-quantized model the user never typed). Only
        the class key flows into the node's claim — the bare module
        is still imported in Phase 1 (derived from class_imports inside
        grow_from_feedback) but kept off the claim so the strict-subset
        selection rule isn't tripped by transitive deps the user
        didn't declare.

    Fire-and-forget: failure does not break anything.
    """
    if not declared and not discovered:
        return
    # Cross-machine: the zygote that spawned us is on our own host, whose
    # URL the fork path exports into LOOSELEAF_ZYGOTE_URL. No
    # localhost fallback — a missing URL is a misconfiguration, not a
    # legacy case.
    zygote_url = os.getenv("LOOSELEAF_ZYGOTE_URL")
    if not zygote_url:
        # L0 — silent early return on this used to mask the "tree never
        # grows" symptom for sessions where the env var didn't propagate
        # to the worker via the base-node fork. Visible at default
        # verbosity so a future regression surfaces immediately.
        dlog(
            level=0, depth=2, tag="WORKER",
            msg=(
                "report-packages-skipped: LOOSELEAF_ZYGOTE_URL "
                "unset in worker env (tree growth will not happen)"
            ),
        )
        return

    declared_pairs = _normalize_min_imports_to_pairs(declared or [])
    discovered_pairs: set[tuple[str, str]] = set()
    for m, c in (discovered or []):
        if m and c:
            discovered_pairs.add((m, c))

    if not declared_pairs and not discovered_pairs:
        return
    declared_unique = sorted(declared_pairs)
    discovered_unique = sorted(discovered_pairs)
    try:
        import json as _json
        import urllib.request
        payload = _json.dumps({
            "packages": declared_unique,
            "discovered_packages": discovered_unique,
            "session_id": session_id,
        }).encode()
        req = urllib.request.Request(
            f"{zygote_url}/report_packages",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=2.0):
            pass
        # L1 — package report to zygote tree (used for pool tier scoring).
        # `src=run_min_imports` flags this as the new at-exec feedback path
        # (vs. the removed _IMPORTED_PACKAGES accumulator).
        dlog(
            level=1, depth=2, tag="WORKER",
            msg=(
                f"reported-packages declared={len(declared_unique)} "
                f"discovered={len(discovered_unique)} src=run_min_imports"
            ),
        )
    except Exception as exc:
        # L1 — non-fatal; tier scoring will fall back gracefully.
        dlog(
            level=1, depth=2, tag="WORKER",
            msg=(
                f"report-packages-failed (non-fatal) "
                f"src=run_min_imports err={exc!r}"
            ),
        )


def _filter_deps_for_imports(
    refs: list[str],
    defs: list[str],
    min_imports: list[MinImportModel],
) -> tuple[list[str], list[str]]:
    """Strip import-bound names from refs/defs so they're never pickled.

    Operates against ``min_imports`` (effective ∪ cell_imports), NOT the
    narrower ``ref_imports`` — matching ``cpu_worker._filter_deps_for_imports``.
    A cell's OWN import bindings live in ``min_imports`` but not
    ``ref_imports``: the load cell ``from transformers import
    AutoModelForCausalLM`` has no refs, so its ``ref_imports`` is empty and
    filtering by it lets ``AutoModelForCausalLM`` / ``AutoTokenizer`` / ``torch``
    fall through and get stored as (tiny but wrong) ray units. Imports are
    re-executed on restore — a consumer re-establishes them via its own
    ``ref_imports`` / ``_ensure_min_imports``, or they were never needed — so
    they must not be saved as durable state.
    """
    if not min_imports:
        return refs, defs
    import_names = {entry.definition for entry in min_imports if entry.definition}
    if not import_names:
        return refs, defs
    return (
        [name for name in refs if name not in import_names],
        [name for name in defs if name not in import_names],
    )


def _ensure_min_imports(
    *,
    globals_dict: dict[str, Any],
    ref_imports: list[MinImportModel],
) -> None:
    """Re-establish ref-driven imports on a fresh worker.

    Input is `ref_imports` = `graph.get_min_imports(cid)` — imports from
    upstream cells that produced this cell's ref closure. These are
    facts (some upstream cell ran successfully and imported these), so
    re-binding them into globals_dict is replay, not speculation.

    The broader `min_imports` (cell-body fresh imports) is NOT bound here;
    user code runs its own `import` statements at exec time, just like
    vanilla Python / Jupyter.
    """
    if not ref_imports:
        return
    for entry in ref_imports:
        module = entry.module
        definition = entry.definition
        if not module or not definition:
            continue
        if definition in globals_dict:
            continue
        try:
            level = int(entry.import_level) if entry.import_level is not None else 0
        except Exception:
            level = 0
        if level > 0:
            continue
        imported_symbol = entry.imported_symbol
        try:
            normalized_symbol = imported_symbol
            if normalized_symbol:
                module_prefix = f"{module}."
                if normalized_symbol == module:
                    normalized_symbol = None
                elif normalized_symbol.startswith(module_prefix):
                    normalized_symbol = normalized_symbol[len(module_prefix):]
            _imp_t0 = time.perf_counter()
            module_obj = importlib.import_module(module)
            if normalized_symbol:
                try:
                    value: Any = module_obj
                    for part in str(normalized_symbol).split("."):
                        value = getattr(value, part)
                except AttributeError:
                    value = importlib.import_module(
                        f"{module}.{normalized_symbol}"
                    )
                globals_dict[definition] = value
            else:
                globals_dict[definition] = module_obj
            _imp_ms = (time.perf_counter() - _imp_t0) * 1000
            if _imp_ms > 1:
                dlog(
                    level=1, depth=2, tag="IMPORT",
                    msg=f"{definition} from {module} ({_imp_ms:.0f}ms)",
                )
        except Exception:
            import traceback
            dlog(
                level=0, depth=2, tag="IMPORT",
                msg=(
                    f"FAILED module={module} definition={definition} "
                    f"symbol={imported_symbol}"
                ),
            )
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()


async def execute_cell(
    *,
    session_id: str,
    code: str,
    refs: list[str],
    defs: list[str],
    ref_imports: list[MinImportModel],
    min_imports: list[MinImportModel],
    cell_id: Optional[str] = None,
) -> tuple[Any, Optional[dict[str, Any]], list[str]]:  # (RunOutcome, eval_stats, gpu_keys)
    """Execute a cell and return (cell_result, eval_stats, gpu_keys).

    Two import-shaped inputs (mirrors the run payload from the dispatcher):
      - ref_imports: ref-closure-driven (drives _ensure_min_imports binding;
        re-establish session imports). Same shape as warmup uses.
      - min_imports: broader effective_imports ∪ cell_imports. Carried
        only so we can ship it once to zygote at exec start, in parallel
        with cell execution. NOT bound into globals — user code's own
        `import` statements bind cell-body fresh imports at exec time.

    eval_stats is None if eval mode is disabled.
    gpu_keys lists variable names containing CUDA tensors (for device tagging).
    """
    global _FIRST_CELL_EXECUTED
    # L0 — EXEC phase boundary (depth 1 under [CELL]). We don't reset
    # cell_start() here because /run arrives AFTER /prefetch which
    # already set the t+0 reference; we want exec timing relative to
    # cell's true start (prefetch arrival), not /run arrival.
    dlog(
        level=0, depth=1, tag="EXEC",
        msg=f"start pid={os.getpid()} sid={session_id} cell={cell_id}",
    )

    # Wait for warmup to finish so refs are already in globals_dict.
    _wait_start = time.perf_counter()
    warmup_event = _WARMUP_EVENTS.pop(session_id, None)
    if warmup_event is not None:
        try:
            await asyncio.wait_for(warmup_event.wait(), timeout=120)
            _wait_ms = (time.perf_counter() - _wait_start) * 1000
            dlog(
                level=1, depth=2, tag="WARMUP-WAIT",
                msg=f"session={session_id} elapsed={_wait_ms:.0f}ms",
            )
        except asyncio.TimeoutError:
            _wait_ms = (time.perf_counter() - _wait_start) * 1000
            dlog(
                level=0, depth=2, tag="WARMUP-WAIT",
                msg=f"TIMEOUT ({_wait_ms:.0f}ms), proceeding: session={session_id}",
            )
    else:
        dlog(
            level=2, depth=2, tag="WARMUP-WAIT",
            msg=f"no event for session={session_id}",
        )

    session = await _SESSIONS.get(session_id)
    async with session.lock:
        # Start e2e timer
        e2e_start = time.perf_counter()

        # Initialize eval stats if enabled
        eval_stats: Optional[CellEvalStats] = None
        if is_bloat_mode():
            eval_stats = CellEvalStats(
                cell_id=cell_id or "",
                session_id=session_id,
            )
            # Record fork timing for first cell (from zygote env vars)
            if not _FIRST_CELL_EXECUTED:
                _FIRST_CELL_EXECUTED = True
                _fork_total = float(os.getenv("_ZYGOTE_FORK_TOTAL_MS", "0"))
                if _fork_total > 0:
                    eval_stats.fork_stats = ForkStats(
                        total_ms=_fork_total,
                        mount_ns_ms=float(os.getenv("_ZYGOTE_FORK_MOUNT_MS", "0")),
                        cuda_init_ms=float(os.getenv("_ZYGOTE_FORK_CUDA_MS", "0")),
                        seed_ms=float(os.getenv("_ZYGOTE_FORK_SEED_MS", "0")),
                        ray_reset_ms=float(os.getenv("_ZYGOTE_FORK_RAY_MS", "0")),
                        import_worker_ms=float(os.getenv("_ZYGOTE_FORK_IMPORT_MS", "0")),
                        create_app_ms=float(os.getenv("_ZYGOTE_FORK_APP_MS", "0")),
                        node_packages=int(os.getenv("_ZYGOTE_NODE_PACKAGES", "0")),
                    )
                    dlog(
                        level=2, depth=2, tag="FORK-STATS",
                        msg=(
                            f"session={session_id} "
                            f"total={_fork_total:.0f}ms "
                            f"cuda={eval_stats.fork_stats.cuda_init_ms:.0f}ms "
                            f"import={eval_stats.fork_stats.import_worker_ms:.0f}ms "
                            f"node_pkgs={eval_stats.fork_stats.node_packages} "
                            "node_created=n/a"
                        ),
                    )

            # Attach warmup stats if this session had a warmup phase
            warmup_record = _WARMUP_STATS.pop(session_id, None)
            if warmup_record is not None:
                eval_stats.warmup_stats = WarmupStats(
                    prepare_ms=warmup_record["prepare_ms"],
                    import_ms=warmup_record["import_ms"],
                    import_packages=warmup_record["import_packages"],
                    fetch_ms=warmup_record["fetch_ms"],
                    fetch_refs=warmup_record["fetch_refs"],
                )

        runtime = get_runtime()
        session_key = runtime.session_key_for_id(session_id)
        globals_dict = session.globals_dict

        # === IMPORT PHASE ===
        # Re-establish ref-closure-driven imports into globals_dict so
        # the cell can reference upstream-imported aliases (pd, torch,
        # AutoTokenizer, ...). Cell-body fresh imports — anything in the
        # broader min_imports but not in ref_imports — are NOT bound here;
        # the user's own `import` statement in cell.code runs at exec
        # time, just like vanilla Python.
        if ref_imports:
            _import_start = time.perf_counter()
            _ensure_min_imports(
                globals_dict=globals_dict,
                ref_imports=ref_imports,
            )
            _import_ms = (time.perf_counter() - _import_start) * 1000
            if _import_ms > 50:
                dlog(
                    level=1, depth=2, tag="IMPORTS",
                    msg=(
                        f"session={session_id} cell_id={cell_id} "
                        f"refs={len(ref_imports)} elapsed={_import_ms:.0f}ms"
                    ),
                )

        filtered_refs, filtered_defs = _filter_deps_for_imports(
            refs, defs, min_imports
        )

        # === FETCH PHASE (semantic-unit restore) ===
        # Refs not present in this worker's namespace are restored from
        # the manifest. Protected by session.lock (held for entire
        # execute_cell).
        start_refs = time.perf_counter()
        fetch_stats = FetchStats()
        restored_from_ckpt = False
        _ckpt_result: Any = None

        _stale_start = time.perf_counter()
        missing_refs = _stale_or_missing_refs(session_id, filtered_refs, globals_dict, runtime)
        _stale_ms = (time.perf_counter() - _stale_start) * 1000
        _in_globals = [r for r in filtered_refs if r in globals_dict]
        dlog(
            level=1, depth=2, tag="FETCH",
            msg=(
                f"vars have={_in_globals} "
                f"need={missing_refs}"
            ),
        )
        if missing_refs:
            _n_stale = sum(1 for r in missing_refs if r in globals_dict)
            if _n_stale > 0:
                dlog(
                    level=0, depth=2, tag="FETCH",
                    msg=(
                        f"STALE REFS detected: session={session_id} "
                        f"stale={_n_stale} missing={len(missing_refs) - _n_stale} "
                        f"names={missing_refs}"
                    ),
                )

        # --- Load manifest for semantic-unit restore/save ---
        _manifest = None

        if missing_refs:
            _gather_start = time.perf_counter()
            _ckpt_raw = await asyncio.to_thread(
                _do_semantic_restore,
                session_id, session_key, runtime, missing_refs,
                session, "GPU",
            )
            _gather_ms = (time.perf_counter() - _gather_start) * 1000

            # Unpack restore result
            _ckpt_result = None
            if isinstance(_ckpt_raw, tuple):
                _ckpt_result, _manifest = _ckpt_raw
            elif _ckpt_raw is not None:
                _ckpt_result = _ckpt_raw

            dlog(
                level=1, depth=2, tag="FETCH",
                msg=(
                    f"restore-done session={session_id} "
                    f"cell_id={cell_id} elapsed={_gather_ms:.0f}ms "
                    f"ckpt={'yes' if _ckpt_result else 'no'}"
                ),
            )

            # FETCH-side absence check (docs/design/06 §5): a missing ref
            # recorded as absent was defined somewhere but could not be
            # persisted — fail HERE with the save-time reason instead of a
            # bare NameError at exec. Refs still warm in globals are not
            # checked: on the defining worker the live (process-bound)
            # object keeps working.
            _m_for_absent = _manifest
            if _m_for_absent is None:
                _m_for_absent = _load_manifest(session_id, runtime)
            _absent_map = getattr(_m_for_absent, "absent", None) or {}
            _absent_hits = [
                r for r in missing_refs
                if r not in globals_dict and r in _absent_map
            ]
            if _absent_hits:
                from looseleaf_backend.manifest import StateNotPersistedError
                _details = "; ".join(
                    f"`{r}`: {_absent_map[r]}" for r in _absent_hits
                )
                raise StateNotPersistedError(
                    f"state for {_absent_hits} was never persisted — "
                    f"{_details}. The defining cell reported this "
                    f"(UnpicklableState); recreate the value, or run this "
                    f"cell on the worker that holds it."
                )

            # Store for deferred save kwargs
            session._last_ckpt_result = _ckpt_result

            _merge_start = time.perf_counter()
            if _ckpt_result is not None:
                from looseleaf_backend.checkpoint import (
                    SemanticRestoreResult,
                    reload_fingerprints,
                )
                if isinstance(_ckpt_result, SemanticRestoreResult):
                    globals_dict.update(_ckpt_result.globals_dict)
                    restored_from_ckpt = True
                    # Record the uid each restored var came from, so a
                    # later cross-worker rebind (fresh uid) is detected as
                    # stale on the next run (06 §4.1).
                    if _manifest is not None:
                        _r2u = _manifest.root_to_unit
                        _record_unit_ids(session_id, {
                            _v: _r2u[_v] for _v in _ckpt_result.globals_dict
                            if _v in _r2u
                        })
                    if _ckpt_result.gpu_sid_storages:
                        tracker = _get_checkpoint_tracker()
                        _runtime = get_runtime()
                        _state_store = getattr(_runtime, "_state_store", None)
                        _redis = (
                            getattr(_state_store, "_redis", None)
                            if _state_store else None
                        )
                        reload_fingerprints(
                            session_id, tracker,
                            _ckpt_result.gpu_sid_storages, _redis,
                        )
                else:
                    raise TypeError(
                        "GPU restore expected SemanticRestoreResult, got "
                        f"{type(_ckpt_result).__name__}"
                    )

            _merge_ms = (time.perf_counter() - _merge_start) * 1000
            dlog(
                level=1, depth=2, tag="FETCH",
                msg=f"merge-done session={session_id} elapsed={_merge_ms:.0f}ms",
            )


        elapsed_refs = time.perf_counter() - start_refs
        if eval_stats:
            fetch_stats.vars = filtered_refs
            fetch_stats.total_ms = elapsed_refs * 1000
            eval_stats.fetch_stats = fetch_stats
            eval_stats.full_fetch_vars = filtered_refs

            # Collect size stats in bloat mode
            if is_bloat_mode():
                for var in filtered_refs:
                    if var in globals_dict:
                        size = get_object_size(globals_dict[var])
                        fetch_stats.per_var_bytes[var] = size
                        fetch_stats.total_bytes += size

        dlog(
            level=1, depth=2, tag="FETCH",
            msg=(
                f"done session={session_id} cell_id={cell_id} "
                f"refs={len(filtered_refs)} elapsed={elapsed_refs:.3f}s"
            ),
        )

        # === ARENA WARMUP (background) ===
        # No-reuse model: each cell gets a fresh worker, so the speculation
        # worker's arena warmup (mmap + prefault + pin) is lost on exit.
        # Always start warmup here so it overlaps with cell execution.
        # For existing arenas (tmpfs pages in RAM): ~3s (re-pin only).
        # For new arenas: ~14s (allocate + prefault + pin).
        # Both finish well before checkpoint for any non-trivial cell.
        # ARENA_POOL_DESIGN Phase 5: pool is mandatory — the host pool
        # is already prefaulted at actor init, slice pins happen lazily
        # inside the save path. The legacy per-session ``arena.bin``
        # warmup is gone.

        # === EXECUTION + SAVE PHASE ===
        # Run cell execution AND checkpoint in the SAME thread to avoid
        # cross-thread CPU cache misses during pickle.  Objects created by
        # training stay in the same thread's cache lines, giving ~1.5x
        # faster pickle vs running checkpoint in the main thread.
        #
        # The event loop stays responsive during long-running GPU
        # computations (e.g., model training, inference).
        #
        # chdir to per-session output dir so relative-path writes
        # (model_fold0.pth, lightning_logs/, submission.csv, etc.) don't
        # pollute the project root.
        #
        # ``LOOSELEAF_RUN_DIR`` is set + bind-mounted by the bringup
        # scripts (start_zygote.sh / start_looseleaf_server.sh) the same
        # way ``RAY_TMPDIR`` is — a host-persistent, host-user-owned
        # path that's visible at the same path inside the container.
        # The fallback ``/tmp/looseleaf_run`` is ephemeral container fs;
        # only used when the env isn't set (single-host dev / tests).
        # The previous default ``./.run`` (cwd-relative to the bind-
        # mounted repo dir) was a footgun: the first container to run
        # (root, before we added ``--user``) created ``./.run/outputs/``
        # mode 0755 owner=root, and subsequent ``--user 1017``
        # containers then got ``PermissionError`` on the ``makedirs``
        # below. That exception raised inside ``execute_cell`` before
        # ``_exec_done_event`` got armed, so SSE busy-waited forever
        # and ``POST /run`` hung indefinitely.
        _run_dir = os.path.join(
            os.environ.get("LOOSELEAF_RUN_DIR", "/tmp/looseleaf_run"),
            "outputs", session_id,
        )
        os.makedirs(_run_dir, exist_ok=True)
        _prev_cwd = os.getcwd()

        # Commit both defs and refs to handle in-place mutations
        # e.g., model.step() mutates model but model is a ref, not a def
        all_to_commit = list(set(filtered_defs) | set(filtered_refs))

        # Pre-compute checkpoint args before entering thread
        _ckpt_store = _get_checkpoint_store()
        _ckpt_tracker = _get_checkpoint_tracker()

        # Use manifest from warmup (has live_storages), or load from Redis
        if _manifest is None and session.manifest is not None:
            _manifest = session.manifest
            dlog(
                level=1, depth=2, tag="EXEC",
                msg=(
                    f"manifest-cached units={len(_manifest.units)} "
                    f"live_storages={len(_manifest.live_storages)}"
                ),
            )
        if _manifest is None:
            _manifest = _load_manifest(session_id, runtime)
            dlog(
                level=1, depth=2, tag="EXEC",
                msg=f"manifest-redis units={len(_manifest.units)}",
            )

        @dataclass
        class _ExecSaveResult:
            cell_result: Any  # jupyter_exec.RunOutcome
            gpu_keys: set
            ckpt_save_ms: float
            shm_cpu_keys: set
            ckpt_shared: Any = None  # SharedPicklerState with metrics
            save_manifest: Any = None  # PersistenceManifest after save

        # Streaming: thread-safe queue of (kind, data) contract events,
        # fed by the cell's Sink as it runs so /run streams live.
        global _current_event_queue
        import queue as _queue_mod
        _event_queue: _queue_mod.Queue = _queue_mod.Queue()
        _current_event_queue = _event_queue
        _sink = jupyter_exec.Sink(
            emit=lambda _k, _d: _event_queue.put((_k, _d))
        )

        def _exec_and_save() -> _ExecSaveResult:
            os.chdir(_run_dir)
            _exec_t0 = time.perf_counter()
            # User-code log boundary: while ``exec_cell`` runs, third-
            # party stdlib logging from inside the cell (e.g. httpx
            # HTTP requests issued by ``AutoModelForCausalLM
            # .from_pretrained``) routes via ``ContextRoutingHandler``
            # to ``_current_event_queue`` → SSE → FE cell console.
            # On exit we ``reset`` back to the gpu_worker default
            # (``data_plane``).
            from looseleaf_backend._log_context import (
                enter_user_cell,
            )
            try:
                with enter_user_cell():
                    cell_result = _ensure_shell(session).run(code, _sink)
            except Exception:
                # Signal SSE so it doesn't hang, then re-raise
                _exec_cell_result[0] = None
                _exec_done_event.set()
                raise
            finally:
                os.chdir(_prev_cwd)
            _exec_elapsed = time.perf_counter() - _exec_t0

            # Signal exec done — SSE yields result immediately while save continues
            _exec_cell_result[0] = cell_result
            _exec_done_event.set()

            # L0 — EXEC end (matches the [EXEC] start emitted at the
            # top of execute_cell). Save runs separately and is
            # reported via [SAVE end] from the deferred save path.
            dlog(
                level=0, depth=1, tag="EXEC",
                msg=(
                    f"end sid={session_id} cell={cell_id} "
                    f"exec={_exec_elapsed:.1f}s status=ok"
                ),
            )

            # Keep-alive: save deferred to idle timeout
            return _ExecSaveResult(
                cell_result=cell_result,
                gpu_keys=set(),
                ckpt_save_ms=0.0,
                shm_cpu_keys=set(),
            )

        # Tree-growth feedback: ship the broader min_imports (= the run
        # request's full intent) to the zygote /report_packages endpoint
        # BEFORE exec(), so tree growth runs in parallel with cell exec.
        # By the time this cell finishes, the tree may already have a
        # node grown for the cell's classes — future spawns benefit.
        #
        # Important: this does nothing for the CURRENT worker (it's
        # already forked from whatever zygote node was selected at
        # /spawn). It only helps subsequent spawns.
        #
        # Augment with classes discovered during restore (find_class >10ms).
        # min_imports only contains user-declared (module, class) pairs that
        # marimo static analysis can see; transitive classes pickled inside a
        # restored object (e.g. bitsandbytes.nn.Linear4bit reachable through a
        # transformers 4bit-quantized model that the user only declared as
        # ``BitsAndBytesConfig``) are otherwise invisible to the tree. Those
        # surface as slow find_class calls at restore time; the unpickler
        # collected them into _ckpt_result.discovered_classes.
        _discovered: list[tuple[str, str]] = []
        _restore_obj = getattr(session, "_last_ckpt_result", None)
        if _restore_obj is None:
            _restore_obj = getattr(session, "warmup_ckpt_result", None)
        if _restore_obj is not None:
            _raw = getattr(_restore_obj, "discovered_classes", None) or []
            _seen: set[tuple[str, str]] = set()
            for _m, _n in _raw:
                if (_m, _n) in _seen:
                    continue
                _seen.add((_m, _n))
                # `transformers_modules.<owner>.<repo>.<sha>.<file>` is HF's
                # trust_remote_code dynamic loader namespace. The <sha>
                # segment changes per snapshot revision so the fqcn is not
                # stable across spawns — sending it to the tree only burns a
                # node slot that can't be reused. Skip.
                if _m.startswith("transformers_modules."):
                    continue
                _discovered.append((_m, _n))
        if min_imports or _discovered:
            dlog(
                level=1, depth=2, tag="FEEDBACK",
                msg=(
                    f"ship declared={len(min_imports)} "
                    f"discovered={len(_discovered)} to zygote"
                ),
            )
            try:
                _report_packages_to_tree(
                    min_imports, _discovered, session_id=session_id,
                )
            except Exception:
                pass

        # Snapshot sys.modules before exec to detect cold deep modules later
        _modules_before_exec = set(sys.modules.keys())

        start_exec = time.perf_counter()
        _result = await asyncio.to_thread(_exec_and_save)
        elapsed_exec_and_ckpt = time.perf_counter() - start_exec

        cell_result = _result.cell_result
        gpu_keys = _result.gpu_keys
        elapsed_exec = elapsed_exec_and_ckpt - _result.ckpt_save_ms / 1000

        # L0 — EXEC end (error path). Counterpart to the success
        # branch's [EXEC] end above. Always at L0 so failures surface
        # at default verbosity.
        if not cell_result.ok:
            dlog(
                level=0, depth=1, tag="EXEC",
                msg=(
                    f"end sid={session_id} cell={cell_id} "
                    f"type={cell_result.ename} "
                    f"elapsed={elapsed_exec:.3f}s status=ERROR\n"
                    f"{cell_result.evalue}"
                ),
            )

        # Post-exec VRAM probe — always runs (~10µs). Records
        # `gpu_used` (post-exec VRAM > 0) and `gpu_mem_bytes`. Emitted
        # at L2 so it shows up only under LOOSELEAF_LOG_DEBUG=2 alongside
        # the other ground-truth tags. Stored as plain per-cell
        # metadata; downstream analyses (FP rate of static routing,
        # recall, etc.) read it from the dlog / cell_stats.csv.
        gpu_used, gpu_mem = check_gpu_usage()
        dlog(
            level=2, depth=2, tag="GPU-USED",
            msg=(
                f"sid={session_id} cell={cell_id} "
                f"gpu_used={gpu_used} mem_bytes={gpu_mem} "
                f"exec_ms={elapsed_exec * 1000:.1f}"
            ),
        )
        if eval_stats:
            eval_stats.exec_ms = elapsed_exec * 1000
            eval_stats.gpu_used = gpu_used
            eval_stats.gpu_memory_allocated_bytes = gpu_mem

        # === RAY COMMIT PHASE ===
        # In the unified flow, Ray commit is done inside _exec_and_save.
        # Here we only handle vars that weren't committed by either path
        # (e.g., when checkpoint failed and we need fallback Ray commit).
        start_commit = time.perf_counter()
        save_stats = SaveStats()

        # No fallback Ray commit — semantic unit save handles all vars.
        # CPU workers restore from Redis manifest, not Redis var keys.

        elapsed_commit = time.perf_counter() - start_commit + _result.ckpt_save_ms / 1000
        vars_committed = [n for n in all_to_commit if n in globals_dict]

        if eval_stats:
            save_stats.vars = vars_committed
            save_stats.total_ms = elapsed_commit * 1000
            eval_stats.save_stats = save_stats
            eval_stats.full_save_vars = all_to_commit

            # Populate checkpoint stats from SharedPicklerState metrics
            _shared = _result.ckpt_shared
            if _shared is not None:
                # save_ms = full semantic-unit save time, including deferred
                # checkpoint work outside the raw pickle/write cost.
                ckpt_stats = CheckpointStats(
                    save_ms=_result.ckpt_save_ms,
                    save_bytes=_shared.save_bytes,
                    dirty_sids_written=_shared.dirty_sids_written,
                    dirty_sids_skipped=_shared.dirty_sids_skipped,
                )
                eval_stats.checkpoint_stats = ckpt_stats

            # Populate restore metrics if checkpoint restore was used
            if restored_from_ckpt and _ckpt_result is not None:
                from looseleaf_backend.checkpoint import (
                    SemanticRestoreResult,
                )
                _restore_obj = _ckpt_result
                if isinstance(_restore_obj, SemanticRestoreResult):
                    if eval_stats.checkpoint_stats is None:
                        eval_stats.checkpoint_stats = CheckpointStats()
                    eval_stats.checkpoint_stats.selective_sids_loaded = len(_restore_obj.gpu_sid_storages)
                    eval_stats.checkpoint_stats.selective_sids_skipped = _restore_obj.units_skipped

            # Collect size stats in bloat mode
            if is_bloat_mode():
                for name in vars_committed:
                    size = get_object_size(globals_dict[name])
                    save_stats.per_var_bytes[name] = size
                    save_stats.total_bytes += size

                # NotebookOS baseline: torch.save / torch.load for comparison
                _baseline = _measure_baseline(globals_dict, gpu_keys)
                if _baseline is not None:
                    eval_stats.baseline_stats = _baseline

            # Record total e2e time
            eval_stats.e2e_ms = (time.perf_counter() - e2e_start) * 1000

            # Record stats
            get_collector().record(eval_stats)

        # Report 2 (disabled): post-exec deep-module discovery via
        # globals_dict type-walks. Empirically saved ~5ms vs. the live
        # at-exec-start min_imports ship and never re-enabled. The
        # _IMPORTED_PACKAGES accumulator it would have appended to is
        # gone now — if a future workload demonstrates Report 2 value,
        # the right rebuild is to compute (module, class) tuples here
        # and pass them to _report_packages_to_tree as a second batch.

        # Eager save (Buffer Pool Design Phase 2): runs inline at the
        # end of execute_cell, inside the /run BUSY window. The save
        # closure is built and immediately invoked — no deferral.
        #
        # Previously, the closure was assigned to a module-level
        # ``_pending_save_fn`` and executed lazily from the
        # idle-timeout shutdown path (deleted in Phase 4) or from
        # the ``/flush`` endpoint.
        # That design accumulated defs/refs across cells (via
        # ``getattr(_pending_save_fn, '_defs', [])``) so a single
        # deferred save could cover everything since the last
        # /flush. With eager save, each /run does its own save with
        # just its own filtered_defs / filtered_refs — no
        # accumulation. The crash-safety + clean-evict-path benefits
        # described in BUFFER_POOL_DESIGN §3.8 are what we gain.
        if _ckpt_store is not None and cell_result.ok and _manifest is not None:
            _save_defs = list(filtered_defs)
            _save_refs = list(filtered_refs)

            def _save():
                _save_t0 = time.perf_counter()
                # Buffer Pool Phase 2: this closure no longer manages
                # the per-container BUSY marker itself. The /run
                # endpoint sets the marker before execute_cell starts
                # and clears it in event_stream's finally — that outer
                # marker covers exec + save end-to-end. An inner
                # set+clear here would create a BUSY gap between this
                # closure's finally and /run's outer finally, allowing
                # /evict to slip in while execute_cell continues with
                # post-save cleanup. Better to let the single outer
                # owner manage the marker (BUFFER_POOL_DESIGN §3.8).
                try:
                    from looseleaf_backend.unit_graph import save_semantic_units as _save_su
                    from looseleaf_backend.checkpoint import (
                        SemanticRestoreResult as _SRR,
                        SharedPicklerState as _SharedPicklerState,
                    )

                    _su_v2_kwargs: dict = {}

                    _self_host_id = os.environ.get(
                        "LOOSELEAF_HOST_ID", "",
                    ).strip() or "local"

                    # Hydrate SharedPicklerState from the persisted manifest.
                    # Without this, every cold-fork worker would start with
                    # next_sid=0 and any newly seen storage (e.g. paged AdamW8bit
                    # cpu moment buffers) would collide with sids already owned
                    # by previously-saved units, silently overwriting their
                    # device tag in manifest.sid_devices on save.
                    _prev_k2s = dict(_manifest.key_to_sid)
                    _su_v2_kwargs["shared_state"] = _SharedPicklerState(
                        prev_key_to_sid=_prev_k2s,
                        next_sid=(max(_prev_k2s.values(), default=-1) + 1),
                        next_oob_idx=_manifest.next_oob_idx,
                    )
                    _warmup_ckpt = getattr(session, 'warmup_ckpt_result', None)
                    _last_ckpt = getattr(session, '_last_ckpt_result', None)
                    _sources = [r for r in [_warmup_ckpt, _last_ckpt] if isinstance(r, _SRR)]
                    # Identity carry-over is the worker-local segment registry
                    # (docs/design/08 §3.1), keyed by session_key — nothing to
                    # thread through here. Only the FU-B flags remain.
                    for _src in _sources:
                        if getattr(_src, 'restore_failed_uids', None):
                            _su_v2_kwargs.setdefault(
                                'restore_failed_uids', set()
                            ).update(_src.restore_failed_uids)

                    _su_result = _save_su(
                        globals_dict=globals_dict,
                        defs=_save_defs,
                        refs=_save_refs,
                        manifest=_manifest,
                        shm_dir=_ckpt_store._session_dir(session_id),
                        object_store=runtime._object_store if hasattr(runtime, '_object_store') else None,
                        session_key=session_key,
                        host_id=_self_host_id,
                        **_su_v2_kwargs,
                    )

                    if _su_result is not None and _su_result.not_persisted:
                        _LAST_NOT_PERSISTED[session_id] = dict(
                            _su_result.not_persisted
                        )

                    _su_dirty_bytes = 0
                    if _su_result is not None:
                        _su_shared = _su_result.shared_state
                        _su_n_new = _su_n_dirty = _su_n_clean = 0

                        # ARENA_POOL_DESIGN Phase 5: save writes per-unit
                        # slices into the host pool via
                        # ``save_units_to_pool`` +
                        # ``flush_external_arenas_pool``.
                        #
                        # IMPORTANT: the pool path is needed for EITHER
                        # GPU storages (``shared.storages``) OR OOB
                        # PEP-574 buffers (``shared.deferred_oob``).
                        # Cells with only CPU data (numpy / pandas /
                        # pyarrow) emit OOB buffers but no GPU storages
                        # — they still need ``flush_external_arenas_pool``
                        # to write per-unit ``oob_layout``, otherwise
                        # restore later sees ``oob_range`` without
                        # ``oob_layout`` and crashes.
                        _has_storages = bool(_su_shared.storages)
                        _has_oob = bool(_su_shared.deferred_oob)
                        _pool_save = _has_storages or _has_oob
                        if _pool_save:
                            # Lazy worker-side attach. Idempotent. Phase 5
                            # makes the pool mandatory — a failed attach
                            # is a configuration error worth surfacing,
                            # not a silent legacy fallback.
                            from looseleaf_backend.checkpoint import (
                                attach_pool_for_worker as _attach_pool,
                            )
                            if not _attach_pool(_ckpt_store):
                                raise RuntimeError(
                                    "arena pool attach failed during save; "
                                    "check LOOSELEAF_ARENA_POOL_PATH / "
                                    "LOOSELEAF_ARENA_POOL_SIZE_GIB and that "
                                    "the pool file exists"
                                )

                            # Shared resources for both pool sub-paths
                            # (storages → save_units_to_pool, OOB →
                            # flush_external_arenas_pool). Hoisted here
                            # so the OOB-only branch (cell with CPU data
                            # but no GPU tensors) can call flush without
                            # re-doing this setup.
                            from looseleaf_backend.arena_actor import (
                                get_arena_actor as _get_actor,
                            )
                            from looseleaf_backend.checkpoint import (
                                save_units_to_pool as _save_units_to_pool,
                                flush_external_arenas_pool as _flush_pool_oob,
                            )
                            _actor = _get_actor(_self_host_id)
                            try:
                                _runtime_for_save = get_runtime()
                                _state_store = getattr(
                                    _runtime_for_save, "_state_store", None,
                                )
                                _redis_client = getattr(
                                    _state_store, "_redis", None,
                                ) if _state_store is not None else None
                            except Exception:
                                _redis_client = None

                        if _has_storages and _ckpt_tracker is not None:
                            # Dirty tracking still runs for stats; the pool
                            # path currently rewrites whole unit slices on
                            # save. Within-slice incremental is left to a
                            # follow-up.
                            _su_batch = []
                            for (_sptr, _dev_idx), _se in _su_shared.storages.items():
                                _pkey = f"{_dev_idx}_{_sptr}_{_se.nbytes}"
                                _sid = _su_shared.key_to_sid.get(_pkey)
                                if _sid is not None:
                                    _su_batch.append((_sid, _se))
                            _su_batch_dirty = _ckpt_tracker.update_batch(_su_batch)
                            for _sid, _se in _su_batch:
                                _chunks = _su_batch_dirty[_sid]
                                if _chunks is None:
                                    _su_n_new += 1
                                    _su_dirty_bytes += _se.nbytes
                                elif len(_chunks) > 0:
                                    _su_n_dirty += 1
                                    _su_dirty_bytes += _se.nbytes
                                else:
                                    _su_n_clean += 1
                            _su_shared.dirty_sids_written = _su_n_new + _su_n_dirty
                            _su_shared.dirty_sids_skipped = _su_n_clean
                            _su_shared.save_bytes = _su_dirty_bytes

                            # Pass per-SID dirty info so save_units_to_pool
                            # can dispatch chunk-level writes for refs_only
                            # units whose model weights changed but whose
                            # var binding was only referenced this round.
                            # Without this, every save would re-DMA the
                            # full base model.
                            _save_units_to_pool(
                                session_id, _ckpt_store, _su_shared,
                                _su_result.saved_units, _manifest,
                                _actor, _self_host_id,
                                dirty_info=_su_batch_dirty,
                                redis_client=_redis_client,
                            )
                            # Prune dirty tracker to the live SID set.
                            _live_sids = set()
                            for _ue in _su_result.saved_units.values():
                                if _ue.owned_sids:
                                    _live_sids.update(_ue.owned_sids)
                            for _ue in _manifest.units.values():
                                if _ue.owned_sids:
                                    _live_sids.update(_ue.owned_sids)
                            _ckpt_tracker.prune(keep=_live_sids)

                        if _has_oob:
                            # OOB PEP-574 buffers flush. Independent of
                            # GPU storages — cells with only CPU data
                            # (numpy / pandas / pyarrow) reach here with
                            # _has_storages=False but still need this to
                            # write per-unit oob_layout. Previously this
                            # was tied to _has_storages and would silently
                            # leave oob_range set without oob_layout,
                            # crashing the next restore.
                            _flush_pool_oob(
                                session_id, _ckpt_store, _su_shared,
                                _su_result.saved_units, _manifest,
                                _actor, _self_host_id,
                                redis_client=_redis_client,
                            )

                        _manifest.encoding_kind = "semantic_unit"
                        _manifest.key_to_sid.update(_su_shared.key_to_sid)
                        _manifest.sid_devices.update(_su_shared.sid_devices)
                        # Persist the monotonic OOB buf_idx counter so
                        # the next save continues from here (Fix 3).
                        _manifest.next_oob_idx = _su_shared.next_oob_idx
                        for _su_uid, _su_entry in _su_result.saved_units.items():
                            _manifest.upsert_unit(_su_entry)
                            # This worker now owns these roots at this uid;
                            # record so it doesn't re-pull its own defs.
                            _record_unit_ids(session_id, {
                                _rn: _su_uid for _rn in _su_entry.root_names
                            })

                        from looseleaf_backend.checkpoint import save_fingerprints
                        _state_store = getattr(runtime, "_state_store", None)
                        _redis = (
                            getattr(_state_store, "_redis", None)
                            if _state_store else None
                        )
                        save_fingerprints(session_id, _ckpt_tracker, _redis)
                        _save_manifest_everywhere(_manifest, session_id, runtime, _ckpt_store)
                        # 16·A1: only now — with the new manifest durably
                        # in Redis — release the previous-generation
                        # blobs the re-pickled refs units replaced.
                        from looseleaf_backend.unit_graph import (
                            release_stale_blobs,
                        )
                        release_stale_blobs(
                            _su_result,
                            object_store=(
                                runtime._object_store
                                if hasattr(runtime, "_object_store") else None
                            ),
                            session_key=session_key,
                        )

                    _save_elapsed = time.perf_counter() - _save_t0
                    _su_n_ckpt = sum(1 for u in _su_result.saved_units.values() if u.backend == "checkpoint") if _su_result else 0
                    _su_n_ray = (len(_su_result.saved_units) - _su_n_ckpt) if _su_result else 0
                    # L0 — SAVE phase end. Consolidates the old
                    # [SEMANTIC-UNIT-SAVE] + [GPU] DEFERRED SAVE pair
                    # which carried overlapping totals; this single
                    # line has all of it.
                    dlog(
                        level=0, depth=1, tag="SAVE",
                        msg=(
                            f"end sid={session_id} "
                            f"total={_save_elapsed*1000:.0f}ms "
                            f"units={_su_n_ckpt}ckpt+{_su_n_ray}ray "
                            f"dirty_bytes={_su_dirty_bytes}"
                        ),
                    )
                except Exception as _save_exc:
                    import traceback
                    # L0 — SAVE error always at default verbosity.
                    dlog(
                        level=0, depth=1, tag="SAVE",
                        msg=(
                            f"end sid={session_id} status=ERROR\n"
                            f"{traceback.format_exc()}"
                        ),
                    )
                    # Explicit, not silent (docs/design/06 §3.1): the /run
                    # stream reports this after the result so ``done`` can
                    # carry status=error — state is NOT durable.
                    _LAST_SAVE_ERROR[session_id] = (
                        f"state save failed after execution: "
                        f"{type(_save_exc).__name__}: {_save_exc}"
                    )
                # (No finally clear — outer /run owns the BUSY marker.)

            # Eager save: run the save now, inside the /run BUSY
            # window. After this returns, manifest.units has the
            # finalized arena_layout for any post-exec SIDs, so a
            # subsequent _mirror_l1_state call sees real byte sizes.
            await asyncio.to_thread(_save)

            # Mirror VRAM state with post-save byte sizes (c is no
            # longer under-counting). The /run handler's BUSY marker
            # still covers us until event_stream's finally clears it.
            try:
                await _mirror_l1_state(session_id)
            except Exception:
                pass

        # Record this session's arena home host so future placement
        # Stage 1 can pin GPU cells back here (affinity).
        _refresh_arena_home()

        return cell_result, eval_stats.to_dict() if eval_stats else None


async def _warmup_fetch(
    session_id: str,
    session_key: str,
    session: Any,
    runtime: Any,
    globals_dict: dict,
    refs: list[str],
    ref_imports: list,
    warmup_record: dict,
) -> None:
    """Fetch missing refs for warmup. Serialized by caller via session.lock.

    `ref_imports` is used only to filter out names that warmup binding
    will inject into globals (so they don't get requested via the unpickle
    path). Same role the old `min_imports` argument had — renamed for
    clarity since we no longer carry the broader min_imports here.
    """
    import time as _time

    filtered_refs, _ = _filter_deps_for_imports(refs, [], ref_imports)
    missing_refs = _stale_or_missing_refs(session_id, filtered_refs, globals_dict, runtime)
    in_globals = [r for r in filtered_refs if r in globals_dict]
    dlog(
        level=1, depth=2, tag="WARMUP-FETCH",
        msg=(
            f"vars have={in_globals} "
            f"need={missing_refs}"
        ),
    )
    _fetch_start = _time.perf_counter()

    if missing_refs:
        # Skip checkpoint restore if already done.
        _has_ckpt = getattr(session, 'warmup_ckpt_result', None) is not None
        _ckpt_result = None

        def _do_checkpoint_restore() -> Any:
            result = _do_semantic_restore(
                session_id, session_key, runtime, missing_refs,
                session=session, label="WARMUP",
            )
            if isinstance(result, tuple):
                return result[0]
            return result

        dlog(
            level=1, depth=2, tag="RESTORE",
            msg=f"start ckpt={'incremental' if _has_ckpt else 'full'}",
        )
        _gather_t = _time.perf_counter()
        # Always use semantic restore (handles both checkpoint and ray units).
        # When _has_ckpt=True, missing_refs are only CPU vars → semantic restore
        # loads only their ray units, no checkpoint arena DMA.
        _ckpt_result = await asyncio.to_thread(_do_checkpoint_restore)
        dlog(
            level=1, depth=2, tag="WARMUP",
            msg=(
                f"gather-done session={session_id} "
                f"elapsed={(_time.perf_counter()-_gather_t)*1000:.0f}ms"
            ),
        )

        # Merge restore result into globals
        if _ckpt_result is not None:
            from looseleaf_backend.checkpoint import (
                SemanticRestoreResult,
                reload_fingerprints,
            )
            dlog(
                level=2, depth=2, tag="WARMUP-DEBUG",
                msg=(
                    f"_ckpt_result type={type(_ckpt_result).__name__} "
                    f"is_SRR={isinstance(_ckpt_result, SemanticRestoreResult)}"
                ),
            )
            if isinstance(_ckpt_result, SemanticRestoreResult):
                globals_dict.update(_ckpt_result.globals_dict)
                session.warmup_ckpt_result = _ckpt_result
                dlog(
                    level=2, depth=2, tag="WARMUP-DEBUG",
                    msg=(
                        f"stored warmup_ckpt_result "
                        f"vars={len(_ckpt_result.globals_dict)}"
                    ),
                )
                if _ckpt_result.gpu_sid_storages:
                    try:
                        _runtime = get_runtime()
                        _state_store = getattr(_runtime, "_state_store", None)
                        _redis = (
                            getattr(_state_store, "_redis", None)
                            if _state_store else None
                        )
                        reload_fingerprints(
                            session_id,
                            _get_checkpoint_tracker(),
                            _ckpt_result.gpu_sid_storages,
                            _redis,
                        )
                    except Exception:
                        LOGGER.warning("Warmup fingerprint reload failed", exc_info=True)
            else:
                raise TypeError(
                    "Warmup restore expected SemanticRestoreResult, got "
                    f"{type(_ckpt_result).__name__}"
                )


    _fetch_ms = (_time.perf_counter() - _fetch_start) * 1000
    dlog(
        level=1, depth=2, tag="WARMUP-FETCH",
        msg=(
            f"done session={session_id} "
            f"refs={len(filtered_refs)} elapsed={_fetch_ms:.0f}ms"
        ),
    )
    warmup_record["fetch_ms"] = _fetch_ms
    warmup_record["fetch_refs"] = filtered_refs


async def warmup_container(
    *,
    session_id: str,
    ref_imports: list[MinImportModel],
    refs: list[str],
    skip_fetch: bool = False,
) -> None:
    """Incremental FETCH before the real /run request arrives.

    Supports multiple calls: each call re-establishes ref-driven imports
    and fetches new/updated refs incrementally. The event is reused
    across calls so execute_cell() only needs to wait once.

    `ref_imports` is the ref-closure-driven import set (the only thing
    warmup binds into globals). The broader min_imports does NOT travel
    on the prefetch path; it's only carried in the run payload and is
    shipped once to zygote at exec time inside execute_cell.
    """
    import time as _time
    dlog(
        level=1, depth=1, tag="WARMUP",
        msg=f"start PID={os.getpid()} session={session_id} refs={refs}",
    )

    # Reuse existing event if this is an incremental warmup call.
    # Only create a new event on the first warmup for this session.
    event = _WARMUP_EVENTS.get(session_id)
    if event is None:
        event = asyncio.Event()
        _WARMUP_EVENTS[session_id] = event
    else:
        # Clear event so execute_cell() waits for this warmup to finish
        event.clear()

    # Initialize warmup stats for this session
    warmup_record: dict[str, Any] = {
        "prepare_ms": 0.0,
        "import_ms": 0.0,
        "import_packages": [],
        "fetch_ms": 0.0,
        "fetch_refs": [],
    }

    _warmup_wall_start = _time.perf_counter()
    try:
        # === ARENA PRE-ALLOCATE (background) ===
        _arena_t = _time.perf_counter()
        # ARENA_POOL_DESIGN Phase 5: pool is mandatory and prefaulted
        # host-wide at actor init — the legacy per-session 22 GiB
        # arena.bin warmup is gone.
        _arena_ms = (_time.perf_counter() - _arena_t) * 1000

        _sess_t = _time.perf_counter()
        session = await _SESSIONS.get(session_id)
        async with session.lock:
            runtime = get_runtime()
            session_key = runtime.session_key_for_id(session_id)
            globals_dict = session.globals_dict
            _sess_ms = (_time.perf_counter() - _sess_t) * 1000

            # === IMPORT PHASE (warmup) ===
            # Re-establish ref-driven imports — same set as execute_cell's
            # IMPORT phase. Idempotent: _ensure_min_imports skips entries
            # already in globals_dict, so multiple warmup calls during
            # typing don't redo the work.
            _imp_t = _time.perf_counter()
            if ref_imports:
                _ensure_min_imports(
                    globals_dict=globals_dict,
                    ref_imports=ref_imports,
                )
            _imp_ms = (_time.perf_counter() - _imp_t) * 1000

            dlog(
                level=1, depth=2, tag="WARMUP",
                msg=(
                    f"phases session={session_id} "
                    f"arena={_arena_ms:.0f}ms session={_sess_ms:.0f}ms "
                    f"imports={_imp_ms:.0f}ms (n={len(ref_imports)})"
                ),
            )

            if not skip_fetch:
                await _warmup_fetch(
                    session_id, session_key, session, runtime,
                    globals_dict, refs, ref_imports, warmup_record,
                )

        # Store warmup stats for later consumption by execute_cell()
        _WARMUP_STATS[session_id] = warmup_record
    except Exception as _warmup_exc:
        dlog(
            level=0, depth=2, tag="WARMUP",
            msg=(
                f"EXCEPTION session={session_id} "
                f"wall={(_time.perf_counter()-_warmup_wall_start)*1000:.0f}ms "
                f"error={_warmup_exc}"
            ),
        )
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
    finally:
        _wall_ms = (_time.perf_counter() - _warmup_wall_start) * 1000
        dlog(
            level=1, depth=1, tag="WARMUP",
            msg=f"end session={session_id} wall={_wall_ms:.0f}ms",
        )
        event.set()


def _get_redis_client() -> Any:
    """Get a Redis client for task completion signaling."""
    try:
        import redis
    except ImportError:
        return None
    from looseleaf_backend._redis import client_from_env

    return client_from_env()


# ---------------------------------------------------------------------------
# L1 cache state mirror (Buffer Pool Design)
#
# The worker is the source of truth for "what SIDs are currently in VRAM".
# Server-side placement / eviction decisions need this externally
# visible, so after every load (warmup / drain / post-save) the worker
# pushes a snapshot of (sid → arena_bytes) + a fresh anchor to Redis.
#
# Invariants the mirror enforces:
#   I1  Mirror-before-clear: Phase 2 will wrap caller endpoints in
#       set/clear of the transitioning marker; the call to
#       ``_mirror_l1_state`` MUST sit inside the try block, completing
#       before the finally clear runs.
#   I4  Anchor refresh only on physical change: per-worker cache below
#       tracks the last-mirrored SID set; if the current set equals it,
#       no Redis write happens and the anchor stays put.
#
# Phase 1: mirror runs and writes Redis but nothing reads it for
# decisions. Placement gets a diagnostic log of the L values; real
# consumption lands in Phase 3.
# ---------------------------------------------------------------------------

# Per-session in-memory cache of the last SID set mirrored to Redis.
# A worker only serves one session over its lifetime, so this is
# effectively a single Optional[set[int]], but a dict keeps the
# invariant explicit.
_MIRRORED_SIDS_CACHE: dict[str, set[int]] = {}


async def _mirror_l1_state(session_id: str) -> None:
    """Mirror VRAM-resident SID set + anchor to Redis.

    Reads the in-memory ``manifest.live_storages`` (what's currently
    in VRAM after the latest restore/save) and the per-unit
    ``arena_layout`` for per-SID byte accounting, compares against
    the worker-local cache of last-mirrored SIDs, and writes to
    Redis only when the set actually changes.

    Safe to call from any endpoint after work completes. Best-effort:
    Redis failures leave the cache unchanged (Phase 2's BUSY marker
    will then keep the worker un-evictable until its TTL — see
    BUFFER_POOL_IMPLEMENTATION_PLAN R5).
    """
    if not session_id:
        return

    try:
        session = await _SESSIONS.get(session_id)
    except Exception:
        return

    manifest = getattr(session, "manifest", None)
    if manifest is None:
        # No restore has happened — fresh session. Mirror an empty
        # set so the anchor is initialized to the current clock; this
        # is the on_admit semantics from BUFFER_POOL_DESIGN §12.
        current_sids: set[int] = set()
        per_sid_bytes: dict[int, int] = {}
    else:
        live = getattr(manifest, "live_storages", None) or {}
        current_sids = set(int(s) for s in live.keys())
        # Per-SID byte map from manifest.units[*].arena_layout.
        # arena_layout: dict[int, tuple[int, int]] mapping
        # sid → (offset, nbytes).
        per_sid_bytes = {}
        for unit in (getattr(manifest, "units", None) or {}).values():
            layout = getattr(unit, "arena_layout", None)
            if not layout:
                continue
            for sid, ofs_size in layout.items():
                if (
                    isinstance(ofs_size, (list, tuple))
                    and len(ofs_size) >= 2
                ):
                    try:
                        per_sid_bytes[int(sid)] = int(ofs_size[1])
                    except (ValueError, TypeError):
                        pass

    last = _MIRRORED_SIDS_CACHE.get(session_id)
    if last is not None and current_sids == last:
        # I4: physical state didn't change — no anchor refresh, no
        # Redis write. This is the streaming-defense invariant from
        # design §5.6.
        return

    # SIDs present in live_storages but not yet in any unit's
    # arena_layout are post-exec, pre-save tensors: their size is
    # unknown until save writes the layout. Treat as 0 contribution
    # to c until save runs. The next mirror call (after save) will
    # update with real sizes.
    entries = [(s, per_sid_bytes.get(s, 0)) for s in current_sids]

    try:
        from looseleaf_backend.gpu_pool import RedisGpuPool

        pool = RedisGpuPool.from_env()
    except Exception:
        return

    host_id_raw = os.environ.get(
        "LOOSELEAF_HOST_ID", "",
    ).strip()
    host_id = host_id_raw if host_id_raw else None

    try:
        clock = pool.get_clock(host_id)
        pool.set_loaded_sids(session_id, entries)
        pool.set_anchor(host_id, session_id, clock)
        pool.add_session_to_host(host_id, session_id)
    except Exception as exc:
        # L0 — mirror failure is a real concern because it lets the
        # next mirror call see a stale cache + stale Redis. Surface.
        dlog(
            level=0, depth=2, tag="L1",
            msg=f"mirror-failed sid={session_id} err={exc!r}",
        )
        return

    _MIRRORED_SIDS_CACHE[session_id] = current_sids
    total_bytes = sum(b for _, b in entries)
    dlog(
        level=1, depth=2, tag="L1",
        msg=(
            f"mirror sid={session_id} n_sids={len(entries)} "
            f"c={total_bytes} anchor={clock} "
            f"L={clock + total_bytes}"
        ),
    )


def _clear_mirror_cache(session_id: str) -> None:
    """Drop the worker-local mirror cache for ``session_id``.

    Called on session close / evict so the next admit starts from
    a known empty state.
    """
    _MIRRORED_SIDS_CACHE.pop(session_id, None)


def _busy_pool_and_name() -> tuple[Optional[Any], Optional[str]]:
    """Look up ``(RedisGpuPool, container_name)`` for this worker.

    Returns ``(None, None)`` when either piece is missing — e.g.
    test harness with no ``LOOSELEAF_GPU_CONTAINER_NAME``
    env, or Redis import failure. Endpoint wrappers tolerate the
    None case by skipping the BUSY marker write (the request still
    runs; eviction protection just degrades to legacy behavior).
    """
    name_raw = os.environ.get(
        "LOOSELEAF_GPU_CONTAINER_NAME", "",
    ).strip()
    if not name_raw:
        return (None, None)
    try:
        from looseleaf_backend.gpu_pool import RedisGpuPool

        return (RedisGpuPool.from_env(), name_raw)
    except Exception:
        return (None, None)


def _set_busy() -> tuple[Optional[Any], Optional[str]]:
    """Phase 2: set the BUSY marker for this worker. Return
    ``(pool, name)`` so the caller can clear it in a finally clause.

    The marker is a lease (Batch 2 Phase C): set with the liveness TTL
    and registered with this worker's LivenessLease, whose renewal
    thread keeps it alive for as long as the cell runs — hours of
    training included. If this process dies mid-cell, renewal stops,
    the marker expires with the ready_flag, and recover_leaked_devices
    reclaims the device instead of skipping the stale marker forever.
    """
    from looseleaf_backend import _liveness

    pool, name = _busy_pool_and_name()
    if pool is not None and name is not None:
        try:
            pool.set_transitioning(name, ttl=_liveness.TTL_SECONDS)
            if _LIVENESS_LEASE is not None:
                _LIVENESS_LEASE.renew_also(
                    pool._transitioning_key(name),
                    _liveness.TTL_SECONDS,
                )
        except Exception as exc:
            dlog(
                level=0, depth=2, tag="WORKER",
                msg=f"set-busy-failed err={exc!r}",
            )
    return (pool, name)


def _clear_busy(pool: Optional[Any], name: Optional[str]) -> None:
    """Phase 2: clear the BUSY marker. Always safe to call;
    no-op when ``pool`` or ``name`` is None.
    """
    if pool is None or name is None:
        return
    try:
        if _LIVENESS_LEASE is not None:
            _LIVENESS_LEASE.drop(pool._transitioning_key(name))
        pool.clear_transitioning(name)
    except Exception as exc:
        # L0 — failure to clear leaves the worker un-evictable until
        # the lease TTL runs out (the renewal was dropped above, so
        # the marker self-expires). Surface so it doesn't go silent.
        dlog(
            level=0, depth=2, tag="WORKER",
            msg=f"clear-busy-failed name={name} err={exc!r}",
        )


def _refresh_arena_home() -> None:
    """Record this session's GPU arena home host after cell execution.

    Writes ``session:{sid}:gpu_arena_last_home`` (7-day TTL — affinity
    state, survives idle periods so future placement Stage 1 can pin
    GPU cells back to this host before falling back to hash). Phase 4
    of the buffer-pool plan removed the warm_worker TTL refresh that
    this function used to do; the warm_worker key is now persistent
    until evict / WS-close / FLUSHDB.
    """
    if not _current_session_id:
        return
    host_id = os.environ.get("LOOSELEAF_HOST_ID", "").strip()
    if not host_id:
        return
    client = _get_redis_client()
    if client is None:
        return
    try:
        # Session-level, cross-host key (no :host: namespace).
        ah_key = (
            f"looseleaf:session:{_current_session_id}"
            ":gpu_arena_last_home"
        )
        client.set(ah_key, host_id, ex=7 * 24 * 3600)
    except Exception:
        pass
    finally:
        try:
            client.close()
        except Exception:
            pass


def create_app() -> Any:
    try:
        from fastapi import FastAPI
    except ImportError as exc:
        raise RuntimeError(
            "fastapi and pydantic are required to run the GPU worker"
        ) from exc

    app = FastAPI()

    def _publish_ready() -> None:
        name = os.getenv("LOOSELEAF_GPU_CONTAINER_NAME")
        dlog(level=2, depth=2, tag="WORKER", msg=f"publish-ready name={name}")
        if not name:
            dlog(
                level=2, depth=2, tag="WORKER",
                msg="publish-ready no container name, skipping",
            )
            return
        try:
            import redis
        except Exception as e:
            dlog(
                level=2, depth=2, tag="WORKER",
                msg=f"publish-ready redis import failed: {e}",
            )
            return
        from looseleaf_backend._redis import client_from_env

        client = client_from_env()
        prefix = "looseleaf:gpu"  # code constant (09-config-contract 1.3)
        # Cross-machine: keys are host-scoped so they route to the right
        # pool's wait_for_container_ready on this host.
        host_id = os.environ.get("LOOSELEAF_HOST_ID", "").strip()
        if not host_id:
            dlog(
                level=2, depth=2, tag="WORKER",
                msg=(
                    "publish-ready LOOSELEAF_HOST_ID "
                    "is required; skipping"
                ),
            )
            return
        scope = f"{prefix}:host:{host_id}"
        signal_key = f"{scope}:container:{name}:ready"
        flag_key = f"{scope}:container:{name}:ready_flag"
        dlog(
            level=2, depth=2, tag="WORKER",
            msg=f"publish-ready signal_key={signal_key} flag_key={flag_key}",
        )
        _client_handed_off = False
        try:
            # Signal TTL (for cleanup if no one consumes)
            signal_ttl_raw = os.getenv("LOOSELEAF_GPU_READY_TTL_SECONDS", "60")
            signal_ttl = int(signal_ttl_raw)
            # Liveness lease (Batch 2 Phase A): the flag carries a TTL
            # and a daemon thread renews it while this process lives.
            # Clean exits still delete the flag (immediate reclaim);
            # unclean exits (SIGKILL/OOM/container rm -f) stop renewal,
            # the flag expires, and the server's recover_leaked_devices
            # sweep — which keys death on flag absence — returns this
            # worker's device/port to the pool. Death = silence, never
            # duration: a long training cell renews throughout.
            global _LIVENESS_LEASE
            from looseleaf_backend._liveness import LivenessLease
            _LIVENESS_LEASE = LivenessLease(client, flag_key)
            _LIVENESS_LEASE.start()
            _client_handed_off = True   # lease owns the client now
            dlog(
                level=2, depth=2, tag="WORKER",
                msg="publish-ready flag set OK (liveness lease started)",
            )
            # Push multiple signals so concurrent BLPOP waiters (speculation
            # + dispatcher) each get one.  Surplus entries are cleaned up by TTL.
            client.rpush(signal_key, *["ready"] * 5)
            dlog(
                level=2, depth=2, tag="WORKER",
                msg="publish-ready signal pushed OK",
            )
            if signal_ttl > 0:
                client.expire(signal_key, signal_ttl)
            dlog(
                level=1, depth=1, tag="WORKER",
                msg=f"ready-signal published: {name}",
            )
            LOGGER.info("GPU worker ready signaled: %s", name)
        except Exception as e:
            dlog(
                level=2, depth=2, tag="WORKER",
                msg=f"publish-ready FAILED: {e}",
            )
            LOGGER.exception("GPU worker failed to publish ready signal")
        finally:
            # The liveness lease keeps renewing on this client for the
            # worker's lifetime — only close it if the hand-off never
            # happened (publish failed before the lease started).
            if not _client_handed_off:
                try:
                    client.close()
                except Exception:
                    pass

    @app.on_event("shutdown")
    async def _on_sigterm_shutdown() -> None:
        # Deliberate teardown (docker stop -> zygote SIGTERMs workers;
        # uvicorn catches it, drains requests, then runs this). Run the
        # same orderly cleanup as /evict so the pool gets its device /
        # port / routing keys back immediately instead of waiting out
        # the liveness lease. /evict exits via os._exit before this can
        # fire; _SHUTDOWN_DONE double-guards against a second release
        # (release_device_and_port is a bare RPUSH — releasing twice
        # would corrupt the available pool).
        if _SHUTDOWN_DONE:
            return
        try:
            completed = await asyncio.wait_for(
                _perform_shutdown("sigterm"), timeout=30,
            )
        except Exception as exc:
            # Dying anyway — the liveness lease is stopped (or the
            # process dies with it), so the flag expires and
            # recover_leaked_devices reclaims within one sweep.
            dlog(
                level=0, depth=1, tag="WORKER",
                msg=f"sigterm-shutdown-failed err={exc!r}",
            )
            return
        dlog(
            level=1, depth=1, tag="WORKER",
            msg=f"exit reason=sigterm clean={completed}",
        )

    @app.on_event("startup")
    async def _on_startup() -> None:
        # Reaffirm process role as data_plane. The zygote fork hook
        # already set this in the child, but ``execute_cell``'s
        # ``enter_user_cell`` boundary uses ContextVar.set/reset, and
        # we want the outer reset to land on a known role rather than
        # whatever was inherited.
        from looseleaf_backend._log_context import (
            set_role as _set_log_role,
        )
        from looseleaf_backend._log_handler import (
            install as _install_log_handler,
        )
        _set_log_role("data_plane")
        _install_log_handler()

        # Mount the shared package pool before any cell execution.
        try:
            from looseleaf_backend.package_layer import (
                mount_package_pool,
            )
            mounted = mount_package_pool()
            if mounted:
                dlog(
                    level=1, depth=1, tag="WORKER",
                    msg=f"package-pool {mounted}",
                )
        except Exception as e:
            # L0 — package pool mount failure means imports will hit
            # the slow path; surface at default verbosity.
            dlog(
                level=0, depth=1, tag="WORKER",
                msg=f"package-pool-mount-failed err={e!r}",
            )

        await asyncio.to_thread(_publish_ready)
        # Phase 4: idle timer retired. Worker stays alive until /evict
        # (cache eviction) or WS-close.
        dlog(
            level=1, depth=1, tag="WORKER",
            msg="ready (no idle timer; cache-eviction only)",
        )

    @app.post("/run")
    async def run_cell(body: RunRequestModel):
        """Execute a cell with SSE streaming for real-time stdout.

        Keep-alive model: worker stays alive after /run, handles multiple
        cells. Save runs in the same thread after exec (cache locality),
        but SSE returns result as soon as exec finishes. Worker exits
        only on /evict (cache pressure) or WS-disconnect.
        """
        from starlette.responses import StreamingResponse

        global _current_session_id, _cell_executed
        global _exec_done_event, _exec_cell_result
        import threading as _threading
        _current_session_id = body.session_id
        _cell_executed = True
        # Fresh Event and result holder for this exec
        _exec_done_event = _threading.Event()
        _exec_cell_result = [None]

        # Phase 2: BUSY marker covers exec + eager save. Setting it
        # BEFORE creating event_stream ensures any concurrent /evict
        # that arrives during StreamingResponse setup sees BUSY.
        # The marker is cleared inside event_stream's finally AFTER
        # exec_task has fully drained (which now includes the
        # in-task save) — so evict never sees a worker with
        # un-mirrored / un-saved state.
        _busy_pool, _busy_name = _set_busy()

        async def event_stream():
            import json as _json

            from looseleaf_backend.jupyter_exec import sse_line

            def _drain():
                out = []
                if _current_event_queue is not None:
                    while not _current_event_queue.empty():
                        try:
                            out.append(_current_event_queue.get_nowait())
                        except Exception:
                            break
                return out

            try:
                yield sse_line("status", {"state": "busy"})

                # Run execute_cell in background (exec + save in same thread).
                exec_task = asyncio.create_task(execute_cell(
                    session_id=body.session_id,
                    code=body.code,
                    refs=body.refs,
                    defs=body.defs,
                    ref_imports=body.ref_imports,
                    min_imports=body.min_imports,
                    cell_id=body.cell_id,
                ))

                # Stream the cell's contract events live until exec is done
                # (save may still be running in the background thread).
                while not _exec_done_event.is_set():
                    for _k, _d in _drain():
                        yield sse_line(_k, _d)
                    await asyncio.sleep(0.01)  # 10ms poll
                for _k, _d in _drain():
                    yield sse_line(_k, _d)

                # The RunOutcome carries ok + the real execution_count.
                outcome = _exec_cell_result[0]
                if outcome is None:
                    # exec raised before producing an outcome — surface it.
                    _ename = "RuntimeError"
                    try:
                        await exec_task
                        msg = "unknown exec error"
                    except Exception as exc:
                        msg = str(exc)
                        _ename = type(exc).__name__
                    yield sse_line("error", {
                        "ename": _ename, "evalue": msg, "traceback": [msg],
                    })

                # Drain exec_task before clearing BUSY: its tail does the
                # eager save + _mirror_l1_state, which must complete before
                # ``done`` (A2: done = state durable) and before evict.
                if not exec_task.done():
                    try:
                        await exec_task
                    except Exception:
                        pass
                for _k, _d in _drain():   # any events emitted late in save
                    yield sse_line(_k, _d)

                _save_err = _LAST_SAVE_ERROR.pop(body.session_id, None)
                if _save_err:
                    yield sse_line("error", {
                        "ename": "StateSaveFailed", "evalue": _save_err,
                        "traceback": [_save_err],
                    })

                # Not-persisted names (docs/design/06 §5): visible stderr
                # warning in the defining cell; execution still ok.
                _not_persisted = _LAST_NOT_PERSISTED.pop(body.session_id, None)
                if _not_persisted:
                    from looseleaf_backend.jupyter_exec import (
                        not_persisted_message,
                    )
                    yield sse_line("stream", {
                        "name": "stderr",
                        "text": not_persisted_message(_not_persisted),
                    })

                _ok = bool(outcome and outcome.ok) and not _save_err
                _done: dict = {"status": "ok" if _ok else "error"}
                if outcome is not None:
                    _done["execution_count"] = outcome.execution_count
                if _not_persisted:
                    _done["not_persisted"] = _not_persisted
                yield sse_line("done", _done)

                # Phase 4: post-exec idle timer retired. Worker stays
                # warm until /evict (cache eviction).
            finally:
                _clear_busy(_busy_pool, _busy_name)

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    @app.post("/warmup")
    async def warmup(body: WarmupRequestModel) -> dict[str, Any]:
        """Hot-path warmup: caller (endpoint) supplies the single cell's
        ref-driven imports + refs. We re-establish session state on this
        fresh worker but never speculate on cell-body fresh imports —
        those run in user code at exec time.

        Honors the per-cell minimum dependency set computed by the DAG
        daemon. We do NOT union with other cells' state — that would defeat
        the purpose of computing minimal deps. Per-cell prewarm naturally
        accumulates state in globals_dict via passive carryover (idempotent
        import + globals dedup), so switching focus across cells does not
        require any session-wide replay.
        """
        global _current_session_id
        # Phase 2: BUSY marker covers the entire handler. Cleared in
        # finally so the mirror (which happens before this finally)
        # completes while the worker is still BUSY (invariant I1).
        _busy_pool, _busy_name = _set_busy()
        try:
            _current_session_id = body.session_id

            await warmup_container(
                session_id=body.session_id,
                ref_imports=list(body.ref_imports) if body.ref_imports else [],
                refs=list(body.refs) if body.refs else [],
                skip_fetch=body.skip_fetch,
            )

            # Phase 2: NO worker-side mirror on the /warmup path. The
            # server's /prefetch endpoint pre-mirrors loaded_sids and
            # anchor before kicking us, using closure resolution over
            # the persisted manifest. By the time we finish loading,
            # Redis already reflects the post-load state — re-mirroring
            # here would be a redundant write.

            return {"ok": True}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
        finally:
            _clear_busy(_busy_pool, _busy_name)

    @app.post("/drain")
    async def drain(body: DrainRequestModel) -> dict[str, Any]:
        """Cold-path warmup: drain pending prefetch items from the mailbox.

        Endpoint kicks /drain after spawn (or whenever items may be queued
        but no warm worker existed at the time the prefetch arrived). The
        worker pops items one-by-one from the per-session HASH mailbox via
        an atomic Lua script, calling warmup_container() per cell. New
        items HSET while drain is running are picked up by the next pop;
        the loop exits when the mailbox is empty.
        """
        global _current_session_id
        # Phase 2: BUSY marker covers the whole drain (which may be a
        # batch of warmup_container calls). Mirror runs once at the
        # end of the loop, before this finally clears the marker (I1).
        _busy_pool, _busy_name = _set_busy()
        try:
            _current_session_id = body.session_id

            try:
                from looseleaf_backend.gpu_pool import RedisGpuPool
                pool = RedisGpuPool.from_env()
            except Exception as exc:
                dlog(
                    level=0, depth=2, tag="DRAIN",
                    msg=f"pool-unavailable {exc}",
                )
                return {"ok": True, "drained": 0}

            drained = 0
            while True:
                try:
                    item = await asyncio.to_thread(
                        pool.pop_prefetch_item, body.session_id,
                    )
                except Exception as exc:
                    dlog(
                        level=0, depth=2, tag="DRAIN",
                        msg=f"pop-failed {exc}",
                    )
                    break
                if item is None:
                    break
                cell_id, refs, raw_ref_imports = item
                # Mailbox payload is ref_imports (post-refactor) — the
                # broader minImports never travels on the prefetch path.
                # See gpu_pool.put_prefetch_item / pop_prefetch_item.
                ref_imports = [
                    MinImportModel(
                        module=imp.get("module", ""),
                        definition=imp.get("definition", ""),
                        imported_symbol=imp.get("imported_symbol"),
                        import_level=imp.get("import_level"),
                    )
                    for imp in raw_ref_imports
                ]
                # L0 — CELL phase boundary. ``cell_start()`` resets
                # the per-thread t+0ms reference so subsequent dlog
                # lines show times relative to THIS cell's start
                # instead of the worker process start. Critical: this
                # is the entry point for /prefetch which arrives
                # before /run, so timestamps anchor to the prefetch.
                _dlog_cell_start()
                dlog(
                    level=0, depth=0, tag="CELL",
                    msg=(
                        f"start cell={cell_id} refs={refs} "
                        f"ref_imports={len(ref_imports)}"
                    ),
                )
                try:
                    await warmup_container(
                        session_id=body.session_id,
                        ref_imports=ref_imports,
                        refs=refs,
                        skip_fetch=False,
                    )
                    drained += 1
                except Exception as exc:
                    dlog(
                        level=0, depth=2, tag="DRAIN",
                        msg=f"failed cell={cell_id} error={exc}",
                    )

            # Phase 2: no mirror here. The /prefetch endpoint that
            # queued these items already pre-mirrored Redis (server-
            # authoritative). The drain loop just satisfies the actual
            # loads; Redis is already up to date.

            return {"ok": True, "drained": drained}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
        finally:
            _clear_busy(_busy_pool, _busy_name)

    @app.post("/evict")
    async def evict(body: EvictRequestModel) -> dict[str, Any]:
        """Phase 2: server-triggered worker eviction.

        Returns:
          - ``{"ok": True}`` if shutdown completed; worker will
            exit shortly after the response is sent.
          - ``{"ok": False, "busy": True}`` if any in-flight work
            (warmup / run / save / draining) is happening — the
            server's placement layer picks a different victim.
          - ``{"ok": False, "deferred": True}`` if a concurrent
            spawn lock is held (rare; transient).

        BUSY-exclusion (invariant I2) is the hard rule: a worker
        with any non-empty ``transitioning`` marker rejects evict
        regardless of L value. The server retries with a different
        victim.
        """
        pool, name = _busy_pool_and_name()
        if pool is None or name is None:
            # No marker channel to inspect — be conservative and
            # refuse rather than risk killing a worker mid-work.
            return {
                "ok": False, "busy": True,
                "reason": "no-marker-info",
            }

        # I2: BUSY-exclusion. Any in-flight work blocks evict.
        if pool.is_busy(name):
            dlog(
                level=1, depth=2, tag="EVICT",
                msg=f"reject busy name={name}",
            )
            return {"ok": False, "busy": True}

        # Claim the eviction window with the BUSY marker so any
        # concurrent /run / /warmup landing on this worker reads
        # BUSY and races against transition_lock("stopping") below
        # (which serializes lifecycle transitions per session).
        # Bounded window (shutdown phases + HTTP ack), one-shot TTL —
        # if we crash mid-evict the marker expires and recovery
        # reclaims the device.
        try:
            pool.set_transitioning(name, ttl=180)
        except Exception as exc:
            dlog(
                level=0, depth=2, tag="EVICT",
                msg=f"set-evicting-failed err={exc!r}",
            )

        dlog(
            level=1, depth=1, tag="EVICT",
            msg=f"start name={name} reason={body.reason}",
        )

        completed = await _perform_shutdown("evict")
        if not completed:
            # Rare: transition_lock acquisition lost to a
            # concurrent spawn ("starting"). Server retries.
            try:
                pool.clear_transitioning(name)
            except Exception:
                pass
            return {"ok": False, "deferred": True}

        # Shutdown succeeded; process must now exit. Defer until
        # after this response is sent so the server gets the ack.
        async def _exit_after_response() -> None:
            await asyncio.sleep(0.1)
            dlog(level=1, depth=1, tag="WORKER", msg="exit reason=evict")
            os._exit(0)

        asyncio.create_task(_exit_after_response())
        return {"ok": True}

    @app.post("/reset")
    async def reset(body: ResetRequestModel) -> dict[str, Any]:
        """Reset session state on GPU worker.

        Args:
            body.session_id: Session to reset (None for all)
            body.cleanup_ray: If True, also delete Ray objects (permanent cleanup).
                             If False (default), only clear GPU memory (user may return).
        """
        try:
            await _SESSIONS.reset(body.session_id)

            # Drop the L1 mirror cache so the next /warmup starts from
            # a known-empty state. The next mirror call will refresh
            # both loaded_sids and anchor in Redis.
            if body.session_id is not None:
                _clear_mirror_cache(body.session_id)

            # Clean up Ray object store only if explicitly requested
            # Default: keep Ray state so user can restore data if they return
            objects_unpinned = 0
            cleanup_ray = getattr(body, "cleanup_ray", False)
            if cleanup_ray and body.session_id is not None:
                try:
                    objects_unpinned = cleanup_session_state(body.session_id)
                except Exception as e:
                    LOGGER.warning("Failed to cleanup session state: %s", e)
                # ARENA_POOL_DESIGN Phase 4: fan-out pool_free_session
                # across every host that holds a pool region for this
                # session. Uses the pool_owner overlay as the host
                # directory; falls back to no-op if Redis is missing.
                try:
                    from looseleaf_backend.arena_actor import (
                        pool_release_all_hosts,
                    )
                    runtime = get_runtime()
                    _state_store = getattr(
                        runtime, "_state_store", None,
                    )
                    _redis_client = getattr(
                        _state_store, "_redis", None,
                    ) if _state_store is not None else None
                    result = pool_release_all_hosts(
                        _redis_client, body.session_id,
                    )
                    LOGGER.info(
                        "Pool fan-out release: sid=%s hosts=%s "
                        "failures=%d",
                        body.session_id,
                        result.get("released_hosts", []),
                        len(result.get("failures", [])),
                    )
                except Exception as e:
                    LOGGER.warning(
                        "Pool fan-out release failed: %s", e,
                    )

            # Clean up GPU memory to prevent accumulation across sessions
            mem_before, mem_after = cleanup_gpu_memory()

            # Clean up SHM checkpoint (unpin arena + rm /dev/shm/{session})
            if body.session_id is not None:
                try:
                    ckpt_store = _get_checkpoint_store()
                    ckpt_store.delete_session(body.session_id)
                    dlog(
                        level=1, depth=2, tag="CLEANUP",
                        msg=f"session={body.session_id}",
                    )
                except Exception as e:
                    LOGGER.warning("Failed to cleanup checkpoint: %s", e)

            LOGGER.info(
                "Session reset: session=%s objects_unpinned=%d gpu_freed=%dMB cleanup_ray=%s",
                body.session_id,
                objects_unpinned,
                (mem_before - mem_after) // (1024 * 1024),
                cleanup_ray,
            )
            return {
                "ok": True,
                "objects_unpinned": objects_unpinned,
                "gpu_memory_freed_bytes": mem_before - mem_after,
            }
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    @app.get("/eval_stats")
    async def eval_stats() -> dict[str, Any]:
        """Get evaluation statistics collected during cell executions.

        Only populated when LOOSELEAF_EVAL_BLOAT is on.
        """
        from looseleaf_backend.eval_stats import EVAL_BLOAT

        collector = get_collector()
        return {
            "eval_bloat": EVAL_BLOAT,
            "stats": collector.get_all(),
            "count": len(collector.get_all()),
        }

    @app.post("/eval_stats/clear")
    async def clear_eval_stats() -> dict[str, Any]:
        """Clear all collected evaluation statistics."""
        collector = get_collector()
        count = len(collector.get_all())
        collector.clear()
        return {"ok": True, "cleared": count}

    @app.get("/health")
    async def health() -> dict[str, Any]:
        """Health check endpoint."""
        return {"ok": True}

    return app


app = create_app()
