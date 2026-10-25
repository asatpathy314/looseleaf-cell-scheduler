# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
from __future__ import annotations

import asyncio
import importlib
import os
import time
import uuid
from dataclasses import dataclass
from typing import Any, Optional

import logging
from looseleaf_backend import jupyter_exec
from looseleaf_backend.runtime import get_runtime
from looseleaf_backend.eval_stats import (
    CellEvalStats,
    FetchStats,
    ImportStats,
    SaveStats,
    get_collector,
    get_object_size,
    is_bloat_mode,
    check_gpu_usage,
)

try:
    from pydantic import BaseModel
except Exception:  # pragma: no cover - handled at runtime in create_app
    BaseModel = object  # type: ignore[misc,assignment]

LOGGER = logging.getLogger(__name__)

# Liveness lease renewing this worker's ready_flag (Batch 2 Phase A).
_LIVENESS_LEASE = None


class RestoreFailed(RuntimeError):
    """A cell's state could not be restored on this worker.

    Raised instead of silently degrading; the /run endpoint turns it into
    an ``error`` event so the failure is visible in the cell that caused
    it, not as a NameError several cells later.
    """

# Track container start time for cold start measurement
_CONTAINER_START_TIME = time.time()
_FIRST_CELL_EXECUTED = False

# ---- Phase 3: CPU-side OOB arena support ----
#
# Pre-Phase-3 CPU worker didn't touch the local filesystem arenas
# (``shm_dir=""`` signalled "inline everything"). Phase 3 enables CPU
# cells to externalize large PickleBuffers (big Datasets etc.) to a
# local ``oob_arena.bin`` with host_id tagged in the layout, so GPU or
# CPU workers on other hosts can lazy-pull those ranges.

_cpu_var_store: Any = None  # VariableStore, lazy-init


def _cpu_self_host_id() -> str | None:
    """Phase 3: this CPU host's id, used both as the writer stamp on
    local OOB layout entries and as the 'self' tag when
    ``restore_semantic_units`` decides which ranges are local vs
    foreign. Returns ``None`` in single-host / dev deployments where
    ``LOOSELEAF_HOST_ID`` is unset — restore then treats
    everything as local (Phase 2 behaviour)."""
    hid = os.environ.get("LOOSELEAF_HOST_ID", "").strip()
    return hid or None


# Per-session {var: owning unit_id} for what THIS CPU worker last restored
# or defined — the run-time staleness check (docs/design/06 §4.1, uid tier),
# symmetric with the GPU worker. A ref present in globals whose manifest
# unit id changed was rebound on another worker and must be re-pulled.
_VAR_UNITS: dict[str, dict[str, int]] = {}

# Per-session not-persisted report from the last save (docs/design/06 §5).
# Mirrors gpu_worker._LAST_NOT_PERSISTED.
_LAST_NOT_PERSISTED: dict[str, dict[str, str]] = {}


def _record_unit_ids(session_id: str, var_to_uid: dict) -> None:
    _VAR_UNITS.setdefault(session_id, {}).update(var_to_uid)


def _stale_present_refs(session_id, present, manifest) -> list:
    """Present refs whose manifest uid differs from what we recorded."""
    if not present or manifest is None:
        return []
    recorded = _VAR_UNITS.get(session_id, {})
    r2u = getattr(manifest, "root_to_unit", {})
    return [
        r for r in present
        if r2u.get(r) is not None and recorded.get(r) != r2u.get(r)
    ]


def _get_cpu_var_store() -> Any:
    """Lazy-construct a ``VariableStore`` for this CPU worker.

    Base path resolution follows ``VariableStore.__init__``: env
    ``LOOSELEAF_CHECKPOINT_SESSION_DIR`` (same env the host ArenaOwnerActor
    reads, so both agree on layout/tracker paths), default
    ``/dev/shm/looseleaf_ckpt``.

    GPU-specific methods (pinned arenas, cudaHostRegister, etc.) go
    unused on CPU worker — we only need ``shm_dir`` and the OOB
    save/load helpers.
    """
    global _cpu_var_store
    if _cpu_var_store is None:
        from looseleaf_backend.checkpoint import VariableStore
        _cpu_var_store = VariableStore()
    return _cpu_var_store


class MinImportModel(BaseModel):
    module: str
    definition: str
    imported_symbol: Optional[str] = None
    import_level: Optional[int] = None


class CompleteRequestModel(BaseModel):
    session_id: str
    code: str
    cursor_pos: int
    detail_level: int = 0


class RunRequestModel(BaseModel):
    session_id: str
    code: str
    refs: list[str] = []
    defs: list[str] = []
    min_imports: list[MinImportModel] = []
    cell_id: Optional[str] = None


@dataclass
class SessionShell:
    """Per-session executor + its namespace (the checkpoint dict)."""

    executor: Any  # jupyter_exec.Executor
    lock: asyncio.Lock

    @property
    def globals(self) -> dict[str, Any]:
        return self.executor.user_ns


class KernelRegistry:
    def __init__(self) -> None:
        self._kernels: dict[str, SessionShell] = {}
        self._lock = asyncio.Lock()

    async def get(self, session_id: str) -> SessionShell:
        async with self._lock:
            existing = self._kernels.get(session_id)
            if existing is not None:
                return existing
            session = _create_kernel(session_id=session_id)
            self._kernels[session_id] = session
            return session




_KERNELS = KernelRegistry()
# session_id → Sink of the in-flight /run (set by the endpoint, read by execute_cell)
_CURRENT_SINK: dict[str, jupyter_exec.Sink] = {}

# Global shared memory arena (initialized on startup if async commit enabled)


def _create_kernel(session_id: str) -> SessionShell:
    """One executor per session; its user_ns is the checkpoint namespace."""
    executor = jupyter_exec.make_executor()
    executor.user_ns.setdefault("__ll_session__", session_id)
    return SessionShell(executor=executor, lock=asyncio.Lock())

def _filter_deps_for_imports(
    refs: list[str],
    defs: list[str],
    min_imports: list[MinImportModel],
) -> tuple[list[str], list[str]]:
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
    min_imports: list[MinImportModel],
) -> None:
    if not min_imports:
        return
    missing: list[str] = []
    for entry in min_imports:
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
                    normalized_symbol = normalized_symbol[len(module_prefix) :]
            module_obj = importlib.import_module(module)
            if normalized_symbol:
                # Try getattr first; fall back to importlib for subpackages
                # (e.g., `from torchvision.transforms import v2` where v2 is
                # a subpackage that getattr can't resolve).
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
        except Exception:
            LOGGER.exception(
                "CPU worker import failed: module=%s definition=%s symbol=%s",
                module,
                definition,
                imported_symbol,
            )
            missing.append(definition)
    if missing:
        LOGGER.warning(
            "CPU worker could not pre-import: %s (cell will retry naturally)",
            ", ".join(missing),
        )


async def execute_cell(
    *,
    session_id: str,
    code: str,
    refs: list[str],
    defs: list[str],
    min_imports: list[MinImportModel],
    cell_id: Optional[str] = None,
) -> tuple[jupyter_exec.RunOutcome, Optional[dict[str, Any]]]:
    """Execute a cell; events stream to the session's sink. Returns
    (outcome, eval_stats) — eval_stats is None if eval mode is disabled.
    """
    global _FIRST_CELL_EXECUTED

    _get_kernel_t0 = time.perf_counter()
    session = await _KERNELS.get(session_id)
    _get_kernel_ms = (time.perf_counter() - _get_kernel_t0) * 1000
    print(f"[PHASE] get_kernel={_get_kernel_ms:.0f}ms", flush=True)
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
            # Record cold start for first cell
            if not _FIRST_CELL_EXECUTED:
                eval_stats.cold_start_ms = (time.time() - _CONTAINER_START_TIME) * 1000
                _FIRST_CELL_EXECUTED = True

        runtime = get_runtime()
        session_key = runtime.session_key_for_id(session_id)
        globals_dict = session.globals

        # === IMPORT PHASE ===
        # Pool is already mounted at worker startup (see _on_startup);
        # min_imports here only drives the per-session globals binding
        # via load_imports + _ensure_min_imports.
        import_start = time.perf_counter()
        import_stats = ImportStats()

        runtime.load_imports(
            session_key=session_key,
            min_imports=min_imports,
            globals_dict=globals_dict,
            force=True,
        )
        _ensure_min_imports(
            globals_dict=globals_dict,
            min_imports=min_imports,
        )

        if eval_stats:
            import_stats.packages = [m.module for m in min_imports if m.module]
            import_stats.total_ms = (time.perf_counter() - import_start) * 1000
            eval_stats.import_stats = import_stats
            # TODO: full_import_packages would need notebook-level info

        filtered_refs, filtered_defs = _filter_deps_for_imports(
            refs, defs, min_imports
        )

        _import_ms = (time.perf_counter() - import_start) * 1000
        print(f"[PHASE] import={_import_ms:.0f}ms", flush=True)

        # === FETCH PHASE ===
        # Semantic-unit restore only. There is no per-variable fallback:
        # a ref with no unit in the manifest was never saved (its
        # definer has not executed — docs/design/03 §2), so the cell
        # simply runs without it, exactly like Jupyter would (NameError
        # if it is really used). A ref that *has* a unit but cannot be
        # restored here is a hard, explicit failure (04 §1.4).
        fetch_start = time.perf_counter()
        fetch_stats = FetchStats()
        _su_manifest = None  # semantic unit manifest (if available)
        _su_restored = False
        _su_result = None
        _restored_names: list[str] = []
        _absent = [r for r in filtered_refs if r not in globals_dict]
        _present = [r for r in filtered_refs if r in globals_dict]
        # Present-but-stale: a ref rebound on another worker (fresh uid).
        _stale_present: list[str] = []
        if _present:
            try:
                from looseleaf_backend.manifest import PersistenceManifest as _PM
                _rc = getattr(runtime, '_state_store', None)
                _rr = getattr(_rc, '_redis', None) if _rc else None
                _m_stale = _PM.load_redis(_rr, session_id) if _rr is not None else None
                _stale_present = _stale_present_refs(session_id, _present, _m_stale)
            except Exception:
                _stale_present = []
        missing_refs = _absent + _stale_present
        if missing_refs:
            try:
                from looseleaf_backend.manifest import (
                    PersistenceManifest,
                    StateNotPersistedError,
                )
                _redis_client = getattr(runtime, '_state_store', None)
                _redis_raw = getattr(_redis_client, '_redis', None) if _redis_client else None
                if _redis_raw is not None:
                    _su_manifest = PersistenceManifest.load_redis(_redis_raw, session_id)
                # FETCH-side absence check (docs/design/06 §5): a missing
                # ref recorded as absent was defined but never persisted —
                # fail here with the save-time reason, not a NameError at
                # exec. Warm refs in globals are not checked (the defining
                # worker keeps its live object working).
                if _su_manifest is not None:
                    _absent_map = getattr(_su_manifest, "absent", None) or {}
                    _absent_hits = [
                        r for r in missing_refs
                        if r not in globals_dict and r in _absent_map
                    ]
                    if _absent_hits:
                        _details = "; ".join(
                            f"`{r}`: {_absent_map[r]}" for r in _absent_hits
                        )
                        raise StateNotPersistedError(
                            f"state for {_absent_hits} was never persisted "
                            f"— {_details}. The defining cell reported this "
                            f"(UnpicklableState); recreate the value, or "
                            f"run this cell on the worker that holds it."
                        )
                if (_su_manifest is not None
                        and _su_manifest.encoding_kind == "semantic_unit"
                        and _su_manifest.units):
                    _su_refs = [r for r in missing_refs if _su_manifest.unit_of(r) is not None]
                    if _su_refs:
                        from looseleaf_backend.checkpoint import (
                            attach_pool_for_worker,
                            restore_semantic_units,
                        )
                        _obj_store = getattr(runtime, '_object_store', None)
                        # Phase 3: CPU worker now has a real shm_dir on the
                        # CPU host's filesystem, and passes self_host_id so
                        # ``restore_semantic_units``'s per-unit prefetch
                        # fires for foreign-host OOB ranges. Pre-Phase-3
                        # behaviour (shm_dir="", skip OOB) is preserved when
                        # LOOSELEAF_HOST_ID is unset.
                        _cpu_store = _get_cpu_var_store()
                        _cpu_self = _cpu_self_host_id()
                        # ARENA_POOL_DESIGN Phase 3: lazy worker-side attach
                        # to the host pool. Mirrors gpu_worker.py. Without
                        # this, OOB-backed units (pandas DataFrames / large
                        # numpy arrays) raise "oob restore failed;
                        # pool_on_restore=False" — the save side does the
                        # symmetric attach below (see _attach_pool_cpu in
                        # the SAVE block).
                        attach_pool_for_worker(_cpu_store)
                        _su_result = restore_semantic_units(
                            _su_manifest,
                            min_vars=set(_su_refs),
                            var_store=_cpu_store,
                            shm_dir=_cpu_store.shm_dir(session_id),
                            object_store=_obj_store,
                            session_key=session_key,
                            self_host_id=_cpu_self,
                        )
                        globals_dict.update(_su_result.globals_dict)
                        _su_restored = True
                        _restored_names = list(_su_result.globals_dict)
                        _r2u = getattr(_su_manifest, "root_to_unit", {})
                        _record_unit_ids(session_id, {
                            _v: _r2u[_v] for _v in _su_result.globals_dict
                            if _v in _r2u
                        })
            except StateNotPersistedError:
                raise
            except Exception as exc:
                # Explicit, not silent (docs/design/04 §1.4): the old
                # behavior fell back to a legacy per-variable path and
                # left globals quietly incomplete, surfacing as a
                # NameError far downstream (the A3/A5 cascade). A CPU
                # worker that cannot restore this cell's state —
                # typically because a ref is GPU-backed — fails the cell
                # here with the reason.
                raise RestoreFailed(
                    f"CPU worker could not restore state for refs "
                    f"{sorted(missing_refs)}: {exc}. If a ref holds GPU-"
                    f"backed state, this cell must run on a GPU worker."
                ) from exc

        if eval_stats:
            fetch_stats.vars = _restored_names
            fetch_stats.total_ms = (time.perf_counter() - fetch_start) * 1000
            eval_stats.fetch_stats = fetch_stats
            eval_stats.full_fetch_vars = filtered_refs  # What we would fetch without optimization

            # Collect size stats in bloat mode
            if is_bloat_mode():
                for var in _restored_names:
                    if var in globals_dict:
                        size = get_object_size(globals_dict[var])
                        fetch_stats.per_var_bytes[var] = size
                        fetch_stats.total_bytes += size

        _fetch_ms = (time.perf_counter() - fetch_start) * 1000
        print(f"[PHASE] fetch={_fetch_ms:.0f}ms", flush=True)

        # === EXECUTION PHASE ===
        exec_start = time.perf_counter()

        # Run the executor in a thread so the event loop keeps streaming
        # events (session.lock is held; no concurrent access).
        _sink = _CURRENT_SINK.get(session_id) or jupyter_exec.Sink()
        _outcome = await asyncio.to_thread(session.executor.run, code, _sink)
        cell_failed = not _outcome.ok

        _exec_ms = (time.perf_counter() - exec_start) * 1000
        print(f"[PHASE] exec={_exec_ms:.0f}ms", flush=True)
        if eval_stats:
            eval_stats.exec_ms = _exec_ms
            # Skip GPU check in CPU worker — no GPU available,
            # and torch.cuda.is_available() takes ~2s on first call.

        # === SAVE PHASE ===
        save_start = time.perf_counter()
        save_stats = SaveStats()

        all_to_commit = list(set(filtered_defs) | set(filtered_refs))
        vars_committed: list[str] = []

        _cpu_su_saved = False
        try:
            _s1 = time.perf_counter()
            from looseleaf_backend.manifest import PersistenceManifest
            from looseleaf_backend.unit_graph import save_semantic_units as _save_su
            _s2 = time.perf_counter()

            _redis_client = getattr(runtime, '_state_store', None)
            _redis_raw = getattr(_redis_client, '_redis', None) if _redis_client else None

            if _redis_raw is not None:
                if _su_manifest is None:
                    _su_manifest = PersistenceManifest.load_redis(_redis_raw, session_id)
                if _su_manifest is None:
                    _su_manifest = PersistenceManifest.empty()

                _obj_store = getattr(runtime, '_object_store', None)
                _s3 = time.perf_counter()

                _su_v2_kwargs: dict = {}
                if _su_restored and _su_result is not None:
                    # Identity carry-over lives in the worker-local segment
                    # registry (docs/design/08 §3.1); only FU-B flags remain.
                    if getattr(_su_result, 'restore_failed_uids', None):
                        _su_v2_kwargs['restore_failed_uids'] = (
                            _su_result.restore_failed_uids
                        )

                import sys as _sys
                _sys.__stdout__.write(f"[SAVE-DETAIL] import={((_s2-_s1)*1000):.0f}ms redis_load={((_s3-_s2)*1000):.0f}ms\n")
                _sys.__stdout__.flush()

                _s4 = time.perf_counter()
                # Phase 3: CPU-side save now writes OOB buffers to local
                # ``oob_arena.bin`` tagged with this host's id. Downstream
                # readers (GPU or CPU worker on any host) pull the ranges
                # they dereference via the lazy OOB path.
                _cpu_store = _get_cpu_var_store()
                _cpu_self = _cpu_self_host_id() or "local"
                _su_save_result = _save_su(
                    globals_dict=globals_dict,
                    defs=filtered_defs,
                    refs=filtered_refs,
                    manifest=_su_manifest,
                    shm_dir=_cpu_store.shm_dir(session_id),
                    object_store=_obj_store,
                    session_key=session_key,
                    host_id=_cpu_self,
                    **_su_v2_kwargs,
                )
                _s5 = time.perf_counter()

                if _su_save_result is not None:
                    # ARENA_POOL_DESIGN Phase 5: CPU OOB write always
                    # goes through the host pool (per-unit pool slice).
                    # Attach only when there is something to write —
                    # mirrors the GPU worker's ``_pool_save`` gate; a
                    # pure-Python cell has no OOB bytes and must not
                    # depend on the pool at all.
                    if _su_save_result.shared_state.deferred_oob:
                        from looseleaf_backend.checkpoint import (
                            attach_pool_for_worker as _attach_pool_cpu,
                        )
                        if not _attach_pool_cpu(_cpu_store):
                            raise RuntimeError(
                                "arena pool attach failed during CPU OOB "
                                "save; check LOOSELEAF_ARENA_POOL_PATH / "
                                "LOOSELEAF_ARENA_POOL_SIZE_GIB and that the "
                                "pool file exists"
                            )
                        from looseleaf_backend.arena_actor import (
                            get_arena_actor as _get_actor_cpu,
                        )
                        from looseleaf_backend.checkpoint import (
                            flush_external_arenas_pool as _flush_pool_cpu,
                        )
                        _actor_cpu = _get_actor_cpu(_cpu_self)
                        # Phase 4: pass redis_client (bound earlier in
                        # this scope as ``_redis_raw``) so OOB save can
                        # HSET pool_owner overlay for cross-host pull.
                        _flush_pool_cpu(
                            session_id, _cpu_store,
                            _su_save_result.shared_state,
                            _su_save_result.saved_units, _su_manifest,
                            _actor_cpu, _cpu_self,
                            redis_client=_redis_raw,
                        )
                    # Persist the monotonic OOB buf_idx counter (Fix 3).
                    _su_manifest.next_oob_idx = (
                        _su_save_result.shared_state.next_oob_idx
                    )
                    _su_manifest.save_redis(_redis_raw, session_id)
                    # 16·A1: previous-generation blobs are released only
                    # after the manifest is durably in Redis.
                    from looseleaf_backend.unit_graph import (
                        release_stale_blobs as _release_stale_blobs,
                    )
                    _release_stale_blobs(
                        _su_save_result,
                        object_store=_obj_store,
                        session_key=session_key,
                    )
                    _cpu_su_saved = True
                    vars_committed = [n for n in all_to_commit if n in globals_dict]
                    for _su_uid, _su_entry in _su_save_result.saved_units.items():
                        _record_unit_ids(session_id, {
                            _rn: _su_uid for _rn in _su_entry.root_names
                        })
                    # Not-persisted names (docs/design/06 §5): stderr
                    # warning in the defining cell + done.not_persisted.
                    if _su_save_result.not_persisted:
                        _np = dict(_su_save_result.not_persisted)
                        _LAST_NOT_PERSISTED[session_id] = _np
                        _sink.stream(
                            "stderr", jupyter_exec.not_persisted_message(_np)
                        )
                _s6 = time.perf_counter()
                _sys.__stdout__.write(f"[SAVE-DETAIL] save_su={(_s5-_s4)*1000:.0f}ms manifest_save={(_s6-_s5)*1000:.0f}ms\n")
                _sys.__stdout__.flush()
        except Exception as _save_exc:
            # Explicit, not silent (docs/design/06 §3.1): ``done`` means
            # the state is durable. A failed save is reported on the
            # stream as an error and flips the cell's status — the
            # outputs have already streamed, nothing is lost, and the
            # failure surfaces where it happened instead of as a
            # NameError on the next worker.
            LOGGER.error("CPU semantic unit save failed", exc_info=True)
            _msg = f"state save failed after execution: {type(_save_exc).__name__}: {_save_exc}"
            _sink.error("StateSaveFailed", _msg, [_msg])
            _outcome = jupyter_exec.RunOutcome(
                ok=False,
                execution_count=_outcome.execution_count,
                ename="StateSaveFailed",
                evalue=_msg,
            )

        _save_ms = (time.perf_counter() - save_start) * 1000
        print(f"[PHASE] save={_save_ms:.0f}ms", flush=True)

        if eval_stats:
            save_stats.vars = vars_committed
            save_stats.total_ms = (time.perf_counter() - save_start) * 1000
            eval_stats.save_stats = save_stats
            eval_stats.full_save_vars = all_to_commit

            # Record total e2e time
            eval_stats.e2e_ms = (time.perf_counter() - e2e_start) * 1000

            # Record stats
            get_collector().record(eval_stats)

        _total_ms = (time.perf_counter() - e2e_start) * 1000
        print(f"[PHASE] e2e={_total_ms:.0f}ms", flush=True)
        return _outcome, eval_stats.to_dict() if eval_stats else None


def create_app() -> Any:
    try:
        from fastapi import FastAPI
    except ImportError as exc:
        raise RuntimeError(
            "fastapi and pydantic are required to run the CPU worker"
        ) from exc

    app = FastAPI()

    def _publish_ready() -> None:
        name = os.getenv("LOOSELEAF_CPU_CONTAINER_NAME")
        if not name:
            return
        try:
            import redis
        except Exception:
            return
        from looseleaf_backend._redis import client_from_env

        client = client_from_env()
        prefix = "looseleaf:cpu"  # code constant (09-config-contract 1.3)
        # Cross-machine: keys are host-scoped so wait_for_container_ready on
        # this host's CPU pool sees our signal.
        host_id = os.environ.get("LOOSELEAF_HOST_ID", "").strip()
        if not host_id:
            LOGGER.error(
                "CPU worker missing LOOSELEAF_HOST_ID; "
                "ready signal not published"
            )
            return
        scope = f"{prefix}:host:{host_id}"
        signal_key = f"{scope}:container:{name}:ready"
        flag_key = f"{scope}:container:{name}:ready_flag"
        _client_handed_off = False
        try:
            # Signal TTL (for cleanup if no one consumes)
            signal_ttl_raw = os.getenv("LOOSELEAF_CPU_READY_TTL_SECONDS", "60")
            signal_ttl = int(signal_ttl_raw)
            # Liveness lease (Batch 2 Phase A): flag carries a TTL, a
            # daemon thread renews it while this container lives. The
            # CPU worker being session-persistent doesn't change this —
            # the lease outlives idle periods for as long as the process
            # does; only an unclean death lets it expire, after which
            # the pool's cleanup path reclaims the port lease + session
            # mapping. See _liveness.py.
            global _LIVENESS_LEASE
            from looseleaf_backend._liveness import LivenessLease
            _LIVENESS_LEASE = LivenessLease(client, flag_key)
            _LIVENESS_LEASE.start()
            _client_handed_off = True   # lease owns the client now
            # Push signal to wake up any waiters
            client.rpush(signal_key, "ready")
            if signal_ttl > 0:
                client.expire(signal_key, signal_ttl)
            LOGGER.info("CPU worker ready signaled: %s", name)
        except Exception:
            LOGGER.exception("CPU worker failed to publish ready signal")
        finally:
            if not _client_handed_off:
                try:
                    client.close()
                except Exception:
                    pass

    @app.on_event("startup")
    async def _on_startup() -> None:
        # Mount the shared package pool before any cell execution.
        # Mirrors gpu_worker.py worker bootstrap so the CPU worker's
        # available packages are base ∪ pool (e.g. datasets, peft,
        # langchain — installed in the pool, not in the base container).
        try:
            from looseleaf_backend.package_layer import (
                mount_package_pool,
            )
            mount_package_pool()
        except Exception:
            LOGGER.exception("Package pool mount failed at CPU worker startup")

        await asyncio.to_thread(_publish_ready)

    @app.post("/run")
    async def run_cell(body: RunRequestModel):
        """Execute a cell, streaming the Jupyter-facing SSE contract.

        The executor runs in a thread; its Sink forwards each event to a
        queue that this generator drains, so output streams while the cell
        is still executing. Contract: see looseleaf_backend.jupyter_exec.
        """
        from starlette.responses import StreamingResponse
        import queue as _queue_mod

        session = await _KERNELS.get(body.session_id)
        _q: _queue_mod.Queue = _queue_mod.Queue()
        sink = jupyter_exec.Sink(emit=lambda kind, data: _q.put((kind, data)))
        _CURRENT_SINK[body.session_id] = sink

        async def event_stream():
            yield jupyter_exec.sse_line("status", {"state": "busy"})
            outcome = None
            try:
                exec_task = asyncio.create_task(execute_cell(
                    session_id=body.session_id,
                    code=body.code,
                    refs=body.refs,
                    defs=body.defs,
                    min_imports=body.min_imports,
                    cell_id=body.cell_id,
                ))
                while not exec_task.done():
                    drained = False
                    while True:
                        try:
                            kind, data = _q.get_nowait()
                        except _queue_mod.Empty:
                            break
                        yield jupyter_exec.sse_line(kind, data)
                        drained = True
                    if not drained:
                        await asyncio.sleep(0.01)
                while True:
                    try:
                        kind, data = _q.get_nowait()
                    except _queue_mod.Empty:
                        break
                    yield jupyter_exec.sse_line(kind, data)
                try:
                    outcome, eval_stats = exec_task.result()
                except Exception as exc:  # worker-side failure outside user code
                    yield jupyter_exec.sse_line("error", {
                        "ename": type(exc).__name__, "evalue": str(exc),
                        "traceback": [f"{type(exc).__name__}: {exc}"],
                    })
                    yield jupyter_exec.sse_line("done", {"status": "error"})
                    return
                done: dict[str, Any] = {
                    "status": "ok" if outcome.ok else "error",
                    "execution_count": outcome.execution_count,
                }
                if eval_stats is not None:
                    done["eval_stats"] = eval_stats
                _np_done = _LAST_NOT_PERSISTED.pop(body.session_id, None)
                if _np_done:
                    done["not_persisted"] = _np_done
                yield jupyter_exec.sse_line("done", done)
            finally:
                _CURRENT_SINK.pop(body.session_id, None)

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"ok": True}

    @app.post("/complete")
    async def complete(body: CompleteRequestModel) -> dict[str, Any]:
        """Namespace-aware completion via the session's IPython shell."""
        session = await _KERNELS.get(body.session_id)
        ex = session.executor
        if not hasattr(ex, "complete"):
            return {"matches": [], "cursor_start": body.cursor_pos,
                    "cursor_end": body.cursor_pos}
        async with session.lock:
            matches, start, end = await asyncio.to_thread(
                ex.complete, body.code, body.cursor_pos)
        return {"matches": list(matches), "cursor_start": start, "cursor_end": end}

    @app.post("/inspect")
    async def inspect(body: CompleteRequestModel) -> dict[str, Any]:
        """Docstring/type inspection (hover) via the session's shell."""
        session = await _KERNELS.get(body.session_id)
        ex = session.executor
        if not hasattr(ex, "inspect"):
            return {"found": False, "data": {}}
        async with session.lock:
            data = await asyncio.to_thread(
                ex.inspect, body.code, body.cursor_pos, body.detail_level)
        return {"found": bool(data), "data": data or {}}

    @app.post("/warmup")
    async def warmup(session_id: str) -> dict[str, Any]:
        """Pre-create kernel and warm up execution pipeline."""
        import time
        t0 = time.perf_counter()
        session = await _KERNELS.get(session_id)

        # Pre-import heavy modules + init Ray so first cell doesn't pay
        import sys as _sys
        _real_stdout = _sys.__stdout__
        try:
            from looseleaf_backend.manifest import PersistenceManifest  # noqa: F401
            from looseleaf_backend.unit_graph import save_semantic_units  # noqa: F401
            runtime = get_runtime()
            obj_store = getattr(runtime, '_object_store', None)
            if obj_store is not None:
                obj_store._ensure_initialized()
            _real_stdout.write("[WARMUP] imports + Ray init OK\n")
            _real_stdout.flush()
        except Exception as e:
            _real_stdout.write(f"[WARMUP] init failed: {e}\n")
            _real_stdout.flush()

        elapsed = (time.perf_counter() - t0) * 1000
        LOGGER.info("Kernel warmup: session=%s elapsed=%.0fms", session_id, elapsed)
        return {"ok": True, "elapsed_ms": elapsed}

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

    return app


app = create_app()
