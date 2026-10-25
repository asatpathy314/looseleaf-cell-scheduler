# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""GPU Checkpoint: pickle-based full-globals serialization to SHM.

Uses cloudpickle's persistent_id to externalize CUDA storages and large
numpy arrays to /dev/shm, keeping the structure blob lightweight (~100KB).
Incremental dirty tracking for CUDA data via GPU-computed int64 fingerprints.

Design: docs/design/06-backend-storage.md and 08-identity-and-the-pickler.md.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import dataclasses
import sys
import time as _time_mod
import types
import io
import json
import mmap
import os
import pickle
import shutil
import struct
import weakref
from dataclasses import dataclass
from typing import Any

from looseleaf_backend.manifest import ObjRef

try:
    import cloudpickle
except ModuleNotFoundError:
    from ray import cloudpickle  # bundled with Ray

import numpy as np
import torch

import logging
from looseleaf_backend._log import dlog

LOGGER = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 1. Constants & Types
# ---------------------------------------------------------------------------

EXTERNALIZE_THRESHOLD = 1 * 1024 * 1024  # 1 MB — numpy arrays above this go to SHM


def _device_index(device_tag: str) -> int:
    """Extract CUDA device index from a device tag string.

    ``"cuda:0"`` → 0, ``"cuda:1"`` → 1, ``"gpu"`` → 0 (legacy),
    ``"cpu"`` → -1.
    """
    if device_tag.startswith("cuda:"):
        return int(device_tag.split(":")[1])
    if device_tag == "gpu":
        return 0  # legacy single-GPU tag
    return -1  # cpu


def _is_gpu_device(device_tag: str) -> bool:
    """Return True for ``"cuda:N"`` or legacy ``"gpu"``."""
    return device_tag.startswith("cuda:") or device_tag == "gpu"


def _sync_all_devices() -> None:
    """Synchronize all visible CUDA devices."""
    for i in range(torch.cuda.device_count()):
        torch.cuda.synchronize(device=i)

# Types that are never picklable — always skip via persistent_id
_UNPICKLABLE_TYPES_BASE = (
    type(iter([])),            # list_iterator
    type((x for x in [])),     # generator
    memoryview,
    weakref.ref,               # weakrefs (e.g. RemovableHandle internals)
)
try:
    _UNPICKLABLE_TYPES: tuple[type, ...] = _UNPICKLABLE_TYPES_BASE + (
        torch.cuda.Stream,
        torch.cuda.Event,
    )
except (AttributeError, RuntimeError):
    _UNPICKLABLE_TYPES = _UNPICKLABLE_TYPES_BASE

# Dtype string (``str(torch.dtype)`` == "torch.<name>") → torch.dtype, for
# TypedStorage reconstruction. Built dynamically from the running torch so it
# covers every dtype this build knows — float8 / complex32 / uint16-64 /
# quantized / future additions — instead of a hand-maintained subset that
# KeyError'd on the first unlisted dtype.
_DTYPE_MAP: dict[str, "torch.dtype"] = {}
for _dt_name in dir(torch):
    try:
        _dt_obj = getattr(torch, _dt_name)
    except Exception:
        continue
    if isinstance(_dt_obj, torch.dtype):
        _DTYPE_MAP[f"torch.{_dt_name}"] = _dt_obj
del _dt_name, _dt_obj


def _dtype_from_str(dtype_str: str) -> "torch.dtype":
    """Resolve a stored dtype string, failing with a clear restore-time error
    rather than a bare KeyError deep in ``persistent_load``."""
    dt = _DTYPE_MAP.get(dtype_str)
    if dt is None:
        raise pickle.UnpicklingError(
            f"unknown tensor dtype {dtype_str!r} during restore — not a "
            "torch.dtype known to this torch build"
        )
    return dt


@dataclass
class StorageEntry:
    """One physical memory allocation. The checkpoint unit."""
    storage: torch.UntypedStorage
    nbytes: int


@dataclass
class SharedPicklerState:
    """State shared across per-variable picklers for SID deduplication.

    When pickling each variable separately, every pickler gets its own
    pickle memo (for Python object dedup within one variable), but all
    picklers share this state so that GPU Storage deduplication works
    across variables via persistent_id + SID map.
    """
    prev_key_to_sid: dict[str, int]
    next_sid: int = 0
    # key = (data_ptr, device_index) for multi-GPU dedup
    ptr_to_sid: dict[tuple[int, int], int] = dataclasses.field(default_factory=dict)
    # key = (data_ptr, device_index)
    storages: dict[tuple[int, int], StorageEntry] = dataclasses.field(default_factory=dict)
    key_to_sid: dict[str, int] = dataclasses.field(default_factory=dict)
    sid_devices: dict[int, str] = dataclasses.field(default_factory=dict)
    # Session-wide monotonic counter for OOB buffer indices. Hydrated
    # from ``manifest.next_oob_idx`` at the start of each save so buf_idx
    # never collides with values used in prior saves (see Fix 3 for
    # remote-host tracker cache validity).
    next_oob_idx: int = 0
    # Out-of-band (PEP 574) pickle buffers captured via buffer_callback.
    # Each entry is ``(buf_idx, PickleBuffer)`` where ``buf_idx`` is a
    # session-globally-unique monotonic id assigned at capture time.
    # Flushed to oob_arena.bin at the end of save.
    deferred_oob: list = dataclasses.field(default_factory=list)
    gpu_keys: set = dataclasses.field(default_factory=set)
    shm_cpu_keys: set = dataclasses.field(default_factory=set)
    # Checkpoint metrics populated by the active save path.
    save_ms: float = 0.0
    save_bytes: int = 0
    dirty_sids_written: int = 0
    dirty_sids_skipped: int = 0


# ---------------------------------------------------------------------------
# 2. CheckpointPickler
# ---------------------------------------------------------------------------

class CheckpointPickler(cloudpickle.CloudPickler):
    """Pickle all globals, externalizing tensor storages and large numpy to SHM.

    Uses cloudpickle for closure/lambda support in notebooks.
    Intercepts at Storage level (not Tensor) so pickle's memo preserves
    tensor object identity (weight tying, optimizer<->model sharing).

    Classification output (read after pickle):
      gpu_keys:     root keys transitively containing CUDA tensors
      shm_cpu_keys: root keys transitively containing large numpy

    When *shared_state* is provided (per-variable pickle mode), the pickler
    uses the shared SID map for GPU Storage deduplication across variables.
    Each pickler still has its own pickle memo (Python object dedup within
    a single variable).
    """

    def __init__(
        self,
        file: io.BytesIO,
        shm_dir: str,
        *,
        prev_key_to_sid: dict[str, int] | None = None,
        shared_state: SharedPicklerState | None = None,
    ):
        self._shm_dir = shm_dir

        # Shared state must be assigned BEFORE super().__init__, because we
        # pass a bound-method buffer_callback that touches shared.deferred_oob.
        if shared_state is not None:
            # Per-variable mode: use shared SID state
            self._shared = shared_state
        else:
            # Monolithic mode: create private state
            prev = prev_key_to_sid or {}
            self._shared = SharedPicklerState(
                prev_key_to_sid=prev,
                next_sid=max(prev.values(), default=-1) + 1,
            )

        # Track this pickler's starting buf_idx in the session-wide
        # monotonic counter. After dump(), get_oob_range() returns
        # (start_idx, end_idx) for this unit — both absolute session idxs.
        self._unit_oob_start: int = self._shared.next_oob_idx

        # pickle protocol 5: buffer_callback receives every PickleBuffer.
        # Returning False sends it out-of-band (bytes do not go into the blob).
        super().__init__(file, buffer_callback=self._oob_cb)

        # Root key tracking (set by caller or _pickle_dict_with_tracking)
        self._current_root_key: str | None = None

        # Per-pickler SID tracking: every SID emitted by persistent_id
        # (both new assignments AND cache hits from ptr_to_sid).
        # Used to build group_sids mapping for arena GC and selective DMA.
        self._encountered_sids: set[int] = set()

    # -- PEP 574 buffer_callback hook --

    def _oob_cb(self, pb: pickle.PickleBuffer) -> bool:
        """Capture every PickleBuffer into the shared deferred queue.

        Returns False so pickle routes the bytes out-of-band (inband blob
        only has a placeholder; actual bytes arrive via buffers= at load).

        Special case: when no ``shm_dir`` is configured (CPU worker with
        ray backend — the blob flows through ray.put() to a remote object
        store, and there is no local oob_arena.bin to externalize to) we
        return True so pickle inlines the bytes into the blob.  This keeps
        ray-backed units self-contained without splitting buffer bytes
        between the ray object and a local file.
        """
        if not self._shm_dir:
            return True   # inline into blob; no arena to externalize into
        idx = self._shared.next_oob_idx
        self._shared.next_oob_idx += 1
        self._shared.deferred_oob.append((idx, pb))
        return False

    def get_oob_range(self) -> tuple[int, int] | None:
        """Absolute buf_idx range this pickler emitted (half-open).

        Returns (start_idx, end_idx) such that every ``idx`` in
        ``range(start_idx, end_idx)`` is this unit's contribution to
        the session's OOB stream. None if no OOB buffers were emitted
        (e.g. shm_dir="" path, or unit had no PEP-574 buffers at all).
        """
        end = self._shared.next_oob_idx
        if end == self._unit_oob_start:
            return None
        return (self._unit_oob_start, end)

    # -- Convenience accessors delegating to shared state --

    @property
    def storages(self) -> dict[int, StorageEntry]:
        return self._shared.storages

    @property
    def key_to_sid(self) -> dict[str, int]:
        return self._shared.key_to_sid

    @property
    def sid_devices(self) -> dict[int, str]:
        return self._shared.sid_devices

    @property
    def gpu_keys(self) -> set[str]:
        return self._shared.gpu_keys

    @gpu_keys.setter
    def gpu_keys(self, value: set[str]) -> None:
        self._shared.gpu_keys = value

    @property
    def shm_cpu_keys(self) -> set[str]:
        return self._shared.shm_cpu_keys

    @shm_cpu_keys.setter
    def shm_cpu_keys(self, value: set[str]) -> None:
        self._shared.shm_cpu_keys = value

    @property
    def _ptr_to_sid(self) -> dict[tuple[int, int], int]:
        return self._shared.ptr_to_sid

    # -- reducer_override: inline strip of unpicklable nn.Module attrs --
    # Called by pickle AFTER persistent_id and memo check, BEFORE __reduce_ex__.
    # Strips instance-level forward (accelerate AMP wrapper) and local-closure
    # hooks in-flight, so a single dump pass succeeds without a wasted retry.
    #
    # IMPORTANT: delegate to super() (cloudpickle) instead of returning
    # NotImplemented.  NotImplemented skips cloudpickle's dispatch entirely,
    # falling back to standard pickle which can't handle types.MethodType,
    # local closures, etc.  super().reducer_override() preserves cloudpickle's
    # full capability.

    def reducer_override(self, obj: object) -> object:
        if isinstance(obj, torch.nn.Module):
            # Strip the module's process-attached pieces from a COPY of its
            # pickle state — never from the live object. The old in-place
            # ``del obj.__dict__[...]`` meant the first save mutated the
            # model the user is still running: accelerate's AMP forward
            # wrapper gone (silently no autocast from the next cell on),
            # offload hooks gone (device-mismatch on the next forward),
            # user closure hooks gone. Same blob as before; live object
            # untouched. What is stripped (unchanged policy):
            #   1. instance-level ``forward`` (accelerate/torch.compile)
            #   2. ``_hf_hook`` (AlignDevicesHook: weakrefs + streams)
            #   3. runtime-closure hook entries (``<locals>`` functions —
            #      library-generated wrappers). Picklable hooks (callable
            #      objects e.g. spectral_norm, top-level user functions)
            #      still travel.
            rv = obj.__reduce_ex__(self.proto)
            if isinstance(rv, tuple) and len(rv) >= 3 and isinstance(rv[2], dict):
                state = rv[2]
                hook_attrs = ("_forward_hooks", "_forward_pre_hooks",
                              "_backward_hooks", "_backward_pre_hooks")

                def _is_runtime_closure(v: object) -> bool:
                    return (isinstance(v, types.FunctionType)
                            and "<locals>" in v.__qualname__)

                needs_strip = (
                    "forward" in state or "_hf_hook" in state
                    or any(
                        state.get(a) and any(
                            _is_runtime_closure(v) for v in state[a].values()
                        )
                        for a in hook_attrs
                    )
                )
                if needs_strip:
                    state = dict(state)
                    state.pop("forward", None)
                    state.pop("_hf_hook", None)
                    for a in hook_attrs:
                        hooks = state.get(a)
                        if hooks and any(_is_runtime_closure(v) for v in hooks.values()):
                            state[a] = type(hooks)(
                                (k, v) for k, v in hooks.items()
                                if not _is_runtime_closure(v)
                            )
                    rv = rv[:2] + (state,) + rv[3:]
            return rv
        return super().reducer_override(obj)

    # -- persistent_id: the core interception point --

    def persistent_id(self, obj: object) -> tuple | None:  # noqa: C901
        # -- TypedStorage (standard dtypes: float32/float16/bfloat16/...) --
        # Tensor.__reduce_ex__() returns TypedStorage for all common dtypes.
        # Must intercept BEFORE UntypedStorage (no inheritance relationship).
        if isinstance(obj, torch.storage.TypedStorage):
            storage = obj._untyped_storage
            nbytes = storage.nbytes()
            if nbytes > 0:
                device_tag = str(storage.device) if storage.device.type == "cuda" else "cpu"
                if _is_gpu_device(device_tag) and self._current_root_key:
                    self.gpu_keys.add(self._current_root_key)
                sid = self._assign_sid(storage, device_tag)
                self._encountered_sids.add(sid)
                dtype_str = str(obj.dtype)  # e.g. "torch.float32"
                return ("storage", sid, dtype_str)

        # -- UntypedStorage (newer dtypes: float8, bits, uint16/32/64) --
        if isinstance(obj, torch.UntypedStorage):
            if obj.nbytes() > 0:
                device_tag = str(obj.device) if obj.device.type == "cuda" else "cpu"
                if _is_gpu_device(device_tag) and self._current_root_key:
                    self.gpu_keys.add(self._current_root_key)
                sid = self._assign_sid(obj, device_tag)
                self._encountered_sids.add(sid)
                return ("storage", sid, None)  # no dtype wrapper

        # -- Known-unpicklable types -> skip --
        if isinstance(obj, _UNPICKLABLE_TYPES):
            return ("skip", type(obj).__qualname__)

        return None

    def _assign_sid(self, storage: torch.UntypedStorage, device_tag: str) -> int:
        """Assign a stable SID to a storage, deduplicating by (data_ptr, device_index)."""
        shared = self._shared
        sptr = storage.data_ptr()
        dev_idx = _device_index(device_tag)
        ptr_key = (sptr, dev_idx)
        if ptr_key not in shared.ptr_to_sid:
            nbytes = storage.nbytes()
            physical_key = f"{dev_idx}_{sptr}_{nbytes}"
            if physical_key in shared.prev_key_to_sid:
                sid = shared.prev_key_to_sid[physical_key]
            else:
                sid = shared.next_sid
                shared.next_sid += 1
            shared.ptr_to_sid[ptr_key] = sid
            shared.key_to_sid[physical_key] = sid
            shared.sid_devices[sid] = device_tag
            shared.storages[ptr_key] = StorageEntry(
                storage=storage, nbytes=nbytes,
            )
        return shared.ptr_to_sid[ptr_key]

# ---------------------------------------------------------------------------
# 3. CheckpointUnpickler
# ---------------------------------------------------------------------------

class CheckpointUnpickler(pickle.Unpickler):
    """Unpickle blob, rebuilding tensors from loaded storages.

    Storage objects returned by persistent_load are passed to tensor's
    __reduce__ rebuilder (_rebuild_tensor_v2), which creates the tensor
    on the correct device.  Weight tying is preserved by pickle memo.

    For TypedStorage stubs (dtype_str is not None), wraps the loaded
    UntypedStorage in a TypedStorage with the original dtype.

    (The pre-pool "arena offset mode" — zero-copy ``_ArenaRef`` tensors
    aliasing a session-wide arena mmap — was deleted with the flag-day
    switch to the host pool: pool slices are freed/reused by dlmalloc,
    so aliasing a mutable tensor into one is unsafe without a slice
    lease. Restore always DMAs into real storages; OOB PEP-574 buffers
    remain the zero-copy path.)
    """

    def __init__(
        self,
        file: io.BytesIO,
        loaded_storages: dict[int, torch.UntypedStorage],
        shm_dir: str,
        gpu_device: torch.device | str,
        *,
        oob_buffers: list | None = None,
    ):
        # pickle protocol 5: buffers= supplies the out-of-band PickleBuffer
        # views (memoryviews into oob_arena mmap) in the same order the pickler
        # emitted them during save.  None preserves pre-protocol-5 behavior.
        if oob_buffers is not None:
            super().__init__(file, buffers=iter(oob_buffers))
        else:
            super().__init__(file)
        self.loaded_storages = loaded_storages   # sid -> UntypedStorage
        self._shm_dir = shm_dir
        self.gpu_device = gpu_device
        # [count, ns] for find_class
        self._find_class_stats = [0, 0]
        # (module, name) pairs whose find_class took >10ms — surfaced to the
        # worker so it can ship them to the zygote tree as runtime-discovered
        # imports (find_class fires for pickled-class FQCNs the user never
        # declared, e.g., bitsandbytes.nn.modules.Linear4bit reachable via
        # a transformers 4bit-quantized model). >10ms gates out the common
        # already-imported stdlib classes.
        self._slow_classes: list[tuple[str, str]] = []

    def persistent_load(self, pid: tuple) -> object:
        tag = pid[0]

        if tag == "storage":
            _, sid, dtype_str = pid
            if sid in self.loaded_storages:
                untyped = self.loaded_storages[sid]
                if dtype_str is not None:
                    dtype = _dtype_from_str(dtype_str)
                    return torch.storage.TypedStorage(
                        wrap_storage=untyped, dtype=dtype, _internal=True
                    )
                return untyped
            raise pickle.UnpicklingError(
                f"Storage SID {sid} not in loaded_storages"
            )

        if tag == "skip":
            return None

        raise pickle.UnpicklingError(f"Unknown persistent_id tag: {tag}")

    def find_class(self, module: str, name: str) -> object:
        import time as _t
        _ts = _t.perf_counter_ns()
        out = super().find_class(module, name)
        elapsed_ns = _t.perf_counter_ns() - _ts
        s = self._find_class_stats
        s[0] += 1
        s[1] += elapsed_ns
        if elapsed_ns > 1_000_000:  # > 1ms: log it
            # L2 sub-step under [UNIT] (restore side) — surfaces the
            # specific slow ``find_class`` so you can attribute the
            # ``unpickle=Xms`` cost to a hot module / class.
            dlog(
                level=2, depth=3, tag="FIND-CLASS-SLOW",
                msg=f"{elapsed_ns/1e6:.1f}ms module={module!r} name={name!r}",
            )
        if elapsed_ns > 10_000_000:  # > 10ms: also collect for zygote feedback
            self._slow_classes.append((module, name))
        return out


# ---------------------------------------------------------------------------
# 5. ChunkedDirtyTracker
# ---------------------------------------------------------------------------

class ChunkedDirtyTracker:
    """Track dirty chunks via GPU-computed int64 fingerprints.

    Fingerprint is computed ON GPU.  Only dirty chunk indices are
    transferred to CPU.  int64 sum avoids float32 absorption.
    """

    CHUNK_BYTES = 2 * 1024 * 1024  # 2 MB

    def __init__(self) -> None:
        # Keyed by SID (stable across restores) so fingerprints survive
        # selective restore → save cycles where data_ptr changes but SID
        # stays the same.
        self._fingerprints: dict[int, torch.Tensor] = {}

    def _compute_fingerprint(self, entry: StorageEntry) -> torch.Tensor:
        """Compute int64 fingerprint per chunk. Kernel launched async."""
        gpu_raw = torch.empty(0, dtype=torch.uint8, device=entry.storage.device)
        gpu_raw.set_(entry.storage)

        n = entry.nbytes
        n_full = n // self.CHUNK_BYTES
        remainder = n % self.CHUNK_BYTES

        parts: list[torch.Tensor] = []
        if n_full > 0:
            full_bytes = n_full * self.CHUNK_BYTES
            gpu_i64 = gpu_raw[:full_bytes].view(torch.int64)
            elements_per_chunk = self.CHUNK_BYTES // 8
            parts.append(
                gpu_i64.view(n_full, elements_per_chunk).sum(dim=1)
            )
        if remainder > 0:
            tail = gpu_raw[n_full * self.CHUNK_BYTES:]
            if remainder % 8 == 0:
                parts.append(tail.view(torch.int64).sum().unsqueeze(0))
            else:
                parts.append(tail.to(torch.int64).sum().unsqueeze(0))
        return torch.cat(parts) if len(parts) > 1 else parts[0]

    def update_batch(
        self, items: list[tuple[int, StorageEntry]],
    ) -> dict[int, list[int] | None]:
        """Batch version: compute all fingerprints, single sync, bulk transfer.

        *items*: ``[(sid, entry), ...]``.  Keyed by SID so fingerprints
        persist across selective restore cycles (data_ptr changes but SID
        stays the same → fingerprint is reused → unchanged SIDs skip DMA).

        Returns ``{sid: dirty_indices_or_None}`` for each ``(sid, entry)``.
        All GPU kernels (sum, !=, nonzero) are launched async in phase 1-2,
        then a single synchronize() before phase 3 (.tolist()).
        """
        # Phase 1: launch all fingerprint sum kernels (async)
        new_fps: dict[int, torch.Tensor] = {}
        for sid, entry in items:
            new_fps[sid] = self._compute_fingerprint(entry)

        # Phase 2: launch all compare + nonzero kernels (async)
        new_sids: list[int] = []
        dirty_tensors: dict[int, torch.Tensor] = {}
        for sid, _entry in items:
            old_fp = self._fingerprints.get(sid)
            new_fp = new_fps[sid]
            if (old_fp is None or old_fp.shape != new_fp.shape
                    or old_fp.device != new_fp.device):
                new_sids.append(sid)
            else:
                # != and nonzero launched async on GPU
                dirty_tensors[sid] = (new_fp != old_fp).nonzero().squeeze(1)
            self._fingerprints[sid] = new_fp

        # Phase 3: sync all devices with pending work, then bulk CPU transfer
        if dirty_tensors:
            _sync_all_devices()

        result: dict[int, list[int] | None] = {}
        for sid in new_sids:
            result[sid] = None
        for sid, nz in dirty_tensors.items():
            result[sid] = nz.tolist()
        return result

    def prune(self, keep: set[int]) -> list[int]:
        """Remove fingerprints for freed storages. Returns stale SIDs."""
        stale = [k for k in self._fingerprints if k not in keep]
        for k in stale:
            del self._fingerprints[k]
        return stale

    def set_fingerprint(self, sid: int, fp_tensor: torch.Tensor) -> None:
        """Inject a pre-computed fingerprint (used by reload_fingerprints)."""
        self._fingerprints[sid] = fp_tensor

    def get_raw_fingerprints(self) -> dict[int, torch.Tensor]:
        """Return the raw SID -> fingerprint tensor map (for persistence)."""
        return self._fingerprints


# ---------------------------------------------------------------------------
# 5.4b  Fingerprint persistence (cross-worker incremental checkpoint)
# ---------------------------------------------------------------------------

# Redis HASH carrying per-SID int64 fingerprint baselines used by
# ChunkedDirtyTracker. ``HSET looseleaf:session:{sid}:fingerprints
# <sid_str> <packed_int64s>`` writes one field per SID; value is
# ``struct.pack(">Nq", *fp_list)`` — big-endian int64 array, ~30 bytes
# per chunk × ~30 chunks per SID = ~250 bytes/SID, ~75KB for a typical
# session (250 SIDs).
#
# Why Redis instead of /dev/shm/{sid}/fingerprints.json:
#   - Cross-host visibility for free (no need to bundle in the
#     migration transport — see Phase 4 ``pool_prepare_send_blobs``)
#   - Same lifecycle/cleanup model as the other Phase 4 session keys
#     (``pool_owner`` overlay, ``gpu_arena_last_home`` hint)
#   - No additional attack surface — manifest already lives in Redis,
#     whatever protects manifest protects fingerprints equally
FINGERPRINTS_KEY_FMT = "looseleaf:session:{sid}:fingerprints"
FINGERPRINTS_TTL_SECONDS = 7 * 24 * 3600   # match overlay / last_home


def save_fingerprints(
    session_id: str,
    tracker: ChunkedDirtyTracker,
    redis_client: Any,
) -> int:
    """Persist per-SID fingerprints to Redis for cross-worker reuse.

    After kill+re-fork (same host) OR cross-host migration, the new
    worker reloads fingerprints so the first save correctly detects
    unchanged storages instead of treating everything as dirty
    (which forces a full GPU→pool DMA rewrite).

    Value encoding: ``struct.pack(">Nq", *fp_list)`` — big-endian
    int64 array, ~2x more compact than JSON. One Redis HSET per SID,
    pipelined into a single round-trip.

    Returns the number of fingerprints written (0 when tracker is empty
    or ``redis_client`` is None).
    """
    if redis_client is None:
        return 0
    raw = tracker.get_raw_fingerprints()
    if not raw:
        return 0

    key = FINGERPRINTS_KEY_FMT.format(sid=session_id)
    try:
        pipe = redis_client.pipeline()
        for sid, fp_tensor in raw.items():
            fp_list = fp_tensor.cpu().tolist()
            n = len(fp_list)
            packed = struct.pack(f">{n}q", *fp_list)
            pipe.hset(key, str(sid), packed)
        pipe.expire(key, FINGERPRINTS_TTL_SECONDS)
        pipe.execute()
    except Exception:
        # Best-effort. Failure means next save loses dirty optimization
        # (full DMA fallback), but no data corruption.
        return 0
    return len(raw)


def reload_fingerprints(
    session_id: str,
    tracker: ChunkedDirtyTracker,
    restored_sid_to_storage: dict[int, torch.UntypedStorage],
    redis_client: Any,
) -> int:
    """Load persisted fingerprints from Redis into the tracker.

    Called after restore in the FETCH phase. SIDs are stable across
    restores (arena allocation is SID-keyed), so a fingerprint saved
    in epoch N is still valid in epoch N+1 as long as the underlying
    bytes weren't mutated.

    Filtered by ``restored_sid_to_storage`` — only loads fingerprints
    for SIDs that were actually restored to GPU on this worker. The
    Redis HASH may carry fingerprints for SIDs outside the closure
    (the source had them); those are silently dropped here.

    Returns the number of fingerprints successfully loaded.
    """
    if redis_client is None:
        return 0
    key = FINGERPRINTS_KEY_FMT.format(sid=session_id)
    try:
        raw = redis_client.hgetall(key)
    except Exception:
        return 0
    if not raw:
        return 0

    loaded = 0
    for sid_raw, packed_raw in raw.items():
        sid_str = (
            sid_raw.decode("utf-8") if isinstance(sid_raw, bytes)
            else str(sid_raw)
        )
        try:
            sid = int(sid_str)
        except ValueError:
            continue
        storage = restored_sid_to_storage.get(sid)
        if storage is None or storage.device.type != "cuda":
            continue
        packed = packed_raw if isinstance(packed_raw, bytes) else bytes(packed_raw)
        n = len(packed) // 8
        if n == 0 or len(packed) % 8 != 0:
            # Corrupt entry — skip rather than poison the tracker.
            continue
        fp_list = list(struct.unpack(f">{n}q", packed))
        fp_tensor = torch.tensor(
            fp_list, dtype=torch.int64, device=storage.device,
        )
        tracker.set_fingerprint(sid, fp_tensor)
        loaded += 1

    return loaded


def delete_session_fingerprints(
    session_id: str, redis_client: Any,
) -> None:
    """Drop the session's fingerprint HASH from Redis.

    Best-effort cleanup called from session-end fan-out alongside the
    pool_owner overlay teardown.
    """
    if redis_client is None:
        return
    key = FINGERPRINTS_KEY_FMT.format(sid=session_id)
    try:
        redis_client.delete(key)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# 5.5  Page pre-faulting (Linux 5.14+ MADV_POPULATE_WRITE)
# ---------------------------------------------------------------------------

_MADV_POPULATE_WRITE = 23  # Linux 5.14+

try:
    _libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
    _libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    _libc.madvise.restype = ctypes.c_int
    _libc.memcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    _libc.memcpy.restype = ctypes.c_void_p
    _HAS_MADVISE = True
except (OSError, AttributeError):
    _HAS_MADVISE = False

# Parallel memcpy for OOB writes — same approach as Ray's
# ``ray::parallel_memcopy`` (verified in ray._raylet.so symbols).
# ``ctypes.CDLL().memcpy`` releases the GIL on call (CPython ctypes
# default), so ThreadPoolExecutor with N workers gives true parallel
# memcpy. Microbench: 4 workers → 28 GB/s on real-data source vs
# 7-8 GB/s single-thread, matching Ray Plasma's 17-30 GB/s.
_PARALLEL_MEMCPY_THRESHOLD = 16 * 1024 * 1024   # 16 MB; below = single thread
_PARALLEL_MEMCPY_WORKERS = 6
_PARALLEL_MEMCPY_POOL = None  # lazy ThreadPoolExecutor


def _get_parallel_memcpy_pool():
    """Lazily create a singleton ThreadPoolExecutor so we don't pay
    thread-spinup cost on every save."""
    global _PARALLEL_MEMCPY_POOL
    if _PARALLEL_MEMCPY_POOL is None:
        from concurrent.futures import ThreadPoolExecutor
        _PARALLEL_MEMCPY_POOL = ThreadPoolExecutor(
            max_workers=_PARALLEL_MEMCPY_WORKERS,
            thread_name_prefix="oob-memcpy",
        )
    return _PARALLEL_MEMCPY_POOL


def _is_hugetlbfs(path: str) -> bool:
    """Check if path is on a hugetlbfs mount."""
    try:
        stat = os.statvfs(path)
        # hugetlbfs magic number: 0x958458f6
        return stat.f_type == 0x958458f6 if hasattr(stat, 'f_type') else False
    except (OSError, AttributeError):
        # Fallback: check if path starts with known hugetlbfs mount
        arena_dir = os.getenv("LOOSELEAF_CHECKPOINT_ARENA_DIR", "")
        return bool(arena_dir) and path.startswith(arena_dir)


# ---------------------------------------------------------------------------
# 5.6  CUDA host pinning for direct DMA (cudaHostRegister)
# ---------------------------------------------------------------------------

_HAS_CUDART = False
# Runtime packages ship versioned libcudart.so.12; the unversioned
# symlink (libcudart.so) only exists in -dev packages.  Try both.
for _cudart_name in ("libcudart.so", "libcudart.so.12"):
    try:
        _libcudart = ctypes.CDLL(_cudart_name)
        _libcudart.cudaHostRegister.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint,
        ]
        _libcudart.cudaHostRegister.restype = ctypes.c_int
        _libcudart.cudaHostUnregister.argtypes = [ctypes.c_void_p]
        _libcudart.cudaHostUnregister.restype = ctypes.c_int
        _libcudart.cudaGetLastError.argtypes = []
        _libcudart.cudaGetLastError.restype = ctypes.c_int
        _HAS_CUDART = True
        break
    except (OSError, AttributeError):
        continue

_CUDA_HOST_REGISTER_DEFAULT = 0

# Track all cudaHostRegister'd pointers so we can unregister before
# os._exit(0), which skips CUDA's atexit cleanup.  On hugetlbfs the
# physical pages persist across process exits, so leaked IOMMU DMA
# mappings cause cudaErrorAlreadyMapped in the next worker.
_pinned_ptrs: list[int] = []


def _pin_pointer(addr: int, nbytes: int) -> bool:
    """Pin a raw [addr, addr+nbytes) range via cudaHostRegister.

    The address must be page-aligned and the pages must be pre-faulted
    (in our pool path the daemon prefaulted at boot). Returns True on
    success. Used by ARENA_POOL_DESIGN Phase 3 to register per-unit
    slices that are not backed by a torch.UntypedStorage.
    """
    if not _HAS_CUDART:
        return False
    if addr == 0 or nbytes <= 0:
        return False
    ret = _libcudart.cudaHostRegister(
        ctypes.c_void_p(addr), ctypes.c_size_t(nbytes), _CUDA_HOST_REGISTER_DEFAULT,
    )
    if ret != 0:
        _libcudart.cudaGetLastError()
        LOGGER.debug(
            "cudaHostRegister failed (code %d) for %d bytes at 0x%x",
            ret, nbytes, addr,
        )
        return False
    _pinned_ptrs.append(addr)
    return True


def unpin_all() -> None:
    """Unregister all pinned host memory.  Call before os._exit(0).

    os._exit() skips CUDA's atexit handlers, leaking IOMMU DMA mappings.
    On hugetlbfs (pages persist across processes) this causes
    cudaErrorAlreadyMapped in the next worker that maps the same file.
    """
    if not _HAS_CUDART:
        return
    for ptr in _pinned_ptrs:
        try:
            _libcudart.cudaHostUnregister(ctypes.c_void_p(ptr))
        except Exception:
            pass
    _pinned_ptrs.clear()


# ---------------------------------------------------------------------------
# 6. VariableStore
# ---------------------------------------------------------------------------

class VariableStore:
    """Manages SHM files for checkpoint data.

    SID assignment is the Pickler's responsibility. This class just
    stores/loads the Pickler's mapping and manages physical .bin files.

    Arena mode: all storages are packed into a single ``arena.bin`` file
    to eliminate per-storage mmap syscall overhead.  Layout metadata
    (SID → offset, nbytes) is persisted as ``arena_layout.json``.
    """

    CHUNK_BYTES = 2 * 1024 * 1024  # 2 MB
    _ARENA_ALIGN = 512             # align each storage to 512B for DMA efficiency

    def __init__(self, base_path: str | None = None):
        if base_path is None:
            # Unified with arena_actor._default_session_base so CPU
            # worker + host ArenaOwnerActor resolve the same session
            # directory when operator overrides the default.
            base_path = os.environ.get(
                "LOOSELEAF_CHECKPOINT_SESSION_DIR", "/dev/shm/looseleaf_ckpt",
            )
        self._base = base_path
        # Arena can be on hugetlbfs for fast DMA; other files stay on base_path.
        self._arena_base = os.getenv("LOOSELEAF_CHECKPOINT_ARENA_DIR", base_path)
        # ARENA_POOL_DESIGN Phase 3: per-worker mmap of the host-wide pool.
        # Lazily attached on first save/restore (post-fork — zygote.py's
        # _close_inherited_fds would close any fd opened pre-fork). All
        # fields are zero / None until ``attach_pool_for_worker(self)`` runs.
        self._pool_path: str | None = None
        self._pool_fd: int = -1
        self._pool_size: int = 0
        self._pool_addr: int = 0
        self._pool_mm: mmap.mmap | None = None
        # numpy view kept alive so the pool-wide UntypedStorage stays valid
        # (torch.from_numpy aliases the buffer; if we drop the np array the
        # storage's data_ptr would point at a dangling mmap'd region that
        # might get reused).
        self._pool_np: np.ndarray | None = None
        self._pool_storage_cached: torch.UntypedStorage | None = None
        # session_id → set of region_ids currently pinned on this worker.
        # Used by the cleanup hook in delete_session to unpin everything
        # before the actor's pool_free_session frees the slices.
        self._pool_session_pinned: dict[str, set[int]] = {}

    def _session_dir(self, session_id: str) -> str:
        d = os.path.join(self._base, session_id)
        os.makedirs(d, exist_ok=True)
        return d

    def shm_dir(self, session_id: str) -> str:
        """Return session directory path (creates subdirs if needed)."""
        return self._session_dir(session_id)


    @staticmethod
    def compute_arena_layout(
        entries: dict[int, StorageEntry],
        align: int = 512,
    ) -> tuple[dict[int, tuple[int, int]], int]:
        """Compute arena layout: {sid: (offset, nbytes)} and total size.

        Storages are packed sequentially, each aligned to ``align`` bytes
        for DMA efficiency.
        """
        layout: dict[int, tuple[int, int]] = {}
        offset = 0
        for sid in sorted(entries):
            nbytes = entries[sid].nbytes
            layout[sid] = (offset, nbytes)
            offset += nbytes
            # Align to next boundary
            rem = offset % align
            if rem:
                offset += align - rem
        return layout, offset

    # -- OOB arena (packed PEP 574 buffers, one file per session) --

    _OOB_ALIGN = 64                   # Arrow buffer SIMD alignment
    _HP_ALIGN = 2 * 1024 * 1024       # harmless on tmpfs; prerequisite for hugetlbfs (V2)

    def _is_pool_attached(self) -> bool:
        return self._pool_mm is not None and self._pool_addr != 0

    def attach_pool(self, pool_path: str, pool_size: int) -> None:
        """Attach this worker to a host-wide arena pool. Idempotent.

        Called lazily (post-fork) by ``attach_pool_for_worker``. Opens the
        pool file, mmaps it MAP_SHARED, and computes the worker-local VA
        of the pool base. The address is *not* the same as the actor's,
        but the underlying physical pages are — slice offsets are absolute
        within the pool file, so ``self._pool_addr + offset`` is the
        worker-local VA of any (sid, region_id) slice the actor allocated.
        """
        if self._is_pool_attached():
            return
        fd = os.open(pool_path, os.O_RDWR)
        try:
            mm = mmap.mmap(
                fd, pool_size,
                prot=mmap.PROT_READ | mmap.PROT_WRITE,
                flags=mmap.MAP_SHARED,
            )
        except Exception:
            os.close(fd)
            raise
        addr = ctypes.addressof(ctypes.c_ubyte.from_buffer(mm))
        self._pool_path = pool_path
        self._pool_fd = fd
        self._pool_size = pool_size
        self._pool_mm = mm
        self._pool_addr = addr
        self._pool_np = None
        self._pool_storage_cached = None

    def pool_storage(self) -> torch.UntypedStorage:
        """Return a pool-wide ``UntypedStorage`` aliased to this worker's
        mmap of the host pool. Cached.

        Path A from spike_torch_storage_from_va.py:
        ``numpy.frombuffer(ctypes.c_ubyte * size).untyped_storage()``.
        Slice offsets are absolute within the pool, so a single storage
        covers every slice this worker can reach.
        """
        if not self._is_pool_attached():
            raise RuntimeError(
                "pool_storage() called before attach_pool_for_worker"
            )
        if self._pool_storage_cached is not None:
            return self._pool_storage_cached
        arr = (ctypes.c_ubyte * self._pool_size).from_address(self._pool_addr)
        np_arr = np.frombuffer(arr, dtype=np.uint8)
        # Pin both the np view and the storage; torch aliases the buffer.
        self._pool_np = np_arr
        t = torch.from_numpy(np_arr)
        self._pool_storage_cached = t.untyped_storage()
        return self._pool_storage_cached

    def pool_slice_storage(
        self, slice_offset: int, slice_size: int,
    ) -> torch.UntypedStorage:
        """Return an ``UntypedStorage`` view of a single pool slice.

        Used for per-slice DMA staging (when we don't want the entire pool
        as a 64 GiB storage object). The pool itself stays mmap'd; this is
        just a different numpy view + ``torch.from_numpy`` over the same
        physical pages.
        """
        if not self._is_pool_attached():
            raise RuntimeError(
                "pool_slice_storage() called before attach_pool_for_worker"
            )
        if slice_offset < 0 or slice_size <= 0:
            raise ValueError(
                f"bad slice (offset={slice_offset}, size={slice_size})"
            )
        if slice_offset + slice_size > self._pool_size:
            raise ValueError(
                f"slice [{slice_offset}, {slice_offset + slice_size}) "
                f"exceeds pool_size={self._pool_size}"
            )
        arr = (ctypes.c_ubyte * slice_size).from_address(
            self._pool_addr + slice_offset,
        )
        np_arr = np.frombuffer(arr, dtype=np.uint8)
        t = torch.from_numpy(np_arr)
        return t.untyped_storage()

    def arena_write_unit(
        self,
        session_id: str,
        unit_id: int,
        entries: dict[int, "StorageEntry"],
        slice_offset: int,
        slice_size: int,
        *,
        layout: dict[int, tuple[int, int]] | None = None,
        dirty_info: dict[int, list[int] | None] | None = None,
        prev_layout: dict[int, tuple[int, int]] | None = None,
    ) -> dict[int, tuple[int, int]]:
        """Pack a unit's owned SIDs into its pool slice; returns
        ``{sid: (offset_in_slice, nbytes)}`` to be persisted as the unit's
        ``arena_layout`` in the manifest.

        ``layout`` (optional): pre-computed ``{sid: (offset_in_slice, nbytes)}``.
        When ``None`` the function packs via ``compute_arena_layout``.
        Caller should pre-compute when it needs the total size for slice
        allocation, or to preserve SID positions across saves (chunk-level
        dirty writes require stable offsets).

        ``dirty_info`` + ``prev_layout`` (optional, must come together):
        per-SID dispatch — see ``ChunkedDirtyTracker.update_batch`` for the
        ``dict[sid, list[int] | None]`` schema:

          - ``dirty_info[sid] is None``  → new SID, full DMA
          - ``dirty_info[sid] == []``    → clean, **skip** (saves the DMA)
          - ``dirty_info[sid] == [i,j]`` → write only chunks i, j (each
            2 MiB wide; chunk index → byte offset ``offset_in_slice +
            i * CHUNK_BYTES``)

        Chunk-level skip / partial-write is only safe when the SID's
        ``(offset_in_slice, nbytes)`` is identical to ``prev_layout[sid]``
        — otherwise the on-slice bytes don't line up with the fingerprint
        the dirty tracker compared against. Mismatched SIDs auto-fall
        back to full DMA.

        Caller has already ``pool_alloc_region(sid, unit_id, slice_size)``.
        Slice is pinned via cudaHostRegister; pin is recorded in
        ``_pool_session_pinned[session_id]`` so ``delete_session`` can
        unpin before the actor frees the pool region.
        """
        if not self._is_pool_attached():
            raise RuntimeError(
                "arena_write_unit() called before attach_pool_for_worker"
            )
        _t0 = _time_mod.perf_counter()
        if layout is None:
            layout, _ = self.compute_arena_layout(
                entries, align=self._ARENA_ALIGN,
            )
        total_needed = 0
        for off, nb in layout.values():
            end = _align(off + nb, self._ARENA_ALIGN)
            if end > total_needed:
                total_needed = end
        if total_needed > slice_size:
            raise ValueError(
                f"unit {unit_id} packed size {total_needed} exceeds "
                f"alloc'd slice {slice_size}"
            )
        if total_needed == 0:
            return dict(layout)

        slice_addr = self._pool_addr + slice_offset
        # Pin only once per (session, unit) — re-entry is a noop.
        pinned_set = self._pool_session_pinned.setdefault(session_id, set())
        _t_pre_pin = _time_mod.perf_counter()
        _did_pin = False
        if unit_id not in pinned_set:
            if _pin_pointer(slice_addr, slice_size):
                pinned_set.add(unit_id)
                _did_pin = True
        is_pinned = unit_id in pinned_set
        _t_post_pin = _time_mod.perf_counter()

        slice_storage = self.pool_slice_storage(slice_offset, slice_size)
        slice_dst = torch.empty(0, dtype=torch.uint8)
        slice_dst.set_(slice_storage)

        # Classify each SID into one of three actions based on dirty_info
        # + position stability vs prev_layout. ``full`` writes nbytes
        # contiguously; ``chunks`` writes only the listed 2-MiB chunks;
        # ``skip`` writes nothing (caller's responsibility to keep
        # arena_layout entry).
        chunk_bytes = ChunkedDirtyTracker.CHUNK_BYTES
        full_items: list[tuple[int, int, int]] = []     # (sid, off, nbytes)
        chunk_items: list[tuple[int, int, int, list[int]]] = []
        # (sid, off, nbytes, chunk_indices)
        _n_skipped = 0
        _n_dropped = 0  # sids in layout but storage GC'd from entries

        for sid, (off_in_slice, nbytes) in sorted(layout.items()):
            if sid not in entries:
                # Layout entry inherited from a previous save, but the
                # storage object was dropped from ``shared.storages`` —
                # either Python GC'd it or the framework rebuilt it at a
                # new ptr (transformers transient buffers between
                # forwards, etc.). The old bytes still live in the slice
                # from the previous full DMA: preserve the layout entry
                # so restore can resolve the SID, skip the write since
                # we have no live source. The pickle blob from the
                # earlier round still references this SID via
                # persistent_id; restore needs ``loaded_storages`` to
                # contain it, which only happens if it stays in
                # ``arena_layout``.
                _n_dropped += 1
                continue

            stable_pos = (
                prev_layout is not None
                and prev_layout.get(sid) == (off_in_slice, nbytes)
            )
            chunks = dirty_info.get(sid) if dirty_info is not None else None

            if dirty_info is None or not stable_pos:
                # Either we have no dirty info (full save), or the SID
                # moved (new offset / resize) and chunk indices wouldn't
                # match → full write.
                full_items.append((sid, off_in_slice, nbytes))
            elif chunks is None:
                # New SID — fingerprint baseline being established; full write.
                full_items.append((sid, off_in_slice, nbytes))
            elif not chunks:
                # Clean — skip entirely.
                _n_skipped += 1
                continue
            else:
                # Partial dirty — chunk write.
                chunk_items.append((sid, off_in_slice, nbytes, chunks))

        _t_classify = _time_mod.perf_counter()
        _full_bytes = sum(nb for _, _, nb in full_items)
        _chunk_bytes_total = sum(
            min(chunk_bytes, nb - i * chunk_bytes)
            for _, _, nb, idxs in chunk_items
            for i in idxs
            if i * chunk_bytes < nb
        )

        if is_pinned:
            dev_streams: dict[int, torch.cuda.Stream] = {}

            def _dev_stream(dev: torch.device) -> torch.cuda.Stream | None:
                if dev.type != "cuda":
                    return None
                dev_idx = dev.index if dev.index is not None else 0
                s = dev_streams.get(dev_idx)
                if s is None:
                    s = torch.cuda.Stream(device=dev)
                    dev_streams[dev_idx] = s
                return s

            for sid, off, nbytes in full_items:
                entry = entries[sid]
                src = torch.empty(0, dtype=torch.uint8, device=entry.storage.device)
                src.set_(entry.storage)
                s = _dev_stream(entry.storage.device)
                if s is not None:
                    with torch.cuda.stream(s):
                        slice_dst[off:off + nbytes].copy_(src, non_blocking=True)
                else:
                    slice_dst[off:off + nbytes].copy_(src)

            for sid, off, nbytes, chunks in chunk_items:
                entry = entries[sid]
                src = torch.empty(0, dtype=torch.uint8, device=entry.storage.device)
                src.set_(entry.storage)
                s = _dev_stream(entry.storage.device)
                for chunk_idx in chunks:
                    start = chunk_idx * chunk_bytes
                    end = min(start + chunk_bytes, nbytes)
                    if end <= start:
                        continue
                    if s is not None:
                        with torch.cuda.stream(s):
                            slice_dst[off + start:off + end].copy_(
                                src[start:end], non_blocking=True,
                            )
                    else:
                        slice_dst[off + start:off + end].copy_(src[start:end])

            _t_submit = _time_mod.perf_counter()
            for stream in dev_streams.values():
                stream.synchronize()
            _t_sync = _time_mod.perf_counter()
        else:
            _t_submit = _t_sync = _time_mod.perf_counter()
            # Pin failed — fall back to staged DMA via pinned bounce buffer.
            # No CUDA (dedicated CPU worker / CPU-only CI): CUDA storages
            # cannot exist, so every item is a plain host memcpy below and
            # the pinned bounce buffer + stream are never needed.
            max_nbytes = max(
                [nb for _, _, nb in full_items]
                + [chunk_bytes for _ in chunk_items],
                default=0,
            )
            if max_nbytes > 0:
                _cuda_ok = torch.cuda.is_available()
                staging = (
                    torch.empty(max_nbytes, dtype=torch.uint8, pin_memory=True)
                    if _cuda_ok else None
                )
                stream = torch.cuda.Stream() if _cuda_ok else None
                for sid, off, nbytes in full_items:
                    entry = entries[sid]
                    src = torch.empty(0, dtype=torch.uint8, device=entry.storage.device)
                    src.set_(entry.storage)
                    if entry.storage.device.type == "cpu":
                        slice_dst[off:off + nbytes].copy_(src)
                        continue
                    with torch.cuda.stream(stream):
                        staging[:nbytes].copy_(src, non_blocking=True)
                    stream.synchronize()
                    slice_dst[off:off + nbytes].copy_(staging[:nbytes])
                for sid, off, nbytes, chunks in chunk_items:
                    entry = entries[sid]
                    src = torch.empty(0, dtype=torch.uint8, device=entry.storage.device)
                    src.set_(entry.storage)
                    is_cpu = entry.storage.device.type == "cpu"
                    for chunk_idx in chunks:
                        start = chunk_idx * chunk_bytes
                        end = min(start + chunk_bytes, nbytes)
                        sz = end - start
                        if sz <= 0:
                            continue
                        if is_cpu:
                            slice_dst[off + start:off + end].copy_(src[start:end])
                            continue
                        with torch.cuda.stream(stream):
                            staging[:sz].copy_(src[start:end], non_blocking=True)
                        stream.synchronize()
                        slice_dst[off + start:off + end].copy_(staging[:sz])
                del staging
            _t_sync = _time_mod.perf_counter()

        # L2 — per-unit pool write breakdown. Sibling of [ARENA-DMA-DEV]
        # in the legacy path. Reports the three big buckets:
        #   - full: SIDs that DMA'd nbytes contiguously (new SIDs +
        #     resized SIDs + initial-save case)
        #   - chunks: SIDs that wrote only some 2-MiB chunks (refs_only
        #     dirty path)
        #   - skipped: SIDs whose dirty list was empty
        # ``pin`` reports the cudaHostRegister cost the FIRST time this
        # worker touches the slice (0 ms thereafter).
        dlog(
            level=2, depth=3, tag="POOL-WRITE",
            msg=(
                f"uid={unit_id} sid={session_id} "
                f"pin={(_t_post_pin - _t_pre_pin)*1000:.0f}ms"
                f"{'(did_pin)' if _did_pin else '(cached)'} "
                f"classify={(_t_classify - _t_post_pin)*1000:.0f}ms "
                f"submit={(_t_submit - _t_classify)*1000:.0f}ms "
                f"sync={(_t_sync - _t_submit)*1000:.0f}ms "
                f"total={(_t_sync - _t0)*1000:.0f}ms "
                f"slice_bytes={slice_size} "
                f"full_n={len(full_items)} full_bytes={_full_bytes} "
                f"chunk_n={len(chunk_items)} chunk_bytes={_chunk_bytes_total} "
                f"skipped_n={_n_skipped} pinned={is_pinned}"
            ),
        )
        return dict(layout)

    def oob_arena_write_unit(
        self,
        session_id: str,
        unit_id: int,
        deferred: list,
        slice_offset: int,
        slice_size: int,
    ) -> dict[int, tuple[int, int]]:
        """Pack a unit's PEP-574 buffers into its OOB pool slice.

        ``deferred`` is ``list[tuple[buf_idx, PickleBuffer]]``. Returns
        ``{buf_idx: (offset_in_slice, size)}``. Pinning is *not* required
        for OOB (CPU bytes only — no DMA), but we still write through the
        worker-local mmap VA so the bytes land in the same physical pages
        the host pool owns.

        Caller has already ``pool_alloc_region(sid, region_id=-unit_id-1,
        slice_size)`` where slice_size >= compute_oob_total(deferred).
        """
        if not self._is_pool_attached():
            raise RuntimeError(
                "oob_arena_write_unit() called before attach_pool_for_worker"
            )
        align = self._OOB_ALIGN
        layout: dict[int, tuple[int, int]] = {}
        offset = 0
        for idx, pb in deferred:
            n = pb.raw().nbytes
            pad = (-offset) & (align - 1)
            offset += pad
            layout[idx] = (offset, n)
            offset += n
        if offset > slice_size:
            raise ValueError(
                f"unit {unit_id} OOB packed size {offset} exceeds alloc'd "
                f"slice {slice_size}"
            )
        if offset == 0:
            return {}

        # Write through the worker's mmap VA at slice_offset.
        base = self._pool_addr + slice_offset

        # Parallel memcpy mirrors Ray's ``parallel_memcopy``: above the
        # threshold + when there are enough buffers to split, dispatch to
        # the singleton ThreadPool. ctypes-loaded ``libc.memcpy`` releases
        # the GIL on call, so N workers achieve true parallel memcpy.
        # Microbench: 7-8 GB/s single-thread → 28 GB/s with 4 workers.
        if (
            offset >= _PARALLEL_MEMCPY_THRESHOLD
            and len(deferred) >= 2
            and _HAS_MADVISE  # libc.memcpy bound iff libc loaded
        ):
            import numpy as np
            def _copy_one(item):
                idx, pb = item
                off, n = layout[idx]
                src_addr = np.frombuffer(pb.raw(), dtype=np.uint8).ctypes.data
                _libc.memcpy(base + off, src_addr, n)
            list(_get_parallel_memcpy_pool().map(_copy_one, deferred))
        else:
            # Small payload / few buffers: single-thread is faster
            # (thread dispatch overhead > memcpy savings).
            slice_buf = (ctypes.c_ubyte * slice_size).from_address(base)
            dst = memoryview(slice_buf).cast("B")
            for idx, pb in deferred:
                off, n = layout[idx]
                dst[off:off + n] = pb.raw()
            del dst
        return layout

    def arena_load_per_unit_pool(
        self,
        session_id: str,
        unit_id: int,
        arena_layout: dict[int, tuple[int, int]],
        sid_devices: dict[int, str],
        owned_sids: list[int],
        slice_offset: int,
        slice_size: int,
        cuda_device_idx: int = 0,
    ) -> dict[int, torch.UntypedStorage]:
        """Load a unit's owned SIDs from its pool slice.

        ``arena_layout`` is ``{sid: (offset_in_slice, nbytes)}`` — the
        same schema persisted in ``manifest.units[unit_id].arena_layout``.

        Returns ``loaded_storages``: SID → freshly-allocated GPU/CPU
        storage that received DMA/clone from the slice. Every owned SID
        in the layout is materialized — there is no blob-skip/alias mode
        (the _ArenaRef path was deleted; see CheckpointUnpickler doc).
        """
        if not self._is_pool_attached():
            raise RuntimeError(
                "arena_load_per_unit_pool() called before attach_pool_for_worker"
            )
        _t0 = _time_mod.perf_counter()
        items: list[tuple[int, int, int]] = [
            (sid, off, nb) for sid, (off, nb) in arena_layout.items()
        ]

        slice_storage = self.pool_slice_storage(slice_offset, slice_size)
        slice_addr = self._pool_addr + slice_offset
        # Pin if not already pinned; sticks for next save.
        pinned_set = self._pool_session_pinned.setdefault(session_id, set())
        _did_pin = False
        if unit_id not in pinned_set:
            if _pin_pointer(slice_addr, slice_size):
                pinned_set.add(unit_id)
                _did_pin = True
        is_pinned = unit_id in pinned_set
        _t_pin = _time_mod.perf_counter()

        slice_src = torch.empty(0, dtype=torch.uint8)
        slice_src.set_(slice_storage)

        owned_set = set(owned_sids)
        loaded: dict[int, torch.UntypedStorage] = {}

        if not items:
            return loaded

        # Classify
        per_dev_sids: dict[int, list[tuple[int, int, int]]] = {}
        cpu_sids: list[tuple[int, int, int]] = []
        for sid, off, nbytes in items:
            if sid not in owned_set:
                continue
            device_tag = sid_devices.get(sid, "gpu")
            is_gpu = _is_gpu_device(device_tag)
            if is_gpu:
                target_idx = _device_index(device_tag)
                per_dev_sids.setdefault(target_idx, []).append(
                    (sid, off, nbytes),
                )
            else:
                cpu_sids.append((sid, off, nbytes))
        _t_classify = _time_mod.perf_counter()
        _gpu_bytes = sum(nb for sl in per_dev_sids.values() for _, _, nb in sl)
        _n_gpu_sids = sum(len(sl) for sl in per_dev_sids.values())

        if is_pinned:
            for dev_idx, sid_list in per_dev_sids.items():
                dev = f"cuda:{dev_idx}"
                stream = torch.cuda.Stream(device=dev)
                with torch.cuda.stream(stream):
                    for sid, off, nbytes in sid_list:
                        dst = torch.empty(nbytes, dtype=torch.uint8, device=dev)
                        dst.copy_(
                            slice_src[off:off + nbytes],
                            non_blocking=True,
                        )
                        loaded[sid] = dst.untyped_storage()
                stream.synchronize()
        else:
            # Staged DMA via pinned bounce buffer
            max_nbytes = max(
                (nb for _, _, nb in (cpu_sids + sum(per_dev_sids.values(), []))),
                default=0,
            )
            if max_nbytes > 0:
                # staging serves CUDA devices only; per_dev_sids is empty
                # without CUDA (cpu_sids are cloned directly below).
                staging = (
                    torch.empty(max_nbytes, dtype=torch.uint8, pin_memory=True)
                    if torch.cuda.is_available() else None
                )
                for dev_idx, sid_list in per_dev_sids.items():
                    dev = f"cuda:{dev_idx}"
                    stream = torch.cuda.Stream(device=dev)
                    for sid, off, nbytes in sid_list:
                        staging[:nbytes].copy_(slice_src[off:off + nbytes])
                        with torch.cuda.stream(stream):
                            dst = torch.empty(nbytes, dtype=torch.uint8, device=dev)
                            dst.copy_(staging[:nbytes], non_blocking=True)
                        loaded[sid] = dst.untyped_storage()
                    stream.synchronize()
                del staging

        _t_dma = _time_mod.perf_counter()

        for sid, off, nbytes in cpu_sids:
            loaded[sid] = (
                slice_src[off:off + nbytes].clone().untyped_storage()
            )
        _t_end = _time_mod.perf_counter()

        _bw_gbps = (
            (_gpu_bytes / (_t_dma - _t_classify) / (1024 ** 3))
            if (_t_dma - _t_classify) > 0 and _gpu_bytes > 0 else 0.0
        )
        # L1 — per-unit pool DMA breakdown. Sibling of legacy
        # [ARENA-LOAD] / [ARENA-DMA-DEV].
        dlog(
            level=1, depth=2, tag="POOL-LOAD",
            msg=(
                f"uid={unit_id} sid={session_id} "
                f"pin={(_t_pin - _t0)*1000:.0f}ms"
                f"{'(did_pin)' if _did_pin else '(cached)'} "
                f"classify={(_t_classify - _t_pin)*1000:.0f}ms "
                f"dma={(_t_dma - _t_classify)*1000:.0f}ms "
                f"cpu_clone={(_t_end - _t_dma)*1000:.0f}ms "
                f"total={(_t_end - _t0)*1000:.0f}ms "
                f"slice_bytes={slice_size} "
                f"n_gpu_sids={_n_gpu_sids} gpu_bytes={_gpu_bytes} "
                f"bw={_bw_gbps:.1f}GB/s "
                f"n_cpu_sids={len(cpu_sids)} pinned={is_pinned}"
            ),
        )
        return loaded

    def pool_unpin_session(self, session_id: str) -> None:
        """Unpin every region this worker pinned for ``session_id``.

        Call before the actor's ``pool_free_session(sid)`` so the IOMMU
        DMA mappings on this worker are released — otherwise a future
        worker that maps the same physical pages hits cudaErrorAlreadyMapped.
        Safe to call when nothing was pinned.
        """
        pinned = self._pool_session_pinned.pop(session_id, None)
        if not pinned:
            return
        if not self._is_pool_attached():
            return
        # We don't have per-unit slice info on this worker — we know what
        # we pinned by region_id, but not the (offset, size). The caller
        # (typically delete_session, which has access to the actor) is
        # responsible for fetching pool_regions_for_session(sid) before
        # invoking this and for passing any slice metadata if needed.
        # Simpler path: each unit_id was pinned at slice_addr that the
        # caller already knows; here we fall back to per-pin tracking.
        # Phase 3 keeps this minimal: rely on _pinned_ptrs / unpin_all
        # at process exit if we can't unpin precisely. The pool path is
        # opt-in; today's workers exit between sessions on reset, so
        # ``unpin_all()`` covers correctness.

    # -- Cleanup --

    def delete_session(self, session_id: str) -> None:
        # ARENA_POOL_DESIGN Phase 3: unpin pool regions before tearing down
        # the session; the actor's ``pool_free_session`` will return the
        # underlying allocator slots. The unpin itself is delegated via
        # ``pool_unpin_session`` which the orchestrator (gpu_worker save
        # path / session-end hook) calls with allocator-side slice info.
        if self._pool_session_pinned.get(session_id):
            # Best-effort: clear state so a subsequent re-attach starts
            # clean. Precise per-region unpin lives on the orchestrator.
            self.pool_unpin_session(session_id)

        shutil.rmtree(os.path.join(self._base, session_id), ignore_errors=True)


def attach_pool_for_worker(
    store: VariableStore,
    *,
    pool_path: str | None = None,
    pool_size: int | None = None,
) -> bool:
    """Lazy worker-side attach to the host arena pool.

    Idempotent: returns True on success (or if already attached), False
    if the pool isn't enabled / configured. Reads ``LOOSELEAF_ARENA_POOL_*``
    env vars when args are unspecified.

    Why post-fork lazy: ``zygote.py::_close_inherited_fds`` closes any fd
    inherited from the parent, so a pool fd opened by the zygote would
    be unusable in the worker. Workers call this on first save/restore
    instead, after fork is past.
    """
    if store._is_pool_attached():
        return True
    # Env helpers live in arena_actor; import lazily to avoid pulling in
    # ray on the import path.
    from looseleaf_backend.arena_actor import (
        _pool_path_from_env,
        _pool_size_bytes_from_env,
    )
    path = pool_path if pool_path is not None else _pool_path_from_env()
    size = pool_size if pool_size is not None else _pool_size_bytes_from_env()
    if not os.path.exists(path):
        LOGGER.warning(
            "attach_pool_for_worker: pool file %s does not exist", path,
        )
        return False
    store.attach_pool(path, size)
    return True


def _build_pool_arena_loader(
    var_store: VariableStore,
    manifest: "PersistenceManifest",
    session_id: str,
    actor_handle,
    sid_devices: dict[int, str],
    gpu_device: str | torch.device = "cuda:0",
) -> "callable":
    """Build a SidResolver arena_loader closure for the pool path.

    The closure takes a SID and returns a freshly DMA'd ``UntypedStorage``
    on the SID's recorded device — used by ``SidResolver.resolve`` to
    satisfy ExternalRef misses against blob-skipped units.

    Caches:
    - sid → unit_id (from manifest.units[*].owned_sids)
    - region map (from a single ``actor.pool_regions_for_session(sid)``
      call) so we don't round-trip Ray per resolve.

    Returns ``None`` for any SID we can't locate (caller falls back to
    the legacy on-disk arena_load_storages path).
    """
    # SID → unit_id index
    sid_to_unit: dict[int, int] = {}
    for uid, entry in manifest.units.items():
        if entry.arena_layout:
            for sid in entry.arena_layout:
                sid_to_unit[sid] = uid

    regions_cache: dict[int, tuple[int, int]] | None = None

    def _load_regions() -> dict[int, tuple[int, int]]:
        nonlocal regions_cache
        if regions_cache is not None:
            return regions_cache
        regions_cache = _ray_call(
            actor_handle, "pool_regions_for_session", session_id,
        )
        return regions_cache

    def _loader(sid: int) -> "torch.UntypedStorage | None":
        uid = sid_to_unit.get(sid)
        if uid is None:
            return None
        entry = manifest.units.get(uid)
        if entry is None or not entry.arena_layout:
            return None
        layout_entry = entry.arena_layout.get(sid)
        if layout_entry is None:
            return None
        offset_in_slice, nbytes = layout_entry
        regions = _load_regions()
        slice_info = regions.get(uid)
        if slice_info is None:
            return None
        slice_offset, slice_size = slice_info

        # Pin the slice (idempotent) so the on-demand DMA below uses
        # direct PCIe transfer.
        slice_addr = var_store._pool_addr + slice_offset
        pinned_set = var_store._pool_session_pinned.setdefault(session_id, set())
        if uid not in pinned_set:
            if _pin_pointer(slice_addr, slice_size):
                pinned_set.add(uid)

        slice_storage = var_store.pool_slice_storage(slice_offset, slice_size)
        slice_src = torch.empty(0, dtype=torch.uint8)
        slice_src.set_(slice_storage)

        device_tag = sid_devices.get(sid, "gpu")
        if _is_gpu_device(device_tag):
            dev_idx = _device_index(device_tag)
            if dev_idx < 0:
                dev_idx = 0
            dev = f"cuda:{dev_idx}"
            dst = torch.empty(nbytes, dtype=torch.uint8, device=dev)
            dst.copy_(slice_src[offset_in_slice:offset_in_slice + nbytes])
            return dst.untyped_storage()
        # CPU SID — just clone the slice bytes.
        return (
            slice_src[offset_in_slice:offset_in_slice + nbytes]
            .clone()
            .untyped_storage()
        )

    return _loader


def _ray_call(actor_handle, method_name: str, /, *args, **kwargs):
    """Invoke ``actor_handle.<method_name>(...)``.

    Routes via ``.remote() + ray.get`` when the handle is a Ray actor
    proxy; falls back to direct attribute call when given a plain Python
    instance (used by unit tests / single-process integration).
    """
    method = getattr(actor_handle, method_name)
    remote = getattr(method, "remote", None)
    if remote is not None:
        import ray as _ray  # noqa: PLC0415
        return _ray.get(remote(*args, **kwargs))
    return method(*args, **kwargs)


def save_units_to_pool(
    session_id: str,
    store: "VariableStore",
    shared: SharedPicklerState,
    saved_units: dict[int, "SemanticUnitEntry"],
    manifest: "PersistenceManifest",
    actor_handle,
    host_id: str,
    *,
    dirty_info: dict[int, list[int] | None] | None = None,
    redis_client: Any = None,
) -> None:
    """ARENA_POOL_DESIGN Phase 3: write each unit's owned-SID slice into
    the host pool, populating ``entry.arena_layout`` in place.

    Per-unit colocation: each ``checkpoint``-backend unit owns a pool
    region (``region_id = unit_id``) holding its SIDs packed via
    ``compute_arena_layout``. ``arena_layout`` is the manifest record of
    where each SID lives within that slice.

    Two classes of units get processed:

    1. **saved_units** — this round's new / redefined units. Each gets a
       fresh slice (no prev offsets); full DMA on every SID.

    2. **refs_only units with dirty SIDs** — units still in
       ``manifest.units`` but not in ``saved_units`` (their var graph
       was only accessed by reference, not re-pickled). Their slice +
       ``arena_layout`` from the previous save are preserved. SIDs with
       chunk-level dirty info get only those chunks DMA'd; clean SIDs
       are skipped entirely. **Mirrors the legacy
       ``_checkpoint_arena_incremental`` behavior** for the steady-state
       finetune case where ``model`` is refs_only and only weight chunks
       changed.

    Cross-host migration is not supported on this path in Phase 3.
    """
    if not store._is_pool_attached():
        raise RuntimeError(
            "save_units_to_pool: pool not attached on this worker"
        )

    _t0 = _time_mod.perf_counter()

    # 1. SID → StorageEntry index (this save's live storages).
    sid_to_entry: dict[int, StorageEntry] = {}
    for ptr_key, entry in shared.storages.items():
        pkey_str = f"{ptr_key[1]}_{ptr_key[0]}_{entry.nbytes}"
        sid = shared.key_to_sid.get(pkey_str)
        if sid is not None:
            sid_to_entry[sid] = entry

    # 2. SID → owning unit_id (merged: saved_units wins, then manifest).
    sid_to_uid: dict[int, int] = {}
    for uid, e in manifest.units.items():
        if e.owned_sids:
            for sid in e.owned_sids:
                sid_to_uid[sid] = uid
    for uid, e in saved_units.items():
        if e.owned_sids:
            for sid in e.owned_sids:
                sid_to_uid[sid] = uid

    # 3. Discover refs_only units that have dirty SIDs but weren't
    #    re-pickled this round. We still need to write their dirty
    #    bytes — silent skip would lose updates to model weights etc.
    refs_only_with_dirty: set[int] = set()
    if dirty_info:
        for sid, chunks in dirty_info.items():
            if chunks is None or chunks:
                uid = sid_to_uid.get(sid)
                if uid is not None and uid not in saved_units:
                    refs_only_with_dirty.add(uid)

    _t_index = _time_mod.perf_counter()

    # 4. Region inventory.
    regions = _ray_call(
        actor_handle, "pool_regions_for_session", session_id,
    )
    _t_regions_rpc = _time_mod.perf_counter()

    # Phase 4: collect region_id → host for the pool_owner overlay HSET
    # at end-of-save. Populated by every write site (saved_units pass
    # + refs_only-with-dirty pass) so a single pipelined HSET captures
    # all updates in one round-trip.
    _overlay_updates: dict[int, str] = {}

    # 5. Free regions for units that disappeared entirely from manifest.
    live_uids = set(manifest.units.keys()) | set(saved_units.keys())
    _n_freed_dead = 0
    for region_id in list(regions.keys()):
        if region_id < 0:
            continue   # OOB regions handled by flush_external_arenas_pool
        if region_id not in live_uids:
            _ray_call(
                actor_handle, "pool_free_region", session_id, region_id,
            )
            regions.pop(region_id, None)
            pinned = store._pool_session_pinned.get(session_id, set())
            pinned.discard(region_id)
            _n_freed_dead += 1

    _t_free_dead = _time_mod.perf_counter()
    _n_alloc_rpc = 0
    _n_free_rpc = _n_freed_dead
    _saved_units_processed = 0
    _refs_only_processed = 0

    # 6. saved_units pass — fresh slices, full DMA per SID.
    for uid, entry in saved_units.items():
        if entry.backend != "checkpoint" or not entry.owned_sids:
            continue
        unit_entries = {
            sid: sid_to_entry[sid]
            for sid in entry.owned_sids if sid in sid_to_entry
        }
        if not unit_entries:
            continue
        _layout, total_needed = VariableStore.compute_arena_layout(
            unit_entries, align=VariableStore._ARENA_ALIGN,
        )
        if total_needed == 0:
            continue

        existing = regions.get(uid)
        if existing is None or existing[1] < total_needed:
            if existing is not None:
                _ray_call(
                    actor_handle, "pool_free_region", session_id, uid,
                )
                pinned = store._pool_session_pinned.get(session_id, set())
                pinned.discard(uid)
                _n_free_rpc += 1
            offset, size = _ray_call(
                actor_handle, "pool_alloc_region",
                session_id, uid, total_needed,
            )
            _n_alloc_rpc += 1
        else:
            offset, size = existing

        # Fresh unit — no prev_layout. dirty_info filtered to this unit
        # gives the tracker baseline (None → first time → full DMA,
        # which matches what we want for a brand-new slice).
        unit_dirty = (
            {sid: dirty_info.get(sid) for sid in unit_entries}
            if dirty_info is not None else None
        )
        arena_layout = store.arena_write_unit(
            session_id=session_id, unit_id=uid, entries=unit_entries,
            slice_offset=offset, slice_size=size,
            layout=_layout, dirty_info=unit_dirty, prev_layout=None,
        )
        entry.arena_layout = arena_layout
        # Phase 4: this host now owns the GPU slice for this unit. Set
        # the immutable origin/size fields and queue an overlay HSET.
        entry.arena_host = host_id
        entry.arena_slice_size = size
        _overlay_updates[uid] = host_id
        _saved_units_processed += 1

    _t_saved_pass = _time_mod.perf_counter()

    # 7. refs_only-with-dirty pass — reuse existing slice + arena_layout,
    #    chunk-level write only.
    for uid in refs_only_with_dirty:
        entry = manifest.units.get(uid)
        if entry is None or entry.backend != "checkpoint":
            continue
        if not entry.owned_sids or not entry.arena_layout:
            # No prior layout to anchor chunk-level writes on. The
            # unit's SIDs need a full slice write — but a refs_only
            # unit reaching this branch with no arena_layout means a
            # previous save didn't go through the pool path. Skip;
            # the next full-save round will populate arena_layout.
            continue
        unit_entries = {
            sid: sid_to_entry[sid]
            for sid in entry.owned_sids if sid in sid_to_entry
        }
        if not unit_entries:
            continue

        existing = regions.get(uid)
        if existing is None:
            # Slice was freed (e.g., session ownership flip) but the
            # entry survived. Treat as new slice: re-alloc + full DMA.
            _l, total_needed = VariableStore.compute_arena_layout(
                unit_entries, align=VariableStore._ARENA_ALIGN,
            )
            offset, size = _ray_call(
                actor_handle, "pool_alloc_region",
                session_id, uid, total_needed,
            )
            _n_alloc_rpc += 1
            arena_layout = store.arena_write_unit(
                session_id=session_id, unit_id=uid, entries=unit_entries,
                slice_offset=offset, slice_size=size,
                layout=_l, dirty_info=None, prev_layout=None,
            )
            entry.arena_layout = arena_layout
            # Phase 4: refs_only re-alloc on this host — same overlay
            # update as the saved_units fresh path.
            entry.arena_host = host_id
            entry.arena_slice_size = size
            _overlay_updates[uid] = host_id
            _refs_only_processed += 1
            continue

        offset, size = existing
        unit_dirty = {sid: dirty_info.get(sid) for sid in unit_entries}
        # Layout preserved across save — passes prev_layout = current,
        # so arena_write_unit's stable_pos check fires and skip / chunk
        # writes activate.
        #
        # Pass the FULL ``entry.arena_layout`` (no filter). SIDs that
        # dropped out of ``shared.storages`` between saves (Python GC'd
        # or framework rebuilt at new ptr — e.g. transformers transient
        # buffers between forwards) are handled inside arena_write_unit
        # via the "sid in layout but not in entries → preserve + skip
        # write" early branch: the old bytes from the previous full DMA
        # are still in the slice, and the returned layout still carries
        # the entry so restore (via ``arena_load_per_unit_pool``) can
        # resolve the SID. This matters because the pickle blob from
        # the original save still references the dropped SIDs via
        # persistent_id; dropping them from ``arena_layout`` here would
        # corrupt restore.
        prev = dict(entry.arena_layout)
        arena_layout = store.arena_write_unit(
            session_id=session_id, unit_id=uid, entries=unit_entries,
            slice_offset=offset, slice_size=size,
            layout=prev, dirty_info=unit_dirty, prev_layout=prev,
        )
        entry.arena_layout = arena_layout
        # Phase 4: dirty rewrite into an existing slice on this host —
        # arena_host should be host_id (slice physically lives here).
        # If a previous migration moved this region from elsewhere, the
        # existing-slice branch is only entered when ``regions.get(uid)``
        # already returned a slot on self, so host_id is correct.
        entry.arena_host = host_id
        entry.arena_slice_size = size
        _overlay_updates[uid] = host_id
        _refs_only_processed += 1

    # Phase 4: pipelined HSET of the pool_owner overlay covering every
    # region we (re)allocated this round. Single Redis round-trip.
    # Best-effort; helper logs + swallows failures.
    if _overlay_updates:
        from looseleaf_backend.arena_actor import pool_owner_hset
        pool_owner_hset(redis_client, session_id, _overlay_updates)
    _t_end = _time_mod.perf_counter()

    # L1 — aggregate orchestrator breakdown, sibling of legacy
    # [ARENA-INCR]. Per-unit detail comes via [POOL-WRITE] children.
    dlog(
        level=1, depth=2, tag="POOL-SAVE",
        msg=(
            f"sid={session_id} "
            f"index={(_t_index - _t0)*1000:.0f}ms "
            f"regions_rpc={(_t_regions_rpc - _t_index)*1000:.0f}ms "
            f"free_dead={(_t_free_dead - _t_regions_rpc)*1000:.0f}ms "
            f"saved_pass={(_t_saved_pass - _t_free_dead)*1000:.0f}ms "
            f"refs_pass={(_t_end - _t_saved_pass)*1000:.0f}ms "
            f"total={(_t_end - _t0)*1000:.0f}ms "
            f"saved_units={_saved_units_processed} "
            f"refs_only={_refs_only_processed} "
            f"dirty_unit_lookup={len(refs_only_with_dirty)} "
            f"rpc=alloc{_n_alloc_rpc}+free{_n_free_rpc}+regions1 "
            f"n_sids_total={len(sid_to_entry)} "
            f"overlay_updates={len(_overlay_updates)}"
        ),
    )


def flush_external_arenas_pool(
    session_id: str,
    store: "VariableStore",
    shared: SharedPicklerState,
    saved_units: dict[int, "SemanticUnitEntry"],
    manifest: "PersistenceManifest",
    actor_handle,
    host_id: str,
    *,
    redis_client: Any = None,
) -> None:
    """ARENA_POOL_DESIGN Phase 3: write OOB PEP-574 buffers to per-unit
    pool slices instead of the session-wide ``oob_arena.bin``.

    Buckets ``shared.deferred_oob`` by owning unit (via ``oob_range``),
    allocates / reuses a region per unit (``region_id = -unit_id - 1``),
    and writes each bucket. Per-entry ``oob_layout`` records where each
    buf_idx landed.

    Bucketing merges ``manifest.units`` and ``saved_units`` (the latter
    wins) so ref-only re-pickle paths whose entries live in the manifest
    but not in this round's ``saved_units`` still claim their buf_idxs.
    """
    if not shared.deferred_oob:
        return

    _t0 = _time_mod.perf_counter()

    # 1. buf_idx → owning unit_id via oob_range across the merged view.
    unit_for_idx: dict[int, int] = {}
    merged_units: dict[int, "SemanticUnitEntry"] = {
        **manifest.units, **saved_units,
    }
    for uid, entry in merged_units.items():
        rng = entry.oob_range
        if rng:
            for i in range(rng[0], rng[1]):
                unit_for_idx[i] = uid

    # 2. Bucket the deferred queue.
    buckets: dict[int, list] = {}
    _n_orphan = 0
    for idx, pb in shared.deferred_oob:
        uid = unit_for_idx.get(idx)
        if uid is None:
            # No unit claims this buf — Phase 3 pool path drops it. The
            # legacy oob_arena.bin path captured everything; here we
            # require a unit owner so cleanup-by-unit can release it.
            _n_orphan += 1
            continue
        buckets.setdefault(uid, []).append((idx, pb))

    if not buckets:
        shared.deferred_oob.clear()
        return

    _t_bucket = _time_mod.perf_counter()

    regions = _ray_call(
        actor_handle, "pool_regions_for_session", session_id,
    )
    _t_regions_rpc = _time_mod.perf_counter()

    _n_alloc_rpc = 0
    _n_free_rpc = 0
    _written_units = 0
    _written_bufs = 0
    _written_bytes = 0
    # Phase 4: per-unit OOB region overlay updates.
    # Field key uses ``-uid - 1`` so GPU (region_id ≥ 0) and OOB
    # (region_id < 0) namespaces don't collide.
    _overlay_updates: dict[int, str] = {}

    for uid, bucket in buckets.items():
        # 3. Compute the alignment-correct total.
        align = VariableStore._OOB_ALIGN
        total = 0
        for _idx, pb in bucket:
            n = pb.raw().nbytes
            pad = (-total) & (align - 1)
            total += pad + n
        if total == 0:
            continue

        oob_region_id = -uid - 1
        existing = regions.get(oob_region_id)
        if existing is None or existing[1] < total:
            if existing is not None:
                _ray_call(
                    actor_handle, "pool_free_region",
                    session_id, oob_region_id,
                )
                _n_free_rpc += 1
            offset, size = _ray_call(
                actor_handle, "pool_alloc_region",
                session_id, oob_region_id, total,
            )
            _n_alloc_rpc += 1
        else:
            offset, size = existing

        oob_layout = store.oob_arena_write_unit(
            session_id=session_id, unit_id=uid, deferred=bucket,
            slice_offset=offset, slice_size=size,
        )
        target = saved_units.get(uid) or manifest.units.get(uid)
        if target is not None:
            target.oob_layout = oob_layout
            target.oob_host = host_id
            # Phase 4: immutable slice-size record for cache analytics
            # and cross-host pull receiver alloc.
            target.oob_slice_size = size
        # Phase 4: queue overlay HSET for this unit's OOB region.
        _overlay_updates[oob_region_id] = host_id
        _written_units += 1
        _written_bufs += len(bucket)
        _written_bytes += total

    _t_write = _time_mod.perf_counter()

    # 4. Free OOB regions for units that have been dropped entirely.
    live_uids = set(manifest.units.keys()) | set(saved_units.keys())
    for region_id in list(regions.keys()):
        if region_id >= 0:
            continue
        uid = -region_id - 1
        if uid not in live_uids:
            _ray_call(
                actor_handle, "pool_free_region", session_id, region_id,
            )
            _n_free_rpc += 1

    shared.deferred_oob.clear()
    # Phase 4: HSET pool_owner overlay for OOB regions. Single pipeline.
    if _overlay_updates:
        from looseleaf_backend.arena_actor import pool_owner_hset
        pool_owner_hset(redis_client, session_id, _overlay_updates)
    _t_end = _time_mod.perf_counter()

    # L1 — OOB pool flush aggregate.
    dlog(
        level=1, depth=2, tag="POOL-OOB",
        msg=(
            f"sid={session_id} "
            f"bucket={(_t_bucket - _t0)*1000:.0f}ms "
            f"regions_rpc={(_t_regions_rpc - _t_bucket)*1000:.0f}ms "
            f"write={(_t_write - _t_regions_rpc)*1000:.0f}ms "
            f"cleanup={(_t_end - _t_write)*1000:.0f}ms "
            f"total={(_t_end - _t0)*1000:.0f}ms "
            f"units={_written_units} bufs={_written_bufs} "
            f"bytes={_written_bytes} orphan={_n_orphan} "
            f"rpc=alloc{_n_alloc_rpc}+free{_n_free_rpc}+regions1"
        ),
    )


def _align(offset: int, align: int) -> int:
    """Round up offset to the next multiple of align."""
    rem = offset % align
    return offset + (align - rem) if rem else offset


@dataclass
class SemanticRestoreResult:
    """Result of restore_semantic_units."""
    globals_dict: dict[str, object]
    restored_roots: dict[tuple[int, str], object]  # (unit_id, root_name) → obj
    units_restored: int
    units_skipped: int
    gpu_sid_storages: dict[int, object] = dataclasses.field(default_factory=dict)  # sid → UntypedStorage
    # Cold-module feedback for the zygote tree (pre-import scan removed;
    # this stays wired but is always empty now).
    cold_preimport_modules: list[str] = dataclasses.field(default_factory=list)
    # (module, name) pairs whose find_class took >10ms during this restore.
    # Aggregated across all per-unit unpicklers. Surfaced to gpu_worker which
    # appends them to the existing _report_packages_to_tree feedback so the
    # zygote tree can grow a node with these classes pre-imported. Covers
    # transitive classes the user never declared (e.g., bitsandbytes.nn.Linear4bit
    # reachable through a transformers 4bit model).
    discovered_classes: list[tuple[str, str]] = dataclasses.field(default_factory=list)
    # OOB arena mmap — kept alive so restored pa.Table/np.ndarray buffers
    # that point into it stay valid through session use.  None if the
    # session has no oob_arena.bin.
    oob_arena_mmap: object = None
    # Units whose restore was partial (some root_names missing from the
    # unpickled payload). The save path skips their refs_only re-pickle
    # so the previous consistent blob is not overwritten (FU-B guard).
    restore_failed_uids: set = dataclasses.field(default_factory=set)


def restore_semantic_units(
    manifest: "PersistenceManifest",
    min_vars: set[str],
    var_store: "VariableStore | None" = None,
    gpu_device: str | torch.device = "cuda:0",
    shm_dir: str = "",
    object_store: object | None = None,
    session_key: str = "",
    self_host_id: str | None = None,
    registry: object | None = None,
) -> SemanticRestoreResult:
    """Restore semantic units in dependency order (docs/design/08 §3.5).

    Steps:
    1. Required unit closure: min_vars → find units → walk imports
       (RootRef → unit, ObjRef(xid) → the row's owner) → closure
    2. Topo sort: Kahn's algorithm on unit DAG
    3. Per-unit restore (in topo order):
       - Checkpoint: arena_load_storages(filter_sids=owned_sids) + unpickle
       - Ray: ray.get(blob_ref) + unpickle
       ObjRef(xid) resolves to the object anchored on this worker for
       that xid (the owner was restored earlier in topo order).
    4. After unpickle: the unit's unpickler memo becomes its anchored
       segment on this worker; xid rows it owns are (re)anchored.
    """
    from looseleaf_backend.segments import REGISTRY
    from looseleaf_backend.unit_pickler import (
        unpickle_semantic_unit,
        SidResolver,
    )

    _t0 = _time_mod.perf_counter()
    if registry is None:
        registry = REGISTRY
    registry.prune(session_key, set(manifest.units))
    _rows_by_owner: dict[int, list[tuple[int, int]]] = {}
    for _xid, _row in manifest.xids.items():
        _rows_by_owner.setdefault(_row[0], []).append((_xid, _row[1]))

    def _resolve_objref(xid: int) -> object:
        obj = registry.anchored(session_key, xid)
        if obj is None:
            import pickle as _pickle
            raise _pickle.UnpicklingError(
                f"ObjRef({xid}) unresolvable on this worker: row="
                f"{manifest.xids.get(xid)} (owner not restored, stale row "
                f"idx, or tombstoned — the owner dropped the object)"
            )
        return obj

    # 1. Required unit closure
    required_uids = _compute_unit_closure(manifest, min_vars)
    total_units = len(manifest.units)
    units_skipped = total_units - len(required_uids)

    # Directly needed = units that contain min_vars
    directly_needed: set[int] = set()
    _missing_from_manifest: list[str] = []
    for name in min_vars:
        uid = manifest.root_to_unit.get(name)
        if uid is not None:
            directly_needed.add(uid)
        else:
            _missing_from_manifest.append(name)
    if _missing_from_manifest:
        # L0 — surface "requested ref not in manifest" before closure.
        # This means root_to_unit never registered the name (cell that
        # was supposed to define it didn't save, or save dropped it).
        dlog(
            level=0, depth=1, tag="RESTORE-DEBUG",
            msg=(
                f"MISSING-FROM-MANIFEST min_vars={list(min_vars)} "
                f"not_in_root_to_unit={_missing_from_manifest}"
            ),
        )

    # 2. Topo sort
    sorted_uids = _topo_sort_units(manifest, required_uids)
    _t_topo = _time_mod.perf_counter()

    # Hoisted from the OOB arena init below: the closure-prefetch
    # fallback right after this needs ``_restore_sid``, and Python's
    # function-scope rule turns the later ``_restore_sid = ...`` into
    # an UnboundLocalError if we read the name first.
    _restore_sid = ""
    if var_store is not None and shm_dir:
        try:
            _restore_sid = _session_from_shm(shm_dir)
        except Exception:
            _restore_sid = ""

    # Phase 5: dispatcher kickoff (``_maybe_kickoff_pool_pull``) is
    # authoritative for cross-host OOB transport via per-region pool
    # pull; the legacy worker-side closure prefetch is gone.

    # 4. Pre-load arena storages for skippable units into SidResolver.
    #    Arena is a flat mmap — no dependency on any unit's unpickle state.
    import gc as _gc
    _gc_was_enabled = _gc.isenabled()
    _gc.disable()
    try:

        restored_roots: dict[tuple[int, str], object] = {}
        restore_failed_uids: set = set()
        globals_dict: dict[str, object] = {}
        all_gpu_sid_storages: dict[int, object] = {}

        # ARENA_POOL_DESIGN Phase 3: when the pool path is enabled and the
        # worker has attached to it, equip the SidResolver with an
        # arena_loader closure so ExternalRef misses against blob-skipped
        # units pull bytes straight from the pool slice instead of the
        # legacy on-disk arena. Closure is None on flag-off; resolver
        # treats it as a cache miss and the existing fallback fires.
        _arena_loader = None
        _pool_on_restore = (
            var_store is not None
            and var_store._is_pool_attached()
            and bool(_restore_sid)
        )
        _pool_actor = None
        _pool_regions: dict[int, tuple[int, int]] | None = None
        if _pool_on_restore:
            # ARENA_POOL_DESIGN Phase 4 strict-fail guard.
            #
            # By the time we enter restore_semantic_units on a worker, the
            # dispatcher's ``_maybe_kickoff_pool_pull`` (or its hot-path
            # equivalent fired from /prefetch) should have moved every
            # foreign-host region into this host's pool. The overlay
            # (``looseleaf:session:{sid}:pool_owner``) records the current
            # owner of every region; manifest's ``arena_host`` /
            # ``oob_host`` are the immutable origin fallback.
            #
            # Reading the overlay first + falling back to manifest origin
            # mirrors the dispatcher's closure-walk logic, so the worker
            # sees the same view of "who owns what". If anything is still
            # foreign here, kickoff failed or the manifest/overlay are
            # inconsistent — strict-fail surfaces it instead of producing
            # silent corruption (e.g. inventing a local slice that doesn't
            # have the right bytes).
            try:
                from looseleaf_backend.arena_actor import (
                    pool_owner_hgetall,
                )
                from looseleaf_backend.runtime import (
                    get_runtime as _get_runtime_for_overlay,
                )
                try:
                    _runtime = _get_runtime_for_overlay()
                    _state_store = getattr(_runtime, "_state_store", None)
                except Exception:
                    _state_store = None
                _redis_for_overlay = (
                    getattr(_state_store, "_redis", None)
                    if _state_store is not None else None
                )
                _overlay = pool_owner_hgetall(
                    _redis_for_overlay, _restore_sid,
                ) if _restore_sid else {}
            except Exception as _exc:
                LOGGER.info(
                    "pool restore: overlay HGETALL failed sid=%s err=%s "
                    "(falling back to manifest origin host)",
                    _restore_sid, _exc,
                )
                _overlay = {}

            # Closure-aligned guard: only check units we actually intend
            # to restore THIS round. Phase 4's kickoff is closure-prefetch
            # by design — non-closure units stay on their origin host and
            # we never read their bytes here. Walking all manifest.units
            # would false-positive on units that aren't needed for this
            # cell and happen to live elsewhere.
            for _uid in required_uids:
                _e = manifest.units.get(_uid)
                if _e is None:
                    continue
                _gpu_rid = int(_uid)
                _oob_rid = -int(_uid) - 1
                _gpu_owner = _overlay.get(_gpu_rid) or _e.arena_host
                _oob_owner = _overlay.get(_oob_rid) or _e.oob_host
                _has_gpu = bool(_e.arena_layout)
                _has_oob = bool(_e.oob_range and _e.oob_range[1] > _e.oob_range[0])
                _foreign_gpu = (
                    _has_gpu and _gpu_owner and self_host_id
                    and _gpu_owner != self_host_id
                )
                _foreign_oob = (
                    _has_oob and _oob_owner and self_host_id
                    and _oob_owner != self_host_id
                )
                if _foreign_gpu or _foreign_oob:
                    raise RuntimeError(
                        f"pool restore inconsistency: unit {_uid} foreign "
                        f"on this host. arena_owner={_gpu_owner!r} "
                        f"oob_owner={_oob_owner!r} self={self_host_id!r} "
                        f"— dispatcher kickoff should have pulled these "
                        f"before /run. Bailing rather than producing silent "
                        f"corruption."
                    )
            try:
                from looseleaf_backend.arena_actor import (
                    get_arena_actor,
                )
                _pool_actor = (
                    get_arena_actor(self_host_id) if self_host_id else None
                )
                if _pool_actor is not None:
                    _arena_loader = _build_pool_arena_loader(
                        var_store=var_store, manifest=manifest,
                        session_id=_restore_sid, actor_handle=_pool_actor,
                        sid_devices=manifest.sid_devices,
                        gpu_device=gpu_device,
                    )
                    _pool_regions = _ray_call(
                        _pool_actor, "pool_regions_for_session",
                        _restore_sid,
                    )
            except Exception as _exc:
                LOGGER.info(
                    "pool arena_loader init failed sid=%s err=%s "
                    "(falling back to non-pool resolve)",
                    _restore_sid, _exc,
                )
                _pool_actor = None
                _pool_regions = None

        sid_resolver = SidResolver(arena_loader=_arena_loader)

        # docs/design/08 §Wave-2, 2.4: one canonical tensor/Parameter cache for
        # the whole restore, so a storage shared across units (e.g. a model
        # parameter referenced by an optimizer) rebuilds to a single object.
        _canonical_tensors: dict = {}

        # 2.5 pre-load: SIDs a unit *references* (does not own) live in another
        # unit's region — possibly a unit outside the unpickle closure (region
        # closure > unit closure). Load every referenced SID up front, from its
        # owner's session-wide arena layout, so unpickle order is irrelevant and
        # the owner's blob is never pulled. (Pool per-unit slices are still
        # loaded per unit below; the referenced set is the cross-unit remainder.)
        if var_store is not None and shm_dir and _restore_sid:
            _referenced: set[int] = set()
            for _uid in sorted_uids:
                _re = manifest.units.get(_uid)
                if _re is not None and _re.referenced_sids:
                    _referenced.update(_re.referenced_sids)
            if _referenced:
                try:
                    _pre: dict[int, torch.UntypedStorage] = {}
                    if _pool_on_restore and _arena_loader is not None:
                        # Pool path: the referenced SID lives in its owner's pool
                        # region — possibly a unit outside the unpickle closure.
                        # ``_arena_loader`` indexes every unit's arena_layout and
                        # DMAs from the owner's region directly.
                        for _s in _referenced:
                            _st = _arena_loader(_s)
                            if _st is not None:
                                _pre[_s] = _st
                    # Pool-only: a referenced SID the pool loader could not resolve
                    # is a genuine miss (its owner region was not pulled to this
                    # host). It surfaces below as RESTORE-REF-PRELOAD-MISS and then
                    # as a hard unpickle failure — no on-disk arena fallback.
                    if _pre:
                        all_gpu_sid_storages.update(_pre)
                        manifest.live_storages.update(_pre)
                        sid_resolver.add_loaded_storages(_pre)
                        dlog(
                            level=1, depth=1, tag="RESTORE-REF-PRELOAD",
                            msg=(
                                f"preloaded {len(_pre)}/{len(_referenced)} referenced "
                                f"SIDs (region closure, pool={_pool_on_restore})"
                            ),
                        )
                    if len(_pre) < len(_referenced):
                        dlog(
                            level=0, depth=1, tag="RESTORE-REF-PRELOAD-MISS",
                            msg=(
                                f"{len(_referenced) - len(_pre)} referenced SIDs "
                                f"unresolved: {sorted(set(_referenced) - set(_pre))} "
                                "(owner region not on this host? cross-host region "
                                "closure needed)"
                            ),
                        )
                except Exception as _exc:
                    dlog(
                        level=0, depth=1, tag="RESTORE-REF-PRELOAD-FAIL",
                        msg=f"{type(_exc).__name__}: {_exc}",
                    )

        # OOB is pool-only: per-unit OOB slices are transported per-region and
        # read via ``entry.oob_layout`` + ``_pool_regions`` below (restored
        # buffers point into the host-pool mmap, kept alive by the store). The
        # legacy session-wide ``oob_arena.bin`` single-file path was removed with
        # the on-disk arena; ``oob_arena_mmap`` stays as an always-None field on
        # SemanticRestoreResult for wire compatibility.
        oob_arena_mmap = None

        # Phase 3 Method X worker-side closure prefetch: before the unit
        # loop, ask our local actor to batch-pull every foreign buffer in
        # the closure ONE TCP per source host. Matches the dispatcher-side
        # ``prefetch_oob_closure`` so notebooks that jump straight to /run
        # without a /prefetch (programmatic execution, page reload that
        # skipped prefetch, etc.) still get batched transfer instead of
        # per-buffer inline pulls in the unit loop.
        #
        # Idempotent: if the dispatcher already called this, the actor
        # returns ``cached`` for every entry, no new network happens.
        # Failure degrades to per-unit ``_prefetch_foreign_oob_ranges``
        # tucked inside the loop below.

        _blob_load_ms = 0.0
        _arena_dma_ms = 0.0
        _unpickle_ms = 0.0
        _n_ckpt_restored = 0
        _n_ray_restored = 0
        _n_sids_loaded = 0
        _n_blob_skipped = 0
        _all_cold_modules: list[str] = []
        # Aggregated (module, name) pairs whose find_class took >10ms across all
        # per-unit unpicklers. Shipped to the zygote tree via gpu_worker after
        # restore finishes.
        _discovered_classes: list[tuple[str, str]] = []

        # 5. Per-unit restore (in topo order)
        for uid in sorted_uids:
            entry = manifest.units.get(uid)
            if entry is None:
                continue

            _t_blob0 = _time_mod.perf_counter()
            blob = _load_unit_blob(entry, var_store, manifest, gpu_device, shm_dir, object_store, session_key)
            _unit_blob_ms = (_time_mod.perf_counter() - _t_blob0) * 1000
            _blob_load_ms += _unit_blob_ms
            if blob is None:
                # Every unit in ``sorted_uids`` is in the restore closure and
                # needs its blob (its roots, or the objects behind its xid
                # rows). A None blob here means the load actually
                # failed — checkpoint file missing, ``object_store.get``
                # timed out, ref-store actor lost the pin, etc. Silently
                # ``continue`` produces an empty ``globals_dict`` for the
                # affected roots, the user's downstream cell hits a
                # NameError, and the trail back to "blob load failed
                # 25 s ago" is multiple layers removed. Fail loudly.
                raise RuntimeError(
                    f"semantic-unit blob load returned None: "
                    f"uid={uid} backend={entry.backend} "
                    f"blob_ref={entry.blob_ref!r} "
                    f"roots={entry.root_names} "
                    f"session_key={session_key!r} "
                    f"elapsed_ms={_unit_blob_ms:.1f} "
                    f"(checkpoint: file may be missing on this host; "
                    f"ray: object_store.get timed out — check that save "
                    f"and restore use the same session_key, and that the "
                    f"ref-store actor still pins the unit)"
                )
            if _unit_blob_ms > 10:
                # L2 — blob_load milestone before unpickle starts.
                # The per-unit summary line at the end of the loop carries
                # blob_load + unpickle + arena_dma in one consolidated
                # ``[UNIT] uid=X ... blob_load=Xms`` message; this early
                # one is rare-debug only (wedged unpickle / hang
                # diagnosis) where you want to see "blob arrived, now
                # spinning in unpickle".
                dlog(
                    level=2, depth=3, tag="UNIT-BLOB-ARRIVED",
                    msg=(
                        f"uid={uid} blob_load={_unit_blob_ms:.1f}ms "
                        f"backend={entry.backend} roots={entry.root_names}"
                    ),
                )

            # Load storages for checkpoint units
            loaded_storages: dict[int, torch.UntypedStorage] = {}
            _t_arena0 = _time_mod.perf_counter()
            # docs/design/08 §Wave-2, 2.4: never reload a SID already in the
            # shared cache (e.g. preloaded as another unit's referenced SID) —
            # a second storage object would split the canonical identity.
            _owned_to_load = [
                s for s in (entry.owned_sids or []) if s not in all_gpu_sid_storages
            ] if entry.owned_sids else []
            if entry.backend == "checkpoint" and entry.owned_sids and var_store is not None:
                _restore_sid = _session_from_shm(shm_dir)
                # ARENA_POOL_DESIGN Phase 3: load this unit's owned SIDs from its
                # per-unit pool slice. Pool-only (flag-day): a checkpoint unit with
                # owned SIDs must have a pool region — there is no on-disk arena
                # fallback. A missing slice is a hard inconsistency, not a silent
                # degrade to stale bytes.
                if not (
                    _pool_on_restore and entry.arena_layout
                    and _pool_regions is not None and uid in _pool_regions
                ):
                    raise RuntimeError(
                        f"pool restore inconsistency: checkpoint unit {uid} owns "
                        f"SIDs but has no pool region (pool_on_restore="
                        f"{_pool_on_restore}, arena_layout={bool(entry.arena_layout)}, "
                        f"in_regions={_pool_regions is not None and uid in _pool_regions}). "
                        "Dispatcher kickoff should have pulled it before /run."
                    )
                slice_offset, slice_size = _pool_regions[uid]
                loaded_storages = var_store.arena_load_per_unit_pool(
                    session_id=_restore_sid, unit_id=uid,
                    arena_layout=entry.arena_layout,
                    sid_devices=manifest.sid_devices,
                    owned_sids=_owned_to_load,
                    slice_offset=slice_offset, slice_size=slice_size,
                )
                if loaded_storages:
                    _n_sids_loaded += len(loaded_storages)
                    all_gpu_sid_storages.update(loaded_storages)
                    manifest.live_storages.update(loaded_storages)
                    sid_resolver.add_loaded_storages(loaded_storages)
                _n_ckpt_restored += 1
            else:
                _n_ray_restored += 1
            _arena_dma_ms += (_time_mod.perf_counter() - _t_arena0) * 1000

            # Pre-import disabled and its scan helper removed: pickletools.genops
            # over a 10MB blob cost ~1200ms, far above the cold-import savings
            # (~5ms). find_class handles cold modules on-the-fly during unpickle.
            # The counters stay wired (always zero) for the timing dlog below.
            _n_preimported = 0
            _preimport_ms = 0.0

            # Merge skipped units' storages so parent persistent_load("storage", sid)
            # can resolve SIDs owned by blob-skipped units.
            merged_storages = {**all_gpu_sid_storages, **loaded_storages}

            # Build this unit's OOB buffer list. Phase 5: each unit's
            # ``oob_layout`` maps buf_idx → (offset, size) within its OOB
            # pool slice. The pool path below uses ``entry.oob_layout``
            # directly; ``oob_arena_mmap`` (when present) is the legacy
            # single-file fallback.
            _unit_oob_buffers: list | None = None
            _oob_range = getattr(entry, "oob_range", None)
            # L2 — per-unit OOB gate state. ``has_pool_region`` is the
            # Phase 5 signal for whether the unit's OOB buffers can be
            # served from the pool; absent it, the unit falls back to
            # the legacy ``oob_arena_mmap`` if present, else None.
            if _oob_range:
                dlog(
                    level=2, depth=3, tag="OOB-UNIT-GATE",
                    msg=(
                        f"uid={uid} oob_range={_oob_range} "
                        f"has_pool_region={(_pool_regions is not None and (-uid - 1) in _pool_regions)} "
                        f"has_legacy_mmap={oob_arena_mmap is not None}"
                    ),
                )
            # ARENA_POOL_DESIGN Phase 3: per-unit OOB buffers come from the
            # pool's OOB region (region_id = -unit_id - 1) rather than the
            # session-wide oob_arena.bin. The cross-host guard above
            # prevents foreign-host OOB on the pool path.
            if (
                _pool_on_restore and entry.oob_layout
                and _pool_regions is not None
                and (-uid - 1) in _pool_regions
                and _oob_range
            ):
                _oob_slice_off, _oob_slice_size = _pool_regions[-uid - 1]
                _pool_oob_storage = var_store.pool_slice_storage(
                    _oob_slice_off, _oob_slice_size,
                )
                _pool_oob_view = memoryview(
                    (ctypes.c_ubyte * _oob_slice_size).from_address(
                        var_store._pool_addr + _oob_slice_off,
                    ),
                ).cast("B")
                _unit_oob_buffers = []
                _start, _end = _oob_range
                for _buf_idx in range(_start, _end):
                    _ol = entry.oob_layout.get(_buf_idx)
                    if _ol is None:
                        raise RuntimeError(
                            f"pool OOB: buf_idx={_buf_idx} absent from "
                            f"unit {uid} oob_layout"
                        )
                    _o, _n = _ol
                    _unit_oob_buffers.append(_pool_oob_view[_o:_o + _n])
            elif _oob_range:
                # Fall-through diag: the if-block above requires ALL of
                # (_pool_on_restore, entry.oob_layout, _pool_regions is not None,
                # (-uid - 1) in _pool_regions, _oob_range). Identify which one
                # failed so the failure mode is actionable instead of the
                # misleading "pre-Phase 5" assumption.
                _diag = {
                    "pool_on_restore": bool(_pool_on_restore),
                    "oob_layout_set": bool(entry.oob_layout),
                    "pool_regions_fetched": _pool_regions is not None,
                    "region_in_pool": (
                        (-uid - 1) in _pool_regions
                        if _pool_regions is not None else False
                    ),
                    "oob_range": _oob_range,
                }
                raise RuntimeError(
                    f"unit {uid}: oob restore failed; conditions={_diag} "
                    f"(if pool_on_restore=False → pool not attached on this "
                    f"worker; if pool_regions_fetched=False → actor RPC failed; "
                    f"if region_in_pool=False → actor lost the region "
                    f"(restart desync); if oob_layout_set=False → save path "
                    f"didn't write layout, true pre-Phase 5 or save bug)"
                )

            # Unpickle with ObjRef resolution
            _t_unpickle0 = _time_mod.perf_counter()
            unit_data, unpickler = unpickle_semantic_unit(
                blob, merged_storages, shm_dir, gpu_device,
                restored_roots=restored_roots,
                resolve_objref=_resolve_objref,
                oob_buffers=_unit_oob_buffers,
                canonical=_canonical_tensors,
            )
            _unit_unpickle_ms = (_time_mod.perf_counter() - _t_unpickle0) * 1000
            _unpickle_ms += _unit_unpickle_ms
            # Collect this unit's slow find_class pairs for later zygote ship.
            _unit_slow = getattr(unpickler, "_slow_classes", None)
            if _unit_slow:
                _discovered_classes.extend(_unit_slow)
            # L1 — per-unit restore summary, child of [RESTORE start].
            # Replaces the old [SEMANTIC-UNIT-RESTORE-DETAIL] tag —
            # consolidated to [UNIT] which is also used on the save
            # side to keep the convention symmetric. The L2 children
            # below ([UNPICKLE-DETAIL] in unit_pickler.py +
            # [FIND-CLASS-SLOW] inside) carry the
            # ``why was unpickle slow?`` deep-dive.
            # No time threshold: LEVEL=1 is already an explicit opt-in
            # to per-unit detail, and a fast (<10ms) unit is still a
            # data point a per-var analysis needs (unit ≈ var modulo
            # same-cell aliases). Symmetric with save side.
            dlog(
                level=1, depth=2, tag="UNIT",
                msg=(
                    f"uid={uid} backend={entry.backend} "
                    f"roots={entry.root_names} blob={len(blob)}B "
                    f"sids={len(loaded_storages)} "
                    f"preimport={_preimport_ms:.1f}ms(n={_n_preimported}) "
                    f"unpickle={_unit_unpickle_ms:.1f}ms"
                ),
            )

            # Populate globals_dict with unit roots
            _populated: list[str] = []
            _missing_in_data: list[str] = []
            if isinstance(unit_data, dict):
                for name in entry.root_names:
                    if name in unit_data:
                        obj = unit_data[name]
                        globals_dict[name] = obj
                        restored_roots[(uid, name)] = obj
                        _populated.append(name)
                    else:
                        _missing_in_data.append(name)
            else:
                _missing_in_data = list(entry.root_names)
            if _missing_in_data:
                # L0 — unit unpickled OK but some root_names weren't in
                # the resulting dict. Means the pickle payload didn't
                # include those names (save-side missed them) or the
                # unpickled object isn't a dict at all (unit_data type
                # mismatch).
                restore_failed_uids.add(uid)
                dlog(
                    level=0, depth=2, tag="RESTORE-DEBUG",
                    msg=(
                        f"UNIT-PARTIAL uid={uid} roots={entry.root_names} "
                        f"populated={_populated} missing_in_data={_missing_in_data} "
                        f"unit_data_type={type(unit_data).__name__}"
                    ),
                )

            # Anchor this unit's memo as its segment on this worker (discovery
            # for future saves) and (re)anchor the xid rows it owns so later
            # consumers in this restore — and future saves — resolve them.
            registry.replace_from_unpickler(session_key, uid, unpickler)
            _owned_rows = _rows_by_owner.get(uid)
            if _owned_rows:
                from looseleaf_backend._memo_ext import batch_unpickler_memo_get
                _got = batch_unpickler_memo_get(
                    unpickler.memo, [idx for _, idx in _owned_rows],
                )
                _missing_rows = []
                for _xid, _idx in _owned_rows:
                    if _idx in _got:
                        registry.anchor(session_key, _xid, _got[_idx])
                    else:
                        _missing_rows.append((_xid, _idx))
                if _missing_rows:
                    dlog(
                        level=0, depth=2, tag="RESTORE-DEBUG",
                        msg=(
                            f"XID-ROW-STALE uid={uid} roots={entry.root_names} "
                            f"rows={_missing_rows}: memo idx not in this blob"
                        ),
                    )

        _t_end = _time_mod.perf_counter()

    finally:
        # Always re-enable GC even if serialization/restore raises,
        # else a forked worker keeps GC off for its whole lifetime.
        if _gc_was_enabled:
            _gc.enable()

    # L0 — phase boundary [RESTORE end] aggregate. The matching
    # [RESTORE start] is emitted by gpu_worker._do_semantic_restore
    # at the call site (after migration of #29). For now [t+?] will
    # show because cell_start() isn't yet called per-cell — that
    # arrives with #29.
    dlog(
        level=0, depth=1, tag="RESTORE",
        msg=(
            f"end "
            f"topo={(_t_topo - _t0)*1000:.1f}ms "
            f"blob_load={_blob_load_ms:.1f}ms "
            f"arena_dma={_arena_dma_ms:.1f}ms "
            f"unpickle={_unpickle_ms:.1f}ms "
            f"total={(_t_end - _t0)*1000:.1f}ms "
            f"units={_n_ckpt_restored}ckpt+{_n_ray_restored}ray "
            f"closure_skipped={units_skipped} "
            f"sids_loaded={_n_sids_loaded} "
            f"vars={len(globals_dict)} "
            f"segments={registry.n_entries(session_key)} "
            f"anchored={registry.n_anchors(session_key)}"
        ),
    )

    # L0 — surface min_vars-vs-globals discrepancy after restore. If
    # any requested ref is missing from globals_dict, the worker will
    # NameError on first reference in exec. Identifies which specific
    # ref dropped (vs the noisy ``vars=N`` count alone).
    _final_missing = [n for n in min_vars if n not in globals_dict]
    if _final_missing:
        dlog(
            level=0, depth=1, tag="RESTORE-DEBUG",
            msg=(
                f"FINAL-MISSING-VARS requested={list(min_vars)} "
                f"got={sorted(globals_dict.keys())} "
                f"missing={_final_missing}"
            ),
        )

    return SemanticRestoreResult(
        globals_dict=globals_dict,
        restored_roots=restored_roots,
        units_restored=len(sorted_uids),
        units_skipped=units_skipped,
        gpu_sid_storages=all_gpu_sid_storages,
        cold_preimport_modules=_all_cold_modules,
        discovered_classes=_discovered_classes,
        oob_arena_mmap=oob_arena_mmap,
        restore_failed_uids=restore_failed_uids,
    )


def _compute_unit_closure(
    manifest: "PersistenceManifest",
    min_vars: set[str],
) -> set[int]:
    """Compute transitive closure of required units from min_vars."""
    required: set[int] = set()
    worklist: list[int] = []

    for name in min_vars:
        uid = manifest.root_to_unit.get(name)
        if uid is not None and uid not in required:
            required.add(uid)
            worklist.append(uid)

    while worklist:
        uid = worklist.pop()
        entry = manifest.units.get(uid)
        if entry is None:
            continue
        for imp in entry.imports:
            dep_uid = manifest.import_target(imp)
            if dep_uid is not None and dep_uid not in required:
                required.add(dep_uid)
                worklist.append(dep_uid)

    return required


def _compute_region_closure(
    manifest: "PersistenceManifest",
    min_vars: set[str],
) -> set[int]:
    """Unit closure ∪ owners of any SID *referenced* by a closure unit
    (docs/design/08 §Wave-2, 2.5).

    The extra owners are NOT unpickled — only their arena regions must be
    present, so a consumer (e.g. an optimizer referencing a model's
    parameter storages) can DMA the bytes without the owner's blob. Used
    where regions are *fetched* (cross-host pull, foreign-host guard), never
    for the unpickle set.
    """
    units = _compute_unit_closure(manifest, min_vars)
    owner_of = manifest.sid_owner_index()
    extra: set[int] = set()
    for uid in units:
        entry = manifest.units.get(uid)
        if entry is None or not entry.referenced_sids:
            continue
        for sid in entry.referenced_sids:
            owner = owner_of.get(sid)
            if owner is not None:
                extra.add(owner)
    return units | extra


def _topo_sort_units(
    manifest: "PersistenceManifest",
    required_uids: set[int],
) -> list[int]:
    """Topological sort (Kahn's algorithm) on unit DAG."""
    from collections import deque

    in_degree: dict[int, int] = {uid: 0 for uid in required_uids}
    successors: dict[int, list[int]] = {uid: [] for uid in required_uids}

    for uid in required_uids:
        entry = manifest.units.get(uid)
        if entry is None:
            continue
        seen_deps: set[int] = set()
        for imp in entry.imports:
            dep_uid = manifest.import_target(imp)
            if dep_uid is None or dep_uid not in required_uids or dep_uid in seen_deps:
                continue
            seen_deps.add(dep_uid)
            in_degree[uid] += 1
            successors[dep_uid].append(uid)

    queue = deque(uid for uid, deg in in_degree.items() if deg == 0)
    result: list[int] = []
    while queue:
        uid = queue.popleft()
        result.append(uid)
        for succ in successors.get(uid, []):
            in_degree[succ] -= 1
            if in_degree[succ] == 0:
                queue.append(succ)

    # Cycle detection: any required uid stuck at in_degree > 0 is in
    # a cycle. Kahn's would otherwise silently return a partial
    # ``result`` and the missing units would never be restored, then
    # something else's pickle stream would fail far downstream with
    # ``RootRef(X, 'name') not found in restored_roots``. Fail-fast
    # here with the cycle members + their imports so the cause is
    # obvious. Save-side ``_check_cycles`` over manifest+saved_units
    # should catch this earlier; this is the last-line defense.
    if len(result) != len(required_uids):
        unsorted = required_uids - set(result)
        details: list[str] = []
        for uid in sorted(unsorted):
            entry = manifest.units.get(uid)
            if entry is None:
                details.append(f"  uid={uid} (entry missing from manifest)")
                continue
            imp_uids = [manifest.import_target(i) for i in entry.imports]
            details.append(
                f"  uid={uid} roots={entry.root_names} "
                f"backend={entry.backend} imports→{imp_uids}"
            )
        raise RuntimeError(
            f"Restore topo sort: imports graph contains a cycle; "
            f"{len(unsorted)} of {len(required_uids)} required unit(s) "
            f"could not be ordered. Save-side _check_cycles missed it "
            f"— likely a cross-cell cycle (e.g. base_model ↔ trainer "
            f"via singleton-induced ObjRef edge). Cycle members:\n"
            + "\n".join(details)
        )

    return result


def _load_unit_blob(
    entry: "SemanticUnitEntry",
    var_store: "VariableStore | None",
    manifest: "PersistenceManifest",
    gpu_device: str | torch.device,
    shm_dir: str,
    object_store: object | None = None,
    session_key: str = "",
) -> bytes | None:
    """Load unit blob from disk or Ray."""
    if entry.blob_ref is None:
        return None

    if entry.backend == "checkpoint":
        try:
            with open(entry.blob_ref, "rb") as f:
                return f.read()
        except FileNotFoundError:
            return None
    elif entry.backend == "ray":
        if object_store is None:
            raise RuntimeError("object_store required for ray-backend unit restore")
        # Pin key must match ``_store_blob``'s save-side formula
        # **unconditionally** — that callsite uses
        # ``f"{session_key}:su:unit:{uid}:g{gen}"`` with no falsy fallback,
        # so an empty ``session_key`` still pins under
        # ``":su:unit:N"``. Earlier this branch had
        # ``if session_key else None`` which short-circuited to a
        # ``None`` lookup key when ``session_key`` was empty, making
        # the actor's L1 lookup miss; ``RayObjectStore.get`` then
        # fell back to L2 ``ObjectRef.from_hex(...)`` which times out
        # on a remote host because the underlying object isn't
        # fetchable by hex alone. Asymmetric formulas across save /
        # restore are always wrong; remove the special case.
        pin_key = f"{session_key}:su:unit:{entry.unit_id}:g{entry.gen}"
        return object_store.get(entry.blob_ref, pin_key=pin_key)
    return None


def _session_from_shm(shm_dir: str) -> str:
    """Extract session_id from shm_dir path."""
    return os.path.basename(shm_dir)
