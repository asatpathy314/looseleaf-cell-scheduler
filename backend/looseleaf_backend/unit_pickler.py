# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""Semantic unit pickler with RootRef + ObjRef(xid) emission.

One pickler, ``UnitPickler(CheckpointPickler)``, used for every unit
on both workers: SID interception for tensors, RootRef for other units'
roots, and ``ObjRef(xid)`` for shared interior objects discovered through
the anchored memo segments (docs/design/08 §3.1, §3.4).

One unpickler, ``UnitUnpickler(CheckpointUnpickler)``: resolves
RootRef from ``restored_roots`` and ObjRef through a caller-supplied
``resolve_objref(xid)`` (the registry's anchors).
"""
from __future__ import annotations

import io
import pickle
import sys
from typing import Any

from looseleaf_backend._log import dlog

try:
    import cloudpickle
except ModuleNotFoundError:
    from ray import cloudpickle  # bundled with Ray
import torch

from looseleaf_backend.checkpoint import (
    CheckpointUnpickler,
    CheckpointPickler,
    SharedPicklerState,
    _UNPICKLABLE_TYPES,
)
from looseleaf_backend.manifest import ObjRef, RootRef


def _no_xid_types() -> tuple[type, ...]:
    """Types that never get an xid (docs/design/08 §3.4 ③): immutables
    (copy ≡ ref) and interned / constructor-cached singleton families —
    an xid edge to ``torch.device('cuda')`` would pull an unrelated owner
    into a consumer's restore closure. Checked with ``isinstance`` at hit
    time, so subclasses (enum members, pyarrow types) are covered."""
    import enum
    import re
    import types as _types
    out: list[type] = [
        str, bytes, int, float, bool, complex, type(None), tuple, frozenset,
        type, _types.FunctionType, _types.BuiltinFunctionType,
        _types.MethodType, _types.ModuleType, enum.Enum, re.Pattern,
        torch.device, torch.dtype, torch.layout, torch.memory_format,
    ]
    try:
        import numpy as _np
        out.append(_np.dtype)
    except Exception:
        pass
    try:
        import pyarrow as _pa
        out.extend([_pa.DataType, _pa.Field, _pa.Schema])
    except Exception:
        pass
    return tuple(out)


_NO_XID_TYPES: tuple[type, ...] = _no_xid_types()

# Root types excluded from ``known_roots`` (RootRef emission). CPython
# interns small ints, short strs, None/True/False: a root ``yy = 3`` shares
# ``id`` with every other 3 in the process, so any unit whose pickle
# metadata contains a 3 would bake ``RootRef(uid_yy, "yy")`` into its
# blob — and fail to restore once ``yy`` is redefined and its uid removed.
# Kept OUT of this filter: tuple/frozenset/bytes/complex (runtime-
# allocated — an id match is real sharing) and type/module/function/enum/
# torch.device (cached by qualname or singleton tables — unrelated values
# never collide).
_INTERN_PRONE_ROOT_TYPES: tuple[type, ...] = (
    int, bool, type(None), str, float,
)

# The C extension is a hard requirement — deployment mandates it and there
# is no Python fallback (docs/design/08 §9). Importing ``_memo_ext`` builds
# ``_memo_ext_impl.so`` on demand; any failure raises ImportError naming the
# build command. A pure-Python persistent_id would be ~10x slower on objects
# with many internal nodes, so a reliability fallback is deferred, not silent.
import looseleaf_backend._memo_ext as _memo_ext  # builds the .so on demand  # noqa: F401
from looseleaf_backend._memo_ext_impl import FastPersistentId as _FastPersistentId


# HF datasets MMapTable type cache.
# Resolved lazily ONLY if user code has already loaded datasets (visible
# via sys.modules). A MemoryMappedTable instance can only exist if the
# user imported datasets first, so a sys.modules-miss guarantees no
# MMapTable in the payload — the check safely no-ops without triggering
# a cold load of the (~400ms, 50MB+) datasets package.
#
# This preserves the zygote preload's intent of NOT loading datasets for
# the 71% of eval workload NBs that don't use it (see zygote.py
# _DEFAULT_PRELOAD).
_HF_TABLE_TYPES: tuple = ()


def _resolve_hf_table_types() -> tuple:
    """Return (MemoryMappedTable, InMemoryTable) if user code already
    loaded datasets, else (). Never triggers a cold import."""
    global _HF_TABLE_TYPES
    if _HF_TABLE_TYPES:
        return _HF_TABLE_TYPES
    mod = sys.modules.get("datasets.table")
    if mod is None:
        return ()
    try:
        _HF_TABLE_TYPES = (mod.MemoryMappedTable, mod.InMemoryTable)
    except AttributeError:
        return ()
    return _HF_TABLE_TYPES


# ``pre_clean_modules`` (the in-place strip of nn.Module runtime attachments
# before pickle) is GONE: it mutated the LIVE model the user is still
# running — first save deleted accelerate's AMP forward wrapper (silently no
# autocast from the next cell on), offload hooks, and user closure hooks on
# the holder worker itself. The same strip now happens on a COPY of each
# module's pickle state, in ``CheckpointPickler.reducer_override``
# (checkpoint.py) — same blob, live object untouched. docs/design/06 §5.


# ---------------------------------------------------------------------------
# UnitPickler
# ---------------------------------------------------------------------------

class UnitPickler(CheckpointPickler):
    """Unified semantic unit pickler: RootRef / ObjRef(xid) + SID interception.

    Handles all units (GPU and CPU). ``persistent_id`` does three O(1)
    lookups per object (docs/design/08 §3.4 ③):

    1. ``known_roots``  ``id → (unit_id, root_name)``  → ``("root_ref", …)``
    2. ``projection``   the session's C ``Projection`` — ``id → (owner_uid,
       memo_idx)`` over the other units' anchored segments. A hit whose owner
       is not in ``exclude_uids`` is a genuine share: the xid is fetched
       (``xmap``) or, on first share, allocated in C — the row ``(owner, idx,
       0)`` is written into ``rows`` (manifest.xids), the object is anchored,
       and ``("objref", xid)`` is emitted. Objects of ``_NO_XID_TYPES`` are
       never shared (copy ≡ ref) and inline.
    3. otherwise the parent: torch storages → SID, skip tier.

    ``persistent_id`` is the C ``FastPersistentId`` (required — no
    Python fallback; docs/design/08 §9).
    """

    def __init__(
        self,
        file: io.BytesIO,
        shm_dir: str,
        *,
        known_roots: dict[int, tuple[int, str]] | None = None,
        projection: Any = None,          # C ``Projection`` for the session
        uid: int = 0,                    # the unit being dumped
        exclude_uids: set[int] | None = None,
        rows: dict[int, tuple[int, int, int]] | None = None,  # manifest.xids
        shared_state: SharedPicklerState | None = None,
        prev_key_to_sid: dict[str, int] | None = None,
    ):
        self._known_roots = known_roots or {}
        self._projection = projection
        self._uid = int(uid)
        self._exclude_uids = set(exclude_uids or ())
        self._rows = rows
        self._emitted_refs: list[RootRef | ObjRef] = []

        # persistent_id IS the C FastPersistentId, bound before
        # super().__init__() so the C pickler caches it. It queries the
        # session ``Projection`` in place (no per-dump copy) and allocates
        # xids in C, writing rows into ``rows`` (manifest.xids). The delegate
        # callback is the PARENT's persistent_id (torch storage → SID, skip
        # tier); numpy flows through PEP 574 (protocol 5) + buffer_callback
        # into oob_arena, like pyarrow/pandas.
        _delegate_types = (
            torch.storage.TypedStorage,
            torch.UntypedStorage,
        )
        _parent_pid = lambda obj: CheckpointPickler.persistent_id(self, obj)
        self._fast_pid = _FastPersistentId(
            self._known_roots, self._projection, self._uid,
            self._exclude_uids, _UNPICKLABLE_TYPES,
            _delegate_types, _parent_pid, _NO_XID_TYPES, self._rows,
        )
        self.persistent_id = self._fast_pid

        super().__init__(
            file, shm_dir,
            shared_state=shared_state,
            prev_key_to_sid=prev_key_to_sid,
        )

    def reducer_override(self, obj: object) -> object:
        """Intercept HF MemoryMappedTable — force its data through PEP 574.

        HF's MemoryMappedTable.__getstate__ returns {path, replays} so the
        data bytes stay on disk. That is fine when the path is durable, but
        in serverless the path is worker-ephemeral (``~/.cache/huggingface``
        dies with the worker).  We instead take its already-post-replay
        ``pa.Table`` (``obj.table``) and let pickle protocol 5 route its
        buffers through buffer_callback → oob_arena.  On restore the object
        comes back as an ``InMemoryTable`` pointing into arena mmap — API
        compatible (both are ``TableBlock``), zero-copy, survive worker death.

        Type lookup goes through ``_resolve_hf_table_types`` which checks
        ``sys.modules`` — it does NOT trigger a cold load of datasets when
        the user's code didn't import it. The previous form (``from
        datasets.table import ...`` inside this method) was paying ~225ms
        per fresh worker on the first save (loading datasets + aiohttp +
        nibabel + arrow_reader transitively) even for NBs that never used
        HF datasets.
        """
        hf_types = _resolve_hf_table_types()
        if hf_types and isinstance(obj, hf_types):
            # InMemoryTable inherits IndexedTableMixin which stores
            # ``self._batches`` (= ``table.to_batches()``) on top of
            # ``self.table`` — both reference the same Arrow buffers, so
            # default __dict__ pickle emits each buffer twice through
            # PEP-574 buffer_callback. Reducing to ``(InMemoryTable,
            # (obj.table,))`` drops _batches / _offsets / _schema from
            # the pickle stream; ``IndexedTableMixin.__init__`` rebuilds
            # them on restore. Cuts arena bytes for HF Dataset / table
            # payloads from 2× to 1× table.nbytes.
            return (_rebuild_mmap_as_inmem, (obj.table,))
        return super().reducer_override(obj)


def _rebuild_mmap_as_inmem(pa_table):
    """Restore function for MemoryMappedTable → InMemoryTable promotion.

    The pa.Table arg is reconstructed by pickle from OOB buffer views that
    point into oob_arena.bin mmap, so this is zero-copy. Wrapping it in
    InMemoryTable keeps the HF Dataset API working unchanged — Dataset does
    not branch on MemoryMappedTable vs InMemoryTable (both are TableBlock).
    """
    from datasets.table import InMemoryTable
    return InMemoryTable(pa_table)




# ---------------------------------------------------------------------------
# UnitUnpickler
# ---------------------------------------------------------------------------

_DTYPE_CACHE: dict[str, torch.dtype] = {}


def _resolve_dtype(dtype_str: str) -> torch.dtype:
    cached = _DTYPE_CACHE.get(dtype_str)
    if cached is not None:
        return cached
    name = dtype_str.removeprefix("torch.")
    dt = getattr(torch, name, None)
    if not isinstance(dt, torch.dtype):
        raise ValueError(f"SidResolver: unknown dtype '{dtype_str}'")
    _DTYPE_CACHE[dtype_str] = dt
    return dt


class SidResolver:
    """Resolve ExternalRef tuples to tensors via SID arena DMA.

    Caches at two levels:
      - storage level: same SID → same UntypedStorage (single DMA)
      - tensor level: same (sid, offset, shape, stride) → same Python object
    """

    __slots__ = ("_storage_cache", "_tensor_cache", "_arena_loader")

    def __init__(self, arena_loader: Any = None):
        self._storage_cache: dict[int, torch.UntypedStorage] = {}
        self._tensor_cache: dict[tuple, object] = {}
        self._arena_loader = arena_loader

    def add_loaded_storages(self, storages: dict[int, torch.UntypedStorage]) -> None:
        self._storage_cache.update(storages)

    def resolve(self, ext: tuple) -> object:
        sid, offset, shape, stride, dtype_str, requires_grad, is_parameter = ext
        shape = tuple(shape)
        stride = tuple(stride)
        key = (sid, offset, shape, stride)
        cached = self._tensor_cache.get(key)
        if cached is not None:
            return cached

        storage = self._storage_cache.get(sid)
        if storage is None:
            if self._arena_loader is not None:
                storage = self._arena_loader(sid)
                if storage is not None:
                    self._storage_cache[sid] = storage
            if storage is None:
                raise RuntimeError(
                    f"SidResolver: SID {sid} not available in cache or arena"
                )

        dtype = _resolve_dtype(dtype_str)
        device = storage.device
        typed_storage = torch.storage.TypedStorage(
            wrap_storage=storage, dtype=dtype, _internal=True,
        )
        t = torch.empty([], dtype=dtype, device=device)
        t.set_(typed_storage, offset, shape, stride)
        if is_parameter:
            t = torch.nn.Parameter(t, requires_grad=requires_grad)
        elif requires_grad:
            t.requires_grad_(True)
        self._tensor_cache[key] = t
        return t


class UnitUnpickler(CheckpointUnpickler):
    """Unpickle a semantic unit, resolving RootRef and ObjRef(xid).

    * ``root_ref`` → ``restored_roots[(unit_id, root_name)]``
    * ``objref``   → ``resolve_objref(xid)`` — supplied by the restore
      driver; it looks the xid up in the manifest table and returns the
      object anchored for it on this worker (the owner was restored earlier
      in topo order, since ObjRef edges are closure edges). Raises with the
      xid if unresolvable.
    """

    # Tensor reconstructors routed through the canonical cache so that a
    # storage shared across units (docs/design/08 §Wave-2, 2.4) rebuilds to
    # ONE tensor / Parameter object — e.g. ``optimizer.param is model.weight``.
    # value = "tensor" (keyed by storage view) | "wrapper" (keyed by the
    # already-canonical inner object).
    # Keyed by the reconstructor's real signature (verified against torch):
    #   tensor    _rebuild_tensor_v2(storage, off, size, stride, rg, hooks, meta=None)
    #             _rebuild_tensor_v3(storage, off, size, stride, rg, hooks, DTYPE, meta=None)
    #   param     _rebuild_parameter[_with_state](DATA, rg, hooks[, state])  — data is the tensor
    #   from_type _rebuild_from_type_v2(FUNC, new_type, args, state)         — func builds the inner
    _CANON_RECON = {
        ("torch._utils", "_rebuild_tensor_v2"): "tensor",
        ("torch._utils", "_rebuild_tensor_v3"): "tensor",
        ("torch._utils", "_rebuild_parameter"): "param",
        ("torch._utils", "_rebuild_parameter_with_state"): "param",
        ("torch._tensor", "_rebuild_from_type_v2"): "from_type",
    }

    def __init__(
        self,
        file: io.BytesIO,
        loaded_storages: dict[int, torch.UntypedStorage],
        shm_dir: str,
        gpu_device: torch.device | str,
        *,
        restored_roots: dict[tuple[int, str], Any] | None = None,
        resolve_objref: Any = None,
        oob_buffers: list | None = None,
        canonical: dict | None = None,
    ):
        super().__init__(
            file, loaded_storages, shm_dir, gpu_device,
            oob_buffers=oob_buffers,
        )
        self._restored_roots = restored_roots or {}
        self._resolve_objref = resolve_objref
        # Shared across every unit of one restore so identity survives unit
        # boundaries; a per-unit default keeps single-unit callers correct.
        self._canonical = canonical if canonical is not None else {}

    def find_class(self, module: str, name: str) -> object:
        """Route the tensor reconstructors through the canonical cache
        (docs/design/08 §Wave-2, 2.4) — unconditionally: identity dedup
        is core correctness, and the arena mode that used to bypass it
        is deleted."""
        kind = self._CANON_RECON.get((module, name))
        if kind is not None:
            builder = super().find_class(module, name)
            cache = self._canonical
            is_v3 = name == "_rebuild_tensor_v3"
            if kind == "tensor":
                def _canon(storage, storage_offset, size, stride, *rest):
                    # Anchor on the untyped storage: it is the one object
                    # genuinely shared across units this restore (the
                    # loaded-storages dict is shared, one UntypedStorage
                    # per SID). persistent_load hands back a fresh,
                    # per-call TypedStorage wrapper, so keying on the
                    # wrapper would split identity across units.
                    # ``.untyped()`` returns self on an UntypedStorage.
                    us = storage.untyped()
                    # dtype must be in the key (audit finding #6): two
                    # different-dtype views of the same bytes at the same
                    # offset/shape/stride are different tensors. v2 carries
                    # it on the TypedStorage; v3 passes it as arg #7.
                    dt = getattr(storage, "dtype", None)
                    if is_v3 and len(rest) >= 3:
                        dt = rest[2]
                    key = (
                        id(us), int(storage_offset),
                        tuple(size), tuple(stride), dt, "t",
                    )
                    c = cache.get(key)
                    if c is not None:
                        return c
                    arg = storage
                    if is_v3 and not isinstance(
                        storage, torch.storage.TypedStorage
                    ):
                        # v3 reads ``storage._untyped_storage`` and supplies
                        # its own dtype; a SID pickled as a raw untyped
                        # storage (float8 / newer dtypes) must be wrapped so
                        # the native builder can reach the untyped storage.
                        arg = torch.storage.TypedStorage(
                            wrap_storage=us, dtype=torch.uint8, _internal=True,
                        )
                    t = builder(arg, storage_offset, size, stride, *rest)
                    cache[key] = t
                    return t
            elif kind == "param":
                def _canon(data, *rest):
                    # data is the (already canonical) underlying tensor.
                    key = (id(data), name)
                    c = cache.get(key)
                    if c is not None:
                        return c
                    obj = builder(data, *rest)
                    cache[key] = obj
                    return obj
            else:  # from_type: _rebuild_from_type_v2(func, new_type, args, state)
                def _canon(func, new_type, args, *rest):
                    # func builds the inner tensor (func is itself routed
                    # through find_class → the canonical _rebuild_tensor_*),
                    # so func(*args) is the canonical inner; key the
                    # subclass wrapper by that inner + the target type.
                    inner = func(*args)
                    key = (id(inner), new_type)
                    c = cache.get(key)
                    if c is not None:
                        return c
                    obj = builder(func, new_type, args, *rest)
                    cache[key] = obj
                    return obj
            return _canon
        return super().find_class(module, name)

    def persistent_load(self, pid: tuple) -> object:
        tag = pid[0]

        if tag == "root_ref":
            _, unit_id, root_name = pid
            key = (unit_id, root_name)
            if key not in self._restored_roots:
                raise pickle.UnpicklingError(
                    f"RootRef({unit_id}, {root_name!r}) not found in restored_roots"
                )
            return self._restored_roots[key]

        if tag == "objref":
            xid = pid[1]
            if self._resolve_objref is None:
                raise pickle.UnpicklingError(
                    f"ObjRef({xid}) encountered but no resolver was supplied"
                )
            return self._resolve_objref(xid)

        # Delegate to parent (storage, skip)
        return super().persistent_load(pid)


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def pickle_semantic_unit(
    payload: dict[str, Any],
    shm_dir: str,
    backend: str = "checkpoint",  # kept for compat, ignored
    *,
    known_roots: dict[int, tuple[int, str]] | None = None,
    projection: Any = None,          # C ``Projection`` for the session
    uid: int = 0,                    # the unit being dumped
    exclude_uids: set[int] | None = None,
    rows: dict[int, tuple[int, int, int]] | None = None,  # manifest.xids
    shared_state: SharedPicklerState | None = None,
    prev_key_to_sid: dict[str, int] | None = None,
) -> tuple[bytes, UnitPickler]:
    """Pickle a single semantic unit.

    Returns (blob_bytes, pickler). ``pickler._emitted_refs`` is the
    deduplicated list of import edges (one per target); ``pickler.memo``
    is the unit's fresh segment (see ``segments.SegmentRegistry``).
    """
    import time as _time

    def _minflt() -> int:
        """Minor page faults (COW) from /proc/self/stat field 10."""
        try:
            with open("/proc/self/stat", "rb") as f:
                return int(f.read().split(b")")[1].split()[7])
        except Exception:
            return 0

    _f0 = _minflt()
    _t0 = _time.perf_counter()
    _t1 = _time.perf_counter()  # pre-clean pass removed (06 §5)

    buf = io.BytesIO()
    pickler = UnitPickler(
        buf, shm_dir,
        known_roots=known_roots,
        projection=projection,
        uid=uid,
        exclude_uids=exclude_uids,
        rows=rows,
        shared_state=shared_state,
        prev_key_to_sid=prev_key_to_sid,
    )
    _t2 = _time.perf_counter()
    _f1 = _minflt()
    try:
        pickler.dump(payload)
    except RecursionError as _re:
        # ARENA_POOL_DESIGN Phase 3 diag — RecursionError in cloudpickle
        # leaves no clue about which __reduce__ chain looped. Dump the
        # last ~40 frames of the recursion tail (where the cycle lives)
        # plus payload / shared_state summary so we can pinpoint the
        # object class triggering it. Re-raised after logging.
        import sys as _sys, traceback as _tb
        try:
            _shared = shared_state
            _summary_lines = [
                f"=== RecursionError pickling unit ===",
                f"payload keys: {list(payload.keys())}",
                f"payload types: {[type(v).__name__ for v in payload.values()]}",
                f"shared_state: storages={len(_shared.storages) if _shared else 'n/a'} "
                f"key_to_sid={len(_shared.key_to_sid) if _shared else 'n/a'} "
                f"next_sid={_shared.next_sid if _shared else 'n/a'}",
                f"projection: {'set' if projection is not None else 'none'}",
                f"known_roots: size={len(known_roots) if known_roots else 'n/a'}",
                f"=== last 40 frames of recursion tail ===",
            ]
            # Walk the traceback to find the deepest frames.
            _frames = []
            _t = _re.__traceback__
            while _t is not None:
                _frames.append(_t.tb_frame)
                _t = _t.tb_next
            # Show last 40, with each frame's file:lineno + function + locals snippet
            for _fr in _frames[-40:]:
                _co = _fr.f_code
                _lineno = _fr.f_lineno
                _loc_keys = list(_fr.f_locals.keys())[:5]
                _self_type = (
                    type(_fr.f_locals.get("self")).__name__
                    if "self" in _fr.f_locals else ""
                )
                _obj_type = (
                    type(_fr.f_locals.get("obj")).__name__
                    if "obj" in _fr.f_locals else ""
                )
                _summary_lines.append(
                    f"  {_co.co_filename}:{_lineno} {_co.co_name}() "
                    f"self={_self_type} obj={_obj_type} locals={_loc_keys}"
                )
            _diag = "\n".join(_summary_lines)
            # Route to control plane via stderr so it's loud + linkable
            # to the existing [SAVE] end status=ERROR line.
            print(_diag, file=_sys.__stderr__, flush=True)
        except Exception:
            pass
        raise
    _t3 = _time.perf_counter()
    _f2 = _minflt()

    # Read FastPersistentId hits for _emitted_refs bookkeeping. Hits fire
    # per OCCURRENCE (persistent_id runs before the memo check), so
    # dedupe: ``imports`` is one edge per target, which is what refcounts
    # count.
    for action, data, _obj_id in pickler._fast_pid.get_hits():
        if action == 1:
            pickler._emitted_refs.append(RootRef(data[0], data[1]))
        elif action == 2:
            pickler._emitted_refs.append(ObjRef(int(data)))
    pickler._emitted_refs = list(dict.fromkeys(pickler._emitted_refs))

    _t4 = _time.perf_counter()
    blob = buf.getvalue()
    _t5 = _time.perf_counter()
    _f3 = _minflt()

    total_ms = (_t5 - _t0) * 1000
    if total_ms > 10:
        n_hits = len(pickler._fast_pid.get_hits())
        cow_dump = _f2 - _f1
        cow_total = _f3 - _f0
        # L2 sub-step under [UNIT] (save side). Caller already prints
        # the per-unit summary via [UNIT pickle=Xms blob=B]; this line
        # adds the internal phase breakdown + COW page tracking that
        # only matter when investigating "why was the pickle slow?".
        dlog(
            level=2, depth=3, tag="PICKLE-DETAIL",
            msg=(
                f"roots={list(payload.keys())} "
                f"clean={(_t1-_t0)*1000:.1f}ms "
                f"init={(_t2-_t1)*1000:.1f}ms "
                f"dump={(_t3-_t2)*1000:.1f}ms "
                f"hits={(_t4-_t3)*1000:.1f}ms "
                f"getvalue={(_t5-_t4)*1000:.1f}ms "
                f"total={total_ms:.1f}ms "
                f"blob={len(blob)}B "
                f"pid_hits={n_hits} "
                f"cow_dump={cow_dump} cow_total={cow_total} "
                f"cow_pages_MB={cow_total * 4096 / (1024*1024):.1f}"
            ),
        )

    return blob, pickler


def unpickle_semantic_unit(
    blob: bytes,
    loaded_storages: dict[int, torch.UntypedStorage],
    shm_dir: str,
    gpu_device: torch.device | str,
    *,
    restored_roots: dict[tuple[int, str], Any] | None = None,
    resolve_objref: Any = None,
    oob_buffers: list | None = None,
    canonical: dict | None = None,
) -> tuple[Any, UnitUnpickler]:
    """Unpickle a semantic unit blob.

    Returns (result, unpickler). ``unpickler.memo`` is the unit's segment
    on this worker (anchored by the restore driver).
    """
    unpickler = UnitUnpickler(
        io.BytesIO(blob),
        loaded_storages, shm_dir, gpu_device,
        restored_roots=restored_roots,
        resolve_objref=resolve_objref,
        oob_buffers=oob_buffers,
        canonical=canonical,
    )
    import time as _time, resource as _resource, gc as _gc
    _r0 = _resource.getrusage(_resource.RUSAGE_SELF)
    _gc0 = _gc.get_count()
    _t0 = _time.perf_counter()
    result = unpickler.load()
    _t1 = _time.perf_counter()
    _r1 = _resource.getrusage(_resource.RUSAGE_SELF)
    _gc1 = _gc.get_count()
    _ms = (_t1 - _t0) * 1000
    if _ms > 50:
        # Per-call find_class breakdown (gpu_worker restore path is the
        # hot one for big modules).
        _fc = getattr(unpickler, "_find_class_stats", None)
        _extra = ""
        if _fc is not None and _fc[0] > 0:
            _extra += (
                f" find_class={_fc[1]/1e6:.1f}ms n={_fc[0]} "
                f"avg={_fc[1]/_fc[0]/1000:.1f}us"
            )
        # L2 sub-step under [UNIT] (restore side). Caller already
        # prints the per-unit summary; this line is the internal
        # ``why was the unpickle that slow?`` breakdown (gc churn,
        # minflt, find_class hot-class detail).
        dlog(
            level=2, depth=3, tag="UNPICKLE-DETAIL",
            msg=(
                f"load={_ms:.1f}ms "
                f"minflt={_r1.ru_minflt-_r0.ru_minflt} "
                f"gc_before={_gc0} gc_after={_gc1} "
                f"gc_enabled={_gc.isenabled()} "
                f"blob={len(blob)}B{_extra}"
            ),
        )
    return result, unpickler
