"""Single-host CUDA byte fidelity + bandwidth test for the per-unit
pool restore path, using a real GPT-2 model as the payload.

Mirrors the gpu_worker save → /evict → restore cycle in-process:
- loads real GPT-2 onto CUDA (matches the evict_e2e session D profile)
- ``save_units_to_pool`` writes the model's storages through the
  cudaHostRegister-pinned pool slice (real PCIe DMA, same path as
  production save)
- ``arena_load_per_unit_pool`` reads back to fresh CUDA storages
  (same path as cross-host restore, post-PULL)
- asserts byte-identical for every named parameter AND measures
  restore bandwidth

Use this to isolate restore-path correctness/perf bugs without a
cross-host migrate round-trip. Any bug that breaks bytes in production
migration will break this test too — much faster signal than the
5-min E2E.

Requires CUDA + transformers; auto-skipped otherwise.
"""
from __future__ import annotations

import ctypes
import mmap as _mmap_mod
import os
import time

import pytest
import torch

from looseleaf_backend.arena_pool import ArenaPoolAllocator
from looseleaf_backend.checkpoint import (
    SharedPicklerState,
    StorageEntry,
    VariableStore,
    attach_pool_for_worker,
    save_units_to_pool,
    unpin_all,
)
from looseleaf_backend.manifest import (
    PersistenceManifest,
    SemanticUnitEntry,
)


MiB = 1 << 20
POOL_SIZE = 512 * MiB
CUDA_AVAILABLE = torch.cuda.is_available()

try:
    from transformers import AutoModelForCausalLM
    TRANSFORMERS_AVAILABLE = True
except Exception:
    TRANSFORMERS_AVAILABLE = False


pytestmark = [
    pytest.mark.skipif(not CUDA_AVAILABLE, reason="requires CUDA"),
    pytest.mark.skipif(
        not TRANSFORMERS_AVAILABLE, reason="requires transformers",
    ),
]


# ---------------------------------------------------------------------------
# Mock actor — direct allocator, no Ray remote
# ---------------------------------------------------------------------------


class _LocalActor:
    def __init__(self, alloc: ArenaPoolAllocator) -> None:
        self._alloc = alloc

    def pool_regions_for_session(self, sid: str):
        return {
            rid: (s.offset, s.size)
            for rid, s in self._alloc.regions_for_session(sid).items()
        }

    def pool_alloc_region(self, sid: str, region_id: int, nbytes: int):
        s = self._alloc.alloc_region(sid, region_id, nbytes)
        return (s.offset, s.size)

    def pool_free_region(self, sid: str, region_id: int) -> None:
        self._alloc.free_region(sid, region_id)


@pytest.fixture(scope="module")
def gpt2_model():
    """Load GPT-2 once per module — slow setup."""
    return AutoModelForCausalLM.from_pretrained(
        "gpt2", torch_dtype=torch.bfloat16,
    ).cuda()


@pytest.fixture
def env(tmp_path):
    p = tmp_path / "pool.bin"
    fd = os.open(str(p), os.O_CREAT | os.O_RDWR, 0o600)
    os.ftruncate(fd, POOL_SIZE)
    os.close(fd)

    base = tmp_path / "ckpt"
    base.mkdir()
    store = VariableStore(base_path=str(base))
    assert attach_pool_for_worker(
        store, pool_path=str(p), pool_size=POOL_SIZE,
    )

    fd2 = os.open(str(p), os.O_RDWR)
    mm = _mmap_mod.mmap(
        fd2, POOL_SIZE, _mmap_mod.MAP_SHARED,
        _mmap_mod.PROT_READ | _mmap_mod.PROT_WRITE,
    )
    addr = ctypes.addressof(ctypes.c_ubyte.from_buffer(mm))
    alloc = ArenaPoolAllocator(addr, POOL_SIZE)
    actor = _LocalActor(alloc)
    yield store, actor
    # cudaHostUnregister all pinned pool slices BEFORE unmapping the
    # mmap — otherwise the IOMMU mapping on the GPU side outlives the
    # process VA, and the next test that reuses the same VA gets stale
    # DMA / cudaErrorDevicesUnavailable. Production worker code does
    # this on shutdown (gpu_worker._perform_shutdown); the test fixture
    # has to mirror that or it leaks across tests.
    unpin_all()
    mm.close()
    os.close(fd2)
    if store._pool_mm is not None:
        store._pool_mm.close()
    if store._pool_fd != -1:
        os.close(store._pool_fd)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _read_storage(storage: torch.UntypedStorage) -> bytes:
    """Read a storage's bytes back to CPU bytes (handles both CPU and
    CUDA). The tensor used to wrap the storage MUST be on the same
    device as the storage — otherwise torch raises a device-mismatch
    error and the fallback path is extremely slow."""
    t = torch.empty(0, dtype=torch.uint8, device=storage.device)
    t.set_(storage)
    return bytes(t.cpu().numpy().tobytes())


def _phys_key(sid: int, ptr: int, dev_idx: int, nbytes: int) -> str:
    return f"{dev_idx}_{ptr}_{nbytes}"


def _collect_model_storages(
    model: torch.nn.Module, sid_base: int = 1000,
) -> tuple[
    dict[int, torch.UntypedStorage],
    dict[int, bytes],
    dict[int, str],
]:
    """Walk model parameters → assign deterministic sids → return
    (sid → storage, sid → expected bytes, sid → name)."""
    storages: dict[int, torch.UntypedStorage] = {}
    expected: dict[int, bytes] = {}
    names: dict[int, str] = {}
    # Dedup by data_ptr because weight-tied params share storage
    # (e.g. GPT-2's wte.weight == lm_head.weight). Without dedup,
    # we'd register two sids pointing at the same underlying memory
    # and the test would conflate them.
    seen_ptrs: dict[int, int] = {}     # data_ptr → sid
    next_sid = sid_base
    for name, p in model.named_parameters():
        st = p.untyped_storage()
        ptr = st.data_ptr()
        if ptr in seen_ptrs:
            continue
        seen_ptrs[ptr] = next_sid
        storages[next_sid] = st
        expected[next_sid] = _read_storage(st)
        names[next_sid] = name
        next_sid += 1
    return storages, expected, names


def _build_save_state(
    storages: dict[int, torch.UntypedStorage], unit_id: int,
) -> tuple[SharedPicklerState, SemanticUnitEntry, PersistenceManifest]:
    dev_idx = torch.cuda.current_device()
    shared = SharedPicklerState(prev_key_to_sid={})
    for n, st in storages.items():
        ptr = st.data_ptr()
        nb = st.nbytes()
        shared.storages[(ptr, dev_idx)] = StorageEntry(st, nb)
        shared.key_to_sid[_phys_key(n, ptr, dev_idx, nb)] = n
    u = SemanticUnitEntry(
        unit_id=unit_id, root_names=["model"], backend="checkpoint",
        owned_sids=sorted(storages.keys()),
    )
    manifest = PersistenceManifest.empty()
    manifest.upsert_unit(u)
    manifest.sid_devices = {n: f"cuda:{dev_idx}" for n in storages}
    return shared, u, manifest


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_gpt2_per_unit_pool_byte_round_trip(env, gpt2_model):
    """GPT-2 round-trip: save model's storages through the pinned pool
    slice, load via ``arena_load_per_unit_pool``, assert every named
    parameter survives byte-identical.

    Reproduces the cross-host restore byte-fidelity invariant locally.
    Any prewarm / alloc-ordering / stream-context bug that corrupts
    bytes in production migration will break this test too.
    """
    store, actor = env
    sid = "sess-gpt2-rt"

    storages, expected, names = _collect_model_storages(gpt2_model)
    shared, u, manifest = _build_save_state(storages, unit_id=4)

    save_units_to_pool(
        session_id=sid, store=store, shared=shared,
        saved_units={4: u}, manifest=manifest,
        actor_handle=actor, host_id="local",
    )
    assert u.arena_layout is not None
    assert set(u.arena_layout.keys()) == set(storages.keys())

    regions = actor.pool_regions_for_session(sid)
    slice_off, slice_sz = regions[4]
    loaded = store.arena_load_per_unit_pool(
        session_id=sid, unit_id=4,
        arena_layout=u.arena_layout,
        sid_devices=manifest.sid_devices,
        owned_sids=u.owned_sids,
        slice_offset=slice_off, slice_size=slice_sz,
    )
    assert set(loaded.keys()) == set(expected.keys())

    mismatches: list[tuple[int, str, str]] = []
    for n, original in expected.items():
        got = _read_storage(loaded[n])
        if got != original:
            mismatches.append((
                n, names[n],
                f"first32 got={got[:32].hex()} orig={original[:32].hex()}",
            ))
    assert not mismatches, (
        f"byte mismatch in {len(mismatches)}/{len(expected)} sids; "
        f"first 5: {mismatches[:5]}"
    )


def test_gpt2_per_unit_pool_bandwidth(env, gpt2_model, capsys):
    """Measure restore bandwidth on a real-GPT-2-sized unit. Prints
    the numbers; soft-asserts on catastrophic regression (< 5 GB/s).
    """
    store, actor = env
    sid = "sess-gpt2-bw"

    storages, _expected, _names = _collect_model_storages(
        gpt2_model, sid_base=2000,
    )
    shared, u, manifest = _build_save_state(storages, unit_id=5)

    save_units_to_pool(
        session_id=sid, store=store, shared=shared,
        saved_units={5: u}, manifest=manifest,
        actor_handle=actor, host_id="local",
    )
    regions = actor.pool_regions_for_session(sid)
    slice_off, slice_sz = regions[5]
    total_bytes = sum(nb for _, nb in u.arena_layout.values())

    # Warmup: first call covers cudaHostRegister of the slice +
    # initial allocator population.
    _ = store.arena_load_per_unit_pool(
        session_id=sid, unit_id=5,
        arena_layout=u.arena_layout,
        sid_devices=manifest.sid_devices,
        owned_sids=u.owned_sids,
        slice_offset=slice_off, slice_size=slice_sz,
    )

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    loaded = store.arena_load_per_unit_pool(
        session_id=sid, unit_id=5,
        arena_layout=u.arena_layout,
        sid_devices=manifest.sid_devices,
        owned_sids=u.owned_sids,
        slice_offset=slice_off, slice_size=slice_sz,
    )
    torch.cuda.synchronize()
    t1 = time.perf_counter()

    elapsed_ms = (t1 - t0) * 1000
    bw_gbps = total_bytes / (t1 - t0) / (1 << 30)
    with capsys.disabled():
        print(
            f"\n[bw-test] arena_load_per_unit_pool: "
            f"bytes={total_bytes/(1<<20):.1f}MB "
            f"sids={len(u.arena_layout)} "
            f"elapsed={elapsed_ms:.1f}ms "
            f"bandwidth={bw_gbps:.2f} GB/s"
        )
    assert bw_gbps > 5.0, (
        f"restore bandwidth collapsed to {bw_gbps:.2f} GB/s; "
        f"fast path likely broken"
    )

    # Sanity: bytes are still correct under the bandwidth path.
    sanity_n = next(iter(u.arena_layout))
    expected_one = _read_storage(storages[sanity_n])
    got_one = _read_storage(loaded[sanity_n])
    assert got_one == expected_one, (
        "bandwidth test path corrupted bytes"
    )
