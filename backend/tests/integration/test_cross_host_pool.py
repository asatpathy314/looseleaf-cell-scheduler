# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""Phase 4 cross-host pool region transport — integration tests against
the live lab cluster.

Mirror structure of ``test_cross_host_arena.py`` (Phase 2 arena.bin
migration) but exercises the per-region path:
``pool_prepare_send_regions`` (src) + ``pool_pull_regions`` (dst).

Skipped under the same LOOSELEAF_LAB_HOSTS gate as the rest of
``integration/``. Both hosts must have a populated pool file (see
scripts/serverless/bringup).
"""
from __future__ import annotations

import os
import sys
import uuid
from typing import Sequence

import pytest


HOST_RESOURCE_FMT = "host_{host_id}"


def _register_value_pickle() -> None:
    """Same idiom as test_cross_host_arena.py — let Ray ship remote
    function bodies by value (the lab raylets don't have this test
    module on sys.path)."""
    mod = sys.modules[__name__]
    for cp_name in ("ray.cloudpickle", "cloudpickle"):
        try:
            cp = __import__(cp_name, fromlist=["register_pickle_by_value"])
            cp.register_pickle_by_value(mod)
        except Exception:
            continue


_register_value_pickle()


# --------------------------------------------------------------------------- #
# Lab cluster fixtures
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="session")
def lab_host_ids(redis_client) -> tuple[str, ...]:
    from looseleaf_backend.cluster_config import ClusterConfig
    cluster = ClusterConfig.load()
    ids = tuple(cluster.host_ids())
    if len(ids) < 2:
        pytest.skip(
            f"need >=2 hosts in cluster config, got {ids}; "
            f"pool cross-host tests exercise A→B paths"
        )
    return ids


@pytest.fixture(scope="session")
def pool_enabled_lab() -> None:
    """Phase 5: pool is mandatory — no flag to check. Kept as a fixture
    so the parameter signature stays stable across tests that pre-date
    Block D; can be inlined into the call sites later."""
    return None


# --------------------------------------------------------------------------- #
# Remote helpers (pinned to a host's raylet by resource label)
# --------------------------------------------------------------------------- #


def _seed_pool_region_remote_fn(
    sid: str, region_id: int, n_bytes: int, seed: int,
) -> dict:
    """Allocate a pool region on this host and fill with deterministic
    bytes. Returns metadata for verification.
    """
    import hashlib
    import random as _r

    from looseleaf_backend.arena_actor import get_arena_actor

    # The actor on this host owns the pool.
    host_id = os.environ.get("LOOSELEAF_HOST_ID", "")
    actor = get_arena_actor(host_id)
    # Bypass Ray for a local call — we're already on this host. Avoid
    # remote() so the test doesn't depend on actor max_concurrency.
    # Note: ``actor`` is the Ray handle so we DO use ``.remote(...)``
    # via ray.get for true RPC behavior; that's the actor's API.
    import ray as _ray
    offset, size = _ray.get(
        actor.pool_alloc_region.remote(sid, region_id, n_bytes),
        timeout=15,
    )

    # Fill via direct mmap write on this host (no actor needed for
    # bytes — we know the pool layout).
    # Actually we need to write through the actor's mmap. Use a
    # remote-call shim: actor doesn't expose write_bytes, so we mmap
    # the pool file ourselves.
    pool_path = os.environ.get(
        "LOOSELEAF_ARENA_POOL_PATH", "/mnt/hugepages/global_pool.bin",
    )
    import mmap as _mmap
    fd = os.open(pool_path, os.O_RDWR)
    try:
        st_size = os.fstat(fd).st_size
        mm = _mmap.mmap(
            fd, st_size,
            prot=_mmap.PROT_READ | _mmap.PROT_WRITE,
            flags=_mmap.MAP_SHARED,
        )
    finally:
        os.close(fd)

    try:
        rng = _r.Random(seed)
        payload = bytes(rng.getrandbits(8) for _ in range(n_bytes))
        mm[offset:offset + n_bytes] = payload
        sha = hashlib.sha256(payload).hexdigest()
    finally:
        mm.close()

    return {
        "host_id": host_id,
        "region_id": region_id,
        "pool_offset": int(offset),
        "pool_size": int(size),
        "requested_bytes": int(n_bytes),
        "sha256": sha,
    }


def _read_pool_region_sha_remote_fn(
    sid: str, region_id: int, n_logical_bytes: int,
) -> dict:
    """Read this host's pool region and return sha256 over the first
    ``n_logical_bytes`` (allocator may have rounded up — slack is
    uninitialized, must not be included).
    """
    import hashlib
    import mmap as _mmap

    from looseleaf_backend.arena_actor import get_arena_actor

    host_id = os.environ.get("LOOSELEAF_HOST_ID", "")
    actor = get_arena_actor(host_id)
    import ray as _ray
    regions = _ray.get(
        actor.pool_regions_for_session.remote(sid), timeout=10,
    )
    slot = regions.get(region_id)
    if slot is None:
        return {"present": False, "host_id": host_id, "region_id": region_id}
    offset, _size = slot

    pool_path = os.environ.get(
        "LOOSELEAF_ARENA_POOL_PATH", "/mnt/hugepages/global_pool.bin",
    )
    fd = os.open(pool_path, os.O_RDONLY)
    try:
        st_size = os.fstat(fd).st_size
        mm = _mmap.mmap(fd, st_size, prot=_mmap.PROT_READ, flags=_mmap.MAP_SHARED)
    finally:
        os.close(fd)
    try:
        h = hashlib.sha256()
        h.update(mm[offset:offset + n_logical_bytes])
    finally:
        mm.close()

    return {
        "present": True,
        "host_id": host_id,
        "region_id": region_id,
        "sha256": h.hexdigest(),
    }


def _cleanup_pool_session_remote_fn(sid: str) -> dict:
    """Best-effort: free everything we allocated for ``sid`` on this host."""
    from looseleaf_backend.arena_actor import get_arena_actor
    host_id = os.environ.get("LOOSELEAF_HOST_ID", "")
    actor = get_arena_actor(host_id)
    import ray as _ray
    try:
        _ray.get(actor.pool_free_session.remote(sid), timeout=10)
    except Exception:
        pass
    return {"host_id": host_id, "sid": sid, "cleaned": True}


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #


class TestPoolCrossHostRegion:
    """End-to-end per-region cross-host transfer.

    Each test:
    1. Seeds a pool region on host A through a Ray task pinned to A's raylet.
    2. Calls host B's ``pool_pull_regions`` actor RPC.
    3. Verifies B's pool now contains identical bytes via sha256 over
       the requested logical size.
    """

    def test_pool_pull_regions_roundtrips_bytes(
        self,
        pool_enabled_lab,
        ray_session,
        lab_host_ids: Sequence[str],
    ) -> None:
        import ray
        from looseleaf_backend.arena_actor import get_arena_actor

        src_host, dst_host = lab_host_ids[0], lab_host_ids[1]
        sid = f"phase4-pool-{uuid.uuid4().hex[:12]}"
        region_id = 7
        n_bytes = 4 * 1024 * 1024
        seed = 0xDEAD_BEEF

        try:
            # 1. Seed on src.
            seed_fn = ray.remote(
                num_cpus=0,
                resources={HOST_RESOURCE_FMT.format(host_id=src_host): 0.01},
            )(_seed_pool_region_remote_fn)
            seed_info = ray.get(
                seed_fn.remote(sid, region_id, n_bytes, seed), timeout=30,
            )
            assert seed_info["requested_bytes"] == n_bytes, seed_info
            src_sha = seed_info["sha256"]

            # 2. Pull from src into dst's pool.
            dst_actor = get_arena_actor(dst_host)
            res = ray.get(
                dst_actor.pool_pull_regions.remote(
                    sid=sid,
                    src_host_id=src_host,
                    region_specs=[(region_id, n_bytes)],
                ),
                timeout=60,
            )
            assert res.get("ok"), f"pool_pull_regions not-ok: {res}"
            assert res["pulled"] == 1
            assert res["skipped_local"] == 0

            # 3. Read sha on dst and compare.
            read_fn = ray.remote(
                num_cpus=0,
                resources={HOST_RESOURCE_FMT.format(host_id=dst_host): 0.01},
            )(_read_pool_region_sha_remote_fn)
            dst_info = ray.get(
                read_fn.remote(sid, region_id, n_bytes), timeout=15,
            )
            assert dst_info["present"], dst_info
            assert dst_info["sha256"] == src_sha, (
                f"sha mismatch (corruption!): src={src_sha} "
                f"dst={dst_info['sha256']}"
            )

            # 4. Second pull is idempotent — destination already has region.
            res2 = ray.get(
                dst_actor.pool_pull_regions.remote(
                    sid=sid,
                    src_host_id=src_host,
                    region_specs=[(region_id, n_bytes)],
                ),
                timeout=30,
            )
            assert res2["pulled"] == 0
            assert res2["skipped_local"] == 1

        finally:
            # Cleanup both hosts.
            for h in (src_host, dst_host):
                cleanup_fn = ray.remote(
                    num_cpus=0,
                    resources={HOST_RESOURCE_FMT.format(host_id=h): 0.01},
                )(_cleanup_pool_session_remote_fn)
                try:
                    ray.get(cleanup_fn.remote(sid), timeout=10)
                except Exception:
                    pass

    def test_pool_free_regions_releases_source_slot(
        self,
        pool_enabled_lab,
        ray_session,
        lab_host_ids: Sequence[str],
    ) -> None:
        """After a successful pool_pull_regions, the source actor's
        pool_free_regions should release the slot (test direct RPC,
        independent of the dispatcher's fire-forget call)."""
        import ray
        from looseleaf_backend.arena_actor import get_arena_actor

        src_host, _dst_host = lab_host_ids[0], lab_host_ids[1]
        sid = f"phase4-free-{uuid.uuid4().hex[:12]}"
        region_id = 11

        try:
            seed_fn = ray.remote(
                num_cpus=0,
                resources={HOST_RESOURCE_FMT.format(host_id=src_host): 0.01},
            )(_seed_pool_region_remote_fn)
            ray.get(seed_fn.remote(sid, region_id, 1024, 0x123), timeout=30)

            src_actor = get_arena_actor(src_host)
            # Confirm allocated.
            regions_before = ray.get(
                src_actor.pool_regions_for_session.remote(sid), timeout=10,
            )
            assert region_id in regions_before

            free_res = ray.get(
                src_actor.pool_free_regions.remote(
                    sid=sid, region_ids=[region_id],
                ),
                timeout=15,
            )
            assert free_res["freed"] == 1
            assert free_res["missing"] == 0

            regions_after = ray.get(
                src_actor.pool_regions_for_session.remote(sid), timeout=10,
            )
            assert region_id not in regions_after
        finally:
            cleanup_fn = ray.remote(
                num_cpus=0,
                resources={HOST_RESOURCE_FMT.format(host_id=src_host): 0.01},
            )(_cleanup_pool_session_remote_fn)
            try:
                ray.get(cleanup_fn.remote(sid), timeout=10)
            except Exception:
                pass
