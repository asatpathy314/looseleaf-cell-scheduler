# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""Phase 2 cross-host arena.bin migration — integration tests against
the live lab cluster.

What's covered:

- ``test_pull_from_roundtrips_arena_bytes``: write arena.bin on host A,
  pull via ArenaOwnerActor.pull_from on host B, assert byte-identical
  on both sides. Catches MSG_ZEROCOPY breakage (truncation, offset
  bugs, completion-drain leaks) end-to-end without going through the
  full GPU worker stack.

- ``test_release_arena_bin_only_unlinks_arena_not_oob``: per design
  CROSS_MACHINE_DESIGN.md §8.4, migration-time release_arena_bin must
  preserve oob_arena.bin so future cells can still pull foreign OOB
  ranges from this host.

These tests run on the lab. Skipped under the same LOOSELEAF_LAB_HOSTS
gate as the rest of integration/.
"""
from __future__ import annotations

import os
import secrets
import sys
import time
import uuid
from typing import Sequence

import pytest


# Resource label format used by ``arena_actor._get_actor_handle`` to
# pin an actor to a specific host's raylet. Mirrored here so tests can
# pin their own helper Ray tasks to the same hosts.
HOST_RESOURCE_FMT = "host_{host_id}"


# Ray workers don't have ``tests/_server/serverless/integration/`` on
# sys.path — they're spawned with the project root only. By default
# cloudpickle serializes functions by qualified name (module + name),
# so the worker tries to ``import integration.test_cross_host_arena``
# and fails. Register this module for value-based pickling so the
# function bodies travel with the task instead. Ray vendors its own
# cloudpickle copy under ``ray.cloudpickle``, so we register on both.
def _register_value_pickle() -> None:
    mod = sys.modules[__name__]
    for cp_name in ("ray.cloudpickle", "cloudpickle"):
        try:
            cp = __import__(cp_name, fromlist=["register_pickle_by_value"])
            cp.register_pickle_by_value(mod)
        except Exception:
            continue


_register_value_pickle()


# --------------------------------------------------------------------------- #
# Fixtures derived from the lab conftest fixtures
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="session")
def lab_host_ids(redis_client) -> tuple[str, ...]:
    """Resolve the lab's host_ids by reading ClusterConfig (loaded from
    the file that bringup wrote). Hard-fails if config is missing —
    these tests have no business running without it.
    """
    from looseleaf_backend.cluster_config import ClusterConfig
    cluster = ClusterConfig.load()
    ids = tuple(cluster.host_ids())
    if len(ids) < 2:
        pytest.skip(
            f"need >=2 hosts in cluster config, got {ids}; "
            f"these tests exercise A→B paths"
        )
    return ids


@pytest.fixture(scope="session")
def gpu_host_id(redis_client) -> str:
    from looseleaf_backend.cluster_config import ClusterConfig
    cluster = ClusterConfig.load()
    gpu = list(cluster.gpu_hosts())
    if not gpu:
        pytest.skip("cluster has no GPU host configured")
    return gpu[0].host_id


@pytest.fixture(scope="session")
def cpu_host_id(redis_client) -> str:
    from looseleaf_backend.cluster_config import ClusterConfig
    cluster = ClusterConfig.load()
    cpu = list(cluster.cpu_hosts())
    if not cpu:
        pytest.skip("cluster has no CPU host configured")
    return cpu[0].host_id


# --------------------------------------------------------------------------- #
# Remote helpers (run on a specific host's raylet via resource pinning)
# --------------------------------------------------------------------------- #


def _seed_arena_remote_fn(sid: str, n_bytes: int, seed: int) -> dict:
    """Seed an arena.bin (deterministic content) on the host this task
    runs on. Returns the host_id we landed on plus the path + size.

    arena.bin lives on hugetlbfs by default (the Phase 2 design), and
    hugetlbfs rejects plain ``open("wb").write(small_bytes)`` with
    EINVAL — only ``ftruncate`` + ``mmap``-based writes work there.
    Production code (VariableStore) follows that pattern; the test
    helpers must too.

    Layout JSON files live on the session base (tmpfs by default), so
    they can use plain text writes.
    """
    import mmap
    import os
    import random as _r
    import socket

    arena_base = os.environ.get(
        "LOOSELEAF_CHECKPOINT_ARENA_DIR", "/dev/shm/looseleaf_ckpt",
    )
    sess_base = os.environ.get("LOOSELEAF_CHECKPOINT_SESSION_DIR", arena_base)
    sid_arena_dir = os.path.join(arena_base, sid)
    sid_sess_dir = os.path.join(sess_base, sid)
    os.makedirs(sid_arena_dir, exist_ok=True)
    os.makedirs(sid_sess_dir, exist_ok=True)
    path = os.path.join(sid_arena_dir, "arena.bin")

    # hugetlbfs requires the file size aligned to the huge page size
    # (typically 2 MiB) and writes via mmap. ftruncate to the aligned
    # size, mmap, fill via memoryview slicing in chunks.
    HP_ALIGN = 2 * 1024 * 1024
    aligned = (n_bytes + HP_ALIGN - 1) & ~(HP_ALIGN - 1)
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        os.ftruncate(fd, aligned)
        mm = mmap.mmap(
            fd, aligned,
            prot=mmap.PROT_READ | mmap.PROT_WRITE,
            flags=mmap.MAP_SHARED,
        )
        try:
            rng = _r.Random(seed)
            chunk = 1 << 20
            off = 0
            while off < n_bytes:
                sz = min(chunk, n_bytes - off)
                mm[off:off + sz] = bytes(
                    rng.getrandbits(8) for _ in range(sz)
                )
                off += sz
        finally:
            mm.close()
    finally:
        os.close(fd)

    # arena_layout.json on the session base (tmpfs) — plain write OK.
    layout_path = os.path.join(sid_sess_dir, "arena_layout.json")
    with open(layout_path, "w") as f:
        f.write("{}")
    return {
        "host_id": os.environ.get("LOOSELEAF_HOST_ID", ""),
        "hostname": socket.gethostname(),
        "arena_path": path,
        "arena_size": n_bytes,
        "arena_file_size": os.path.getsize(path),
        "layout_path": layout_path,
    }


def _read_arena_sha_remote_fn(sid: str, n_logical_bytes: int) -> dict:
    """Read this host's local arena.bin for ``sid`` (limited to the
    first ``n_logical_bytes``, since hugetlbfs files are page-aligned
    so the on-disk size > the original payload) and return sha256.
    """
    import hashlib
    import mmap
    import os

    arena_base = os.environ.get(
        "LOOSELEAF_CHECKPOINT_ARENA_DIR", "/dev/shm/looseleaf_ckpt",
    )
    path = os.path.join(arena_base, sid, "arena.bin")
    if not os.path.exists(path):
        return {"present": False, "host_id": os.environ.get(
            "LOOSELEAF_HOST_ID", ""
        )}
    file_size = os.path.getsize(path)
    fd = os.open(path, os.O_RDONLY)
    try:
        mm = mmap.mmap(fd, file_size, prot=mmap.PROT_READ, flags=mmap.MAP_SHARED)
    finally:
        os.close(fd)
    try:
        h = hashlib.sha256()
        # Hash only the first n_logical_bytes — that's the actual
        # payload; the hugetlbfs tail is zero-padded slack.
        h.update(mm[:n_logical_bytes])
    finally:
        mm.close()
    return {
        "present": True,
        "host_id": os.environ.get("LOOSELEAF_HOST_ID", ""),
        "sha256": h.hexdigest(),
        "file_size": file_size,
    }


def _file_exists_remote_fn(sid: str, name: str) -> dict:
    import os
    arena_base = os.environ.get(
        "LOOSELEAF_CHECKPOINT_ARENA_DIR", "/dev/shm/looseleaf_ckpt",
    )
    path = os.path.join(arena_base, sid, name)
    return {
        "host_id": os.environ.get("LOOSELEAF_HOST_ID", ""),
        "name": name,
        "present": os.path.exists(path),
        "size": os.path.getsize(path) if os.path.exists(path) else 0,
    }


def _cleanup_remote_fn(sid: str) -> str:
    """Best-effort: delete every arena part for ``sid`` on this host."""
    import os
    arena_base = os.environ.get(
        "LOOSELEAF_CHECKPOINT_ARENA_DIR", "/dev/shm/looseleaf_ckpt",
    )
    sid_dir = os.path.join(arena_base, sid)
    if not os.path.isdir(sid_dir):
        return f"no-op on {sid_dir}"
    for name in os.listdir(sid_dir):
        try:
            os.unlink(os.path.join(sid_dir, name))
        except Exception:
            pass
    try:
        os.rmdir(sid_dir)
    except OSError:
        pass
    return f"cleaned {sid_dir}"


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #


class TestArenaCrossHostMigration:
    """End-to-end cross-host arena.bin transfer via ArenaOwnerActor.

    Each test:
    1. Picks two distinct hosts (writer = A, target = B).
    2. Seeds arena.bin on A through a Ray task pinned to A's raylet.
    3. Calls B's ArenaOwnerActor.pull_from(sid, src_host_id=A).
    4. Verifies B now has the same bytes as A (sha256).
    """

    def test_pull_from_roundtrips_arena_bytes(
        self, ray_session, lab_host_ids: Sequence[str],
    ) -> None:
        """Ground-truth check that MSG_ZEROCOPY transport round-trips
        bytes correctly between two hosts.

        A 4 MiB arena is enough to exceed the kernel's MSG_ZEROCOPY
        copy-fallback threshold (~10 KiB) so we know we're hitting the
        zero-copy fast path, not the kernel's silent fallback.
        """
        import ray
        from looseleaf_backend.arena_actor import (
            get_arena_actor,
        )

        if len(lab_host_ids) < 2:
            pytest.skip("need 2 hosts for cross-host pull")
        src_host, dst_host = lab_host_ids[0], lab_host_ids[1]
        sid = f"phase2-{uuid.uuid4().hex[:12]}"
        n_bytes = 4 * 1024 * 1024
        seed = 0xC0FFEE

        # 1. Seed on src.
        seed_fn = ray.remote(
            num_cpus=0,
            resources={HOST_RESOURCE_FMT.format(host_id=src_host): 0.01},
        )(_seed_arena_remote_fn)
        seed_info = ray.get(
            seed_fn.remote(sid, n_bytes, seed), timeout=30,
        )
        assert seed_info["arena_size"] == n_bytes, seed_info

        # 2. Read sha on src for comparison.
        read_fn_src = ray.remote(
            num_cpus=0,
            resources={HOST_RESOURCE_FMT.format(host_id=src_host): 0.01},
        )(_read_arena_sha_remote_fn)
        src_info = ray.get(read_fn_src.remote(sid, n_bytes), timeout=15)
        assert src_info["present"], src_info
        src_sha = src_info["sha256"]

        try:
            # 3. Pull from src to dst via dst's actor.
            dst_actor = get_arena_actor(dst_host)
            t0 = time.perf_counter()
            res = ray.get(
                dst_actor.pull_from.remote(sid, src_host),
                timeout=60,
            )
            elapsed = time.perf_counter() - t0
            assert res.get("ok"), f"pull_from returned not-ok: {res}"

            # 4. Verify dst has identical content (compare only the
            # logical n_bytes payload — hugetlbfs file size is the
            # page-aligned upper bound, with zero-padded slack).
            read_fn_dst = ray.remote(
                num_cpus=0,
                resources={
                    HOST_RESOURCE_FMT.format(host_id=dst_host): 0.01,
                },
            )(_read_arena_sha_remote_fn)
            dst_info = ray.get(
                read_fn_dst.remote(sid, n_bytes), timeout=15,
            )
            assert dst_info["present"], (
                f"arena.bin missing on dst host after pull_from: "
                f"src={src_info} dst={dst_info} pull_res={res}"
            )
            assert dst_info["sha256"] == src_sha, (
                f"sha mismatch (corruption!): src={src_sha} "
                f"dst={dst_info['sha256']} pull_elapsed={elapsed:.3f}s"
            )
        finally:
            # Best-effort cleanup on both hosts.
            for h in (src_host, dst_host):
                cleanup_fn = ray.remote(
                    num_cpus=0,
                    resources={HOST_RESOURCE_FMT.format(host_id=h): 0.01},
                )(_cleanup_remote_fn)
                try:
                    ray.get(cleanup_fn.remote(sid), timeout=10)
                except Exception:
                    pass

    def test_release_arena_bin_preserves_oob(
        self, ray_session, lab_host_ids: Sequence[str],
    ) -> None:
        """Migration-time ``release_arena_bin`` must unlink ``arena.bin``
        ONLY — ``oob_arena.bin`` and layout files must survive so future
        cross-host OOB pulls can still satisfy buffer-range requests
        from this host's authoritative copy. (CROSS_MACHINE_DESIGN.md
        §8.4 / §9.5.)
        """
        import ray
        from looseleaf_backend.arena_actor import (
            get_arena_actor,
        )

        host = lab_host_ids[0]
        sid = f"phase2-rel-{uuid.uuid4().hex[:12]}"

        try:
            # Plant arena.bin + a fake oob_arena.bin + layouts on host.
            seed_fn = ray.remote(
                num_cpus=0,
                resources={HOST_RESOURCE_FMT.format(host_id=host): 0.01},
            )(_seed_arena_remote_fn)
            seed_info = ray.get(
                seed_fn.remote(sid, 1 << 20, 0xBEEF), timeout=30,
            )
            assert seed_info["arena_size"] > 0

            def _plant_oob(sid: str) -> str:
                import mmap
                import os
                base = os.environ.get(
                    "LOOSELEAF_CHECKPOINT_ARENA_DIR", "/dev/shm/looseleaf_ckpt",
                )
                sess_base = os.environ.get(
                    "LOOSELEAF_CHECKPOINT_SESSION_DIR", base,
                )
                # oob_arena.bin lives on hugetlbfs (same arena base as
                # arena.bin), so write via mmap+ftruncate aligned to
                # the huge page size — plain open("wb") raises EINVAL.
                p_oob = os.path.join(base, sid, "oob_arena.bin")
                payload = b"oob-payload"
                HP_ALIGN = 2 * 1024 * 1024
                fd = os.open(p_oob, os.O_CREAT | os.O_RDWR, 0o644)
                try:
                    os.ftruncate(fd, HP_ALIGN)
                    mm = mmap.mmap(
                        fd, HP_ALIGN,
                        prot=mmap.PROT_READ | mmap.PROT_WRITE,
                        flags=mmap.MAP_SHARED,
                    )
                    try:
                        mm[:len(payload)] = payload
                    finally:
                        mm.close()
                finally:
                    os.close(fd)
                # Layout JSON on tmpfs — plain write OK.
                p_layout = os.path.join(
                    sess_base, sid, "oob_arena_layout.json",
                )
                os.makedirs(os.path.dirname(p_layout), exist_ok=True)
                with open(p_layout, "w") as f:
                    f.write("[]")
                return "ok"

            plant_fn = ray.remote(
                num_cpus=0,
                resources={HOST_RESOURCE_FMT.format(host_id=host): 0.01},
            )(_plant_oob)
            ray.get(plant_fn.remote(sid), timeout=10)

            # Migration-time release.
            actor = get_arena_actor(host)
            res = ray.get(
                actor.release_arena_bin.remote(sid), timeout=15,
            )
            assert res.get("ok"), res

            # arena.bin gone, oob_arena.bin still there.
            check = ray.remote(
                num_cpus=0,
                resources={HOST_RESOURCE_FMT.format(host_id=host): 0.01},
            )(_file_exists_remote_fn)
            arena_check = ray.get(check.remote(sid, "arena.bin"), timeout=10)
            oob_check = ray.get(check.remote(sid, "oob_arena.bin"), timeout=10)
            assert not arena_check["present"], (
                f"release_arena_bin failed to unlink arena.bin: {arena_check}"
            )
            assert oob_check["present"], (
                f"release_arena_bin destroyed oob_arena.bin "
                f"(should ONLY touch arena.bin): {oob_check}"
            )
        finally:
            cleanup_fn = ray.remote(
                num_cpus=0,
                resources={HOST_RESOURCE_FMT.format(host_id=host): 0.01},
            )(_cleanup_remote_fn)
            try:
                ray.get(cleanup_fn.remote(sid), timeout=10)
            except Exception:
                pass
