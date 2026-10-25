"""ARENA_POOL_DESIGN Phase 4 — cross-host pool RPC tests.

Two ``_ArenaOwnerActor`` instances in one process (no Ray runtime) act
as src/dst hosts. ``_get_actor_handle`` is monkeypatched so the receiver
can call ``src.pool_prepare_send_regions.remote(...)`` via a thin shim
that invokes the method directly. Wire protocol is real TCP +
``MsgZerocopySender`` / ``MsgZerocopyReceiver``; the only thing not
real is the Ray actor framework.

Test scope:
- prepare/pull roundtrip yields byte-identical region content
- idempotent skip when region_id already present locally
- partial skip when only some regions exist locally
- pool_free_regions release source slot after successful pull
- pool_release_all_hosts walks overlay + fires fan-out
- failure cases: unknown source region, oversized request
"""
from __future__ import annotations

import os
import socket
from pathlib import Path
from typing import Any, Iterator
from unittest import mock

import pytest

from looseleaf_backend.arena_actor import (
    OutOfPool,
    _ArenaOwnerActor,
    pool_owner_hgetall,
    pool_owner_hset,
)


MiB = 1 << 20


# --- fixtures -----------------------------------------------------------


def _check_msg_zerocopy_supported() -> bool:
    """Phase 4 tests need SO_ZEROCOPY (Linux 4.14+). Skip otherwise."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, 60, 1)  # SO_ZEROCOPY = 60
        return True
    except OSError:
        return False
    finally:
        sock.close()


_MSG_ZEROCOPY_OK = _check_msg_zerocopy_supported()


pytestmark = pytest.mark.skipif(
    not _MSG_ZEROCOPY_OK,
    reason="SO_ZEROCOPY unavailable on this kernel (need Linux 4.14+)",
)


@pytest.fixture
def actor_pair(tmp_path: Path) -> Iterator[tuple[
    _ArenaOwnerActor, _ArenaOwnerActor,
]]:
    """Two actors with separate 64 MiB pools — simulates host_src / host_dst."""
    src = _ArenaOwnerActor(
        host_id="src",
        fqdn="127.0.0.1",
        arena_base_dir=str(tmp_path / "src_arena"),
        session_base_dir=str(tmp_path / "src_sess"),
        pool_path=str(tmp_path / "src_pool.bin"),
        pool_size_bytes=64 * MiB,
    )
    dst = _ArenaOwnerActor(
        host_id="dst",
        fqdn="127.0.0.1",
        arena_base_dir=str(tmp_path / "dst_arena"),
        session_base_dir=str(tmp_path / "dst_sess"),
        pool_path=str(tmp_path / "dst_pool.bin"),
        pool_size_bytes=64 * MiB,
    )
    yield src, dst
    # cleanup
    for a in (src, dst):
        try:
            if a._pool_mm is not None:
                a._pool_mm.close()
            if a._pool_fd != -1:
                os.close(a._pool_fd)
        except Exception:
            pass


class _DirectRayShim:
    """Minimal shim so ``actor.method.remote(...)`` invokes the bound
    method synchronously and returns the result. The receiver's call
    site wraps the result in ``ray.get(ref)``; since our ``_DirectRayShim``
    returns the value directly, we monkeypatch ``ray.get`` to be the
    identity function during the test."""
    def __init__(self, target: Any, method_name: str):
        self._target = target
        self._method_name = method_name

    def remote(self, *args, **kwargs):
        return getattr(self._target, self._method_name)(*args, **kwargs)


class _DirectActorHandle:
    """Wraps an actor so each attribute access yields a _DirectRayShim."""
    def __init__(self, actor: _ArenaOwnerActor):
        self._actor = actor

    def __getattr__(self, name: str) -> _DirectRayShim:
        return _DirectRayShim(self._actor, name)


@pytest.fixture
def patched_actor_lookup(actor_pair):
    """Patch ``_get_actor_handle`` to return one of our local actors so
    that the receiver's ``src.pool_prepare_send_regions.remote(...)`` call
    actually hits the src actor in this process."""
    src, dst = actor_pair
    handles = {
        "src": _DirectActorHandle(src),
        "dst": _DirectActorHandle(dst),
    }
    with mock.patch(
        "looseleaf_backend.arena_actor._get_actor_handle",
        side_effect=lambda host: handles[host],
    ), mock.patch("ray.get", side_effect=lambda x: x):
        yield src, dst


# --- canary write helper ------------------------------------------------


def _seed_src_region(
    src: _ArenaOwnerActor, sid: str, region_id: int, nbytes: int,
    pattern: bytes = b"PHASE4",
) -> bytes:
    """Allocate (sid, region_id) on src and write a deterministic canary."""
    slot = src._pool.alloc_region(sid, region_id, nbytes)
    payload = (pattern * ((nbytes // len(pattern)) + 1))[:nbytes]
    src._pool_mm[slot.offset:slot.offset + nbytes] = payload
    return payload


# --- tests --------------------------------------------------------------


def test_pool_prepare_send_regions_returns_endpoint(actor_pair):
    src, _dst = actor_pair
    _seed_src_region(src, "s1", 1, 4096)
    endpoint = src.pool_prepare_send_regions("s1", [(1, 4096)])
    assert endpoint["host"] == "127.0.0.1"
    assert isinstance(endpoint["port"], int) and endpoint["port"] > 0
    assert len(endpoint["token_hex"]) == 32  # TOKEN_BYTES == 16 hex × 2
    assert endpoint["region_specs"] == [(1, 4096)]


def test_pool_prepare_send_regions_rejects_unknown_region(actor_pair):
    src, _dst = actor_pair
    with pytest.raises(ValueError, match="pool region absent"):
        src.pool_prepare_send_regions("s_missing", [(99, 4096)])


def test_pool_prepare_send_regions_rejects_oversized(actor_pair):
    src, _dst = actor_pair
    _seed_src_region(src, "s1", 1, 4096)
    with pytest.raises(ValueError, match="pool region too small"):
        src.pool_prepare_send_regions("s1", [(1, 8192)])


def test_pool_pull_regions_roundtrips_bytes(patched_actor_lookup):
    src, dst = patched_actor_lookup
    payload = _seed_src_region(src, "s1", 1, 4096, pattern=b"ABCDEF")
    result = dst.pool_pull_regions("s1", "src", [(1, 4096)])
    assert result["ok"] is True
    assert result["pulled"] == 1
    assert result["skipped_local"] == 0
    placements = result["placements"]
    assert len(placements) == 1
    placement = placements[0]
    assert placement["region_id"] == 1
    assert placement["size"] == 4096
    assert not placement["already_local"]
    # Byte-identical content under the destination's slot.
    dst_bytes = bytes(dst._pool_mm[
        placement["local_offset"]:placement["local_offset"] + 4096
    ])
    assert dst_bytes == payload


def test_pool_pull_regions_idempotent_skip(patched_actor_lookup):
    src, dst = patched_actor_lookup
    _seed_src_region(src, "s1", 1, 4096)
    # First pull — actually moves data.
    r1 = dst.pool_pull_regions("s1", "src", [(1, 4096)])
    assert r1["pulled"] == 1
    # Second pull — destination already has the region. Skip.
    r2 = dst.pool_pull_regions("s1", "src", [(1, 4096)])
    assert r2["pulled"] == 0
    assert r2["skipped_local"] == 1
    assert r2["placements"][0]["already_local"] is True


def test_pool_pull_regions_partial_idempotent(patched_actor_lookup):
    src, dst = patched_actor_lookup
    # Two source regions.
    _seed_src_region(src, "s1", 1, 4096, pattern=b"AAAA")
    _seed_src_region(src, "s1", 2, 8192, pattern=b"BBBB")
    # Pull only region 1 first.
    r1 = dst.pool_pull_regions("s1", "src", [(1, 4096)])
    assert r1["pulled"] == 1
    # Now request both — region 1 is local (skip), region 2 is pulled.
    r2 = dst.pool_pull_regions("s1", "src", [(1, 4096), (2, 8192)])
    assert r2["pulled"] == 1
    assert r2["skipped_local"] == 1
    # Both regions present in placements, in input order.
    assert {p["region_id"] for p in r2["placements"]} == {1, 2}


def test_pool_pull_regions_empty_request_ok(patched_actor_lookup):
    _src, dst = patched_actor_lookup
    r = dst.pool_pull_regions("s1", "src", [])
    assert r["ok"] is True
    assert r["pulled"] == 0
    assert r["skipped_local"] == 0


def test_pool_pull_regions_raises_when_pool_disabled(
    tmp_path, monkeypatch,
):
    # Force an actor without a pool: point the env at a non-existent
    # parent dir so the init guard skips pool boot. Lab machines have
    # /mnt/hugepages and would otherwise init a real pool.
    monkeypatch.setenv(
        "LOOSELEAF_ARENA_POOL_PATH",
        str(tmp_path / "missing-dir" / "pool.bin"),
    )
    a = _ArenaOwnerActor(
        host_id="x", fqdn="127.0.0.1",
        arena_base_dir=str(tmp_path / "arena"),
        session_base_dir=str(tmp_path / "sess"),
    )
    with pytest.raises(RuntimeError, match="not initialized"):
        a.pool_pull_regions("s1", "src", [(1, 4096)])


def test_pool_free_regions_releases_source_slot(actor_pair):
    src, _dst = actor_pair
    _seed_src_region(src, "s1", 1, 4096)
    _seed_src_region(src, "s1", 2, 8192)
    before = src._pool.total_allocated()
    result = src.pool_free_regions("s1", [1, 2])
    assert result["freed"] == 2
    assert result["missing"] == 0
    after = src._pool.total_allocated()
    assert after < before


def test_pool_free_regions_idempotent_on_missing(actor_pair):
    src, _dst = actor_pair
    result = src.pool_free_regions("s_nope", [42, 99])
    assert result["freed"] == 0
    assert result["missing"] == 2


# --- overlay + fan-out --------------------------------------------------


class _FakeRedis:
    """Minimal pipeline-style Redis stand-in for overlay tests."""
    def __init__(self):
        self._data: dict[str, dict[str, str]] = {}

    def pipeline(self):
        return _FakePipeline(self)

    def hgetall(self, key: str):
        return dict(self._data.get(key, {}))

    def delete(self, key: str):
        self._data.pop(key, None)

    def hset(self, key: str, field: str, value: str):
        self._data.setdefault(key, {})[field] = value

    def expire(self, key: str, _ttl: int):
        return True


class _FakePipeline:
    def __init__(self, parent: _FakeRedis):
        self._parent = parent
        self._ops: list[tuple] = []

    def hset(self, key: str, field: str, value: str):
        self._ops.append(("hset", key, field, value))
        return self

    def expire(self, key: str, ttl: int):
        self._ops.append(("expire", key, ttl))
        return self

    def execute(self):
        for op in self._ops:
            if op[0] == "hset":
                self._parent.hset(op[1], op[2], op[3])
            elif op[0] == "expire":
                self._parent.expire(op[1], op[2])
        self._ops.clear()


def test_pool_owner_hset_pipelines_and_expire():
    r = _FakeRedis()
    pool_owner_hset(r, "s1", {1: "host_a", -2: "host_b"})
    assert r.hgetall("looseleaf:session:s1:pool_owner") == {
        "1": "host_a", "-2": "host_b",
    }


def test_pool_owner_hgetall_returns_int_keys():
    r = _FakeRedis()
    pool_owner_hset(r, "s1", {5: "host_z"})
    out = pool_owner_hgetall(r, "s1")
    assert out == {5: "host_z"}


def test_pool_owner_hset_skips_when_redis_none():
    # Must not raise.
    pool_owner_hset(None, "s1", {1: "host_a"})


def test_pool_release_all_hosts_fans_out():
    r = _FakeRedis()
    pool_owner_hset(r, "s1", {1: "host_a", 2: "host_a", -3: "host_b"})
    # Seed a fingerprints key so we can assert it's dropped alongside
    # the overlay (session-end atomic teardown from Redis' perspective).
    r._data["looseleaf:session:s1:fingerprints"] = {"42": b"\x00" * 8}

    from looseleaf_backend.arena_actor import pool_release_all_hosts

    calls: list[tuple[str, str]] = []

    class _StubActor:
        def __init__(self, host: str):
            self._host = host
            self.pool_free_session = _StubRemote(self._host, calls)

    class _StubRemote:
        def __init__(self, host: str, sink: list):
            self._host = host
            self._sink = sink

        def remote(self, *, sid: str):
            self._sink.append((self._host, sid))
            return None

    with mock.patch(
        "looseleaf_backend.arena_actor.get_arena_actor",
        side_effect=lambda host: _StubActor(host),
    ):
        result = pool_release_all_hosts(r, "s1")

    # Expect: pool_free_session fired on each distinct host, BOTH the
    # overlay key AND the fingerprints key dropped.
    assert sorted(c[0] for c in calls) == ["host_a", "host_b"]
    assert all(c[1] == "s1" for c in calls)
    assert result["released_hosts"] == ["host_a", "host_b"]
    assert "looseleaf:session:s1:pool_owner" not in r._data
    assert "looseleaf:session:s1:fingerprints" not in r._data


def test_pool_release_all_hosts_excludes_self():
    r = _FakeRedis()
    pool_owner_hset(r, "s1", {1: "host_a", 2: "host_b"})

    from looseleaf_backend.arena_actor import pool_release_all_hosts

    calls: list[str] = []

    class _StubActor:
        def __init__(self, host: str):
            self.pool_free_session = type(
                "_R", (),
                {"remote": lambda _self, *, sid: calls.append(host)},
            )()

    with mock.patch(
        "looseleaf_backend.arena_actor.get_arena_actor",
        side_effect=lambda host: _StubActor(host),
    ):
        pool_release_all_hosts(r, "s1", exclude_host="host_a")

    assert calls == ["host_b"]


def test_pool_release_all_hosts_empty_overlay_still_deletes_key():
    r = _FakeRedis()
    # Stale key (perhaps left from a failed prior fan-out).
    r._data["looseleaf:session:s1:pool_owner"] = {}
    from looseleaf_backend.arena_actor import pool_release_all_hosts
    result = pool_release_all_hosts(r, "s1")
    assert result["released_hosts"] == []
    assert "looseleaf:session:s1:pool_owner" not in r._data


# --- unit blob transfer (Phase 4 second-leg) ----------------------------


def _seed_src_blob(
    src: _ArenaOwnerActor, sid: str, uid: int, payload: bytes,
) -> str:
    """Write a pkl blob on src's session_base/<sid>/unit_<uid>.g1.pkl
    (generation-qualified, 16·A1)."""
    session_dir = os.path.join(src._session_base, sid)
    os.makedirs(session_dir, exist_ok=True)
    path = os.path.join(session_dir, f"unit_{uid}.g1.pkl")
    with open(path, "wb") as f:
        f.write(payload)
    return path


def test_pool_prepare_send_blobs_returns_endpoint(actor_pair):
    src, _dst = actor_pair
    _seed_src_blob(src, "sblob", 8, b"hello-blob-8")
    _seed_src_blob(src, "sblob", 12, b"hello-blob-12-longer")
    endpoint = src.pool_prepare_send_blobs("sblob", ["unit_8.g1.pkl", "unit_12.g1.pkl"])
    assert endpoint["host"] == "127.0.0.1"
    assert isinstance(endpoint["port"], int) and endpoint["port"] > 0
    assert len(endpoint["token_hex"]) == 32
    # Parts come back as [filename, size] in the order we requested
    # (source preserves caller order for deterministic recv).
    assert endpoint["parts"] == [
        ["unit_8.g1.pkl", len(b"hello-blob-8")],
        ["unit_12.g1.pkl", len(b"hello-blob-12-longer")],
    ]


def test_pool_prepare_send_blobs_empty_when_no_files(actor_pair):
    src, _dst = actor_pair
    # No blob on disk at all → port=0 and parts=[].
    endpoint = src.pool_prepare_send_blobs("missing_sid", ["unit_1.g1.pkl", "unit_2.g1.pkl", "unit_3.g1.pkl"])
    assert endpoint["port"] == 0
    assert endpoint["parts"] == []
    assert endpoint["token_hex"] == ""


def test_pool_prepare_send_blobs_filters_missing(actor_pair):
    src, _dst = actor_pair
    _seed_src_blob(src, "smix", 1, b"present")
    endpoint = src.pool_prepare_send_blobs("smix", ["unit_1.g1.pkl", "unit_99.g1.pkl"])
    # uid 99 absent on src → silently dropped from parts. Filename
    # form means we look for ``unit_1.g1.pkl`` exactly.
    assert endpoint["parts"] == [["unit_1.g1.pkl", len(b"present")]]
    assert endpoint["port"] > 0


def test_pool_prepare_send_blobs_does_not_ship_fingerprints(actor_pair, tmp_path):
    """fingerprints baseline now lives in Redis, NOT alongside unit
    pkls in the MSG_ZEROCOPY bundle. A stray fingerprints.json on the
    src's session_dir (e.g. left over from a pre-migration version)
    must be ignored by ``pool_prepare_send_blobs``."""
    src, _dst = actor_pair
    _seed_src_blob(src, "snofs", 8, b"unit-only")
    # Leave a stale fs file behind from a hypothetical old version.
    legacy_path = os.path.join(
        src._session_base, "snofs", "fingerprints.json",
    )
    with open(legacy_path, "wb") as f:
        f.write(b'{"42": [999]}')
    endpoint = src.pool_prepare_send_blobs("snofs", ["unit_8.g1.pkl"])
    # Only the pkl is in parts; the legacy fingerprints.json is NOT
    # picked up. Bundle stays closure-scoped.
    assert endpoint["parts"] == [["unit_8.g1.pkl", len(b"unit-only")]]


def test_pull_unit_blobs_roundtrips_bytes(patched_actor_lookup):
    src, dst = patched_actor_lookup
    payload_a = b"unit-A-pickle-stream-" + (b"\x00\x11\x22" * 100)
    payload_b = b"unit-B-pickle-stream-" + (b"\x33\x44\x55" * 50)
    _seed_src_blob(src, "s_rt", 8, payload_a)
    _seed_src_blob(src, "s_rt", 12, payload_b)
    result = dst.pull_unit_blobs("s_rt", "src", ["unit_8.g1.pkl", "unit_12.g1.pkl"])
    assert result["ok"] is True
    assert result["pulled"] == 2
    assert result["skipped_local"] == 0
    assert result["missing"] == 0
    assert result["bytes"] == len(payload_a) + len(payload_b)
    # Byte-identical content on destination.
    dst_dir = os.path.join(dst._session_base, "s_rt")
    with open(os.path.join(dst_dir, "unit_8.g1.pkl"), "rb") as f:
        assert f.read() == payload_a
    with open(os.path.join(dst_dir, "unit_12.g1.pkl"), "rb") as f:
        assert f.read() == payload_b


def test_pull_unit_blobs_idempotent_skip(patched_actor_lookup):
    src, dst = patched_actor_lookup
    payload = b"unit-idempotent" * 200
    _seed_src_blob(src, "s_idem", 1, payload)
    # First pull moves data.
    r1 = dst.pull_unit_blobs("s_idem", "src", ["unit_1.g1.pkl"])
    assert r1["pulled"] == 1 and r1["skipped_local"] == 0
    # Second pull short-circuits because dst already has the file.
    r2 = dst.pull_unit_blobs("s_idem", "src", ["unit_1.g1.pkl"])
    assert r2["pulled"] == 0 and r2["skipped_local"] == 1


def test_pull_unit_blobs_partial_missing_on_src(patched_actor_lookup):
    src, dst = patched_actor_lookup
    _seed_src_blob(src, "s_part", 8, b"only-8-present")
    # Request 3 uids; only uid 8 exists on src.
    result = dst.pull_unit_blobs("s_part", "src", ["unit_8.g1.pkl", "unit_99.g1.pkl", "unit_100.g1.pkl"])
    assert result["pulled"] == 1
    assert result["missing"] == 2
    assert result["skipped_local"] == 0
    assert result["bytes"] == len(b"only-8-present")
    # No .tmp or final files leaked for the missing uids.
    dst_dir = os.path.join(dst._session_base, "s_part")
    files = set(os.listdir(dst_dir))
    assert "unit_8.g1.pkl" in files
    assert not any("unit_99" in n for n in files)
    assert not any("unit_100" in n for n in files)


def test_pull_unit_blobs_empty_request_ok(patched_actor_lookup):
    _src, dst = patched_actor_lookup
    result = dst.pull_unit_blobs("s_empty", "src", [])
    assert result["pulled"] == 0
    assert result["skipped_local"] == 0
    assert result["missing"] == 0


def test_pull_unit_blobs_all_missing_returns_clean(patched_actor_lookup):
    _src, dst = patched_actor_lookup
    # Nothing seeded on src at all.
    result = dst.pull_unit_blobs("s_none", "src", ["unit_1.g1.pkl", "unit_2.g1.pkl", "unit_3.g1.pkl"])
    assert result["pulled"] == 0
    assert result["missing"] == 3
    assert result["bytes"] == 0


    # Destination dir might be created (os.makedirs ran) but no .pkl
    # files should be present.
    dst_dir = os.path.join(dst._session_base, "s_none")
    if os.path.isdir(dst_dir):
        assert not any(n.endswith(".pkl") for n in os.listdir(dst_dir))
