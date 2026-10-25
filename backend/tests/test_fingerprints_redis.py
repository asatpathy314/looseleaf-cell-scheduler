"""ARENA_POOL_DESIGN — ChunkedDirtyTracker fingerprints persisted to Redis.

Replaces the legacy ``/dev/shm/looseleaf_ckpt/<sid>/fingerprints.json``
filesystem path. Tests verify the Redis HASH serde roundtrip and the
session-end DEL cleanup without requiring a real Redis or CUDA.
"""
from __future__ import annotations

import struct
from typing import Any
from unittest import mock

import pytest
import torch

from looseleaf_backend.checkpoint import (
    ChunkedDirtyTracker,
    FINGERPRINTS_KEY_FMT,
    delete_session_fingerprints,
    reload_fingerprints,
    save_fingerprints,
)


class _FakeRedis:
    """Minimal Redis stand-in: HASH + pipeline + delete + hgetall."""

    def __init__(self):
        self._data: dict[str, dict[str, bytes]] = {}
        self._expires: dict[str, int] = {}

    def pipeline(self):
        return _FakePipeline(self)

    def hgetall(self, key: str):
        return dict(self._data.get(key, {}))

    def hset(self, key: str, field: str, value: bytes):
        self._data.setdefault(key, {})[field] = value

    def delete(self, key: str):
        self._data.pop(key, None)
        self._expires.pop(key, None)

    def expire(self, key: str, ttl: int):
        self._expires[key] = ttl


class _FakePipeline:
    def __init__(self, parent: _FakeRedis):
        self._parent = parent
        self._ops: list[tuple[Any, ...]] = []

    def hset(self, key: str, field: str, value: bytes):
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


def _seed_tracker(tracker: ChunkedDirtyTracker, mapping: dict[int, list[int]]):
    """Inject CPU int64 fingerprint tensors keyed by SID."""
    for sid, fp_list in mapping.items():
        tracker.set_fingerprint(
            sid, torch.tensor(fp_list, dtype=torch.int64),
        )


def _make_storage(device_type: str) -> torch.UntypedStorage:
    """Build a tiny storage whose ``.device.type`` matches ``device_type``.
    The fingerprint reload filters by this; the bytes are irrelevant
    here since we only check that the filter path fires correctly."""
    if device_type == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("CUDA unavailable for cuda-device test path")
        return torch.empty(1, device="cuda").untyped_storage()
    return torch.empty(1, device="cpu").untyped_storage()


# ---- save_fingerprints -------------------------------------------------


def test_save_fingerprints_writes_packed_int64_per_sid():
    """Each SID's fingerprint list is HSET-ed as big-endian int64
    bytes. Pipelined to a single round-trip; key carries the 7-day
    TTL alongside the other Phase 4 session keys."""
    tracker = ChunkedDirtyTracker()
    _seed_tracker(tracker, {
        42: [100, 200, 300],
        43: [400, 500],
    })
    redis = _FakeRedis()

    written = save_fingerprints("sess1", tracker, redis)

    key = FINGERPRINTS_KEY_FMT.format(sid="sess1")
    assert written == 2
    stored = redis.hgetall(key)
    assert set(stored) == {"42", "43"}
    assert stored["42"] == struct.pack(">3q", 100, 200, 300)
    assert stored["43"] == struct.pack(">2q", 400, 500)
    # TTL set on the key.
    assert redis._expires.get(key) == 7 * 24 * 3600


def test_save_fingerprints_skips_when_redis_none():
    tracker = ChunkedDirtyTracker()
    _seed_tracker(tracker, {1: [1, 2]})
    assert save_fingerprints("sess1", tracker, None) == 0


def test_save_fingerprints_skips_empty_tracker():
    tracker = ChunkedDirtyTracker()
    redis = _FakeRedis()
    written = save_fingerprints("sess1", tracker, redis)
    assert written == 0
    # No HSET fired → key absent.
    assert FINGERPRINTS_KEY_FMT.format(sid="sess1") not in redis._data


def test_save_fingerprints_handles_redis_failure_gracefully():
    """Best-effort: a Redis exception is swallowed and the worker keeps
    going. Next save will retry — the local tracker still has the
    in-memory baselines so no data corruption results."""
    tracker = ChunkedDirtyTracker()
    _seed_tracker(tracker, {1: [42]})

    class _BrokenRedis(_FakeRedis):
        def pipeline(self):
            raise RuntimeError("redis is on fire")

    written = save_fingerprints("sess1", tracker, _BrokenRedis())
    assert written == 0


# ---- reload_fingerprints -----------------------------------------------


def test_reload_fingerprints_unpacks_into_tracker():
    """Big-endian int64 bytes from Redis HASH are unpacked into
    int64 tensors on the storage's device. Restored SIDs filter so
    a Redis HASH carrying entries for non-restored SIDs ignores them."""
    redis = _FakeRedis()
    key = FINGERPRINTS_KEY_FMT.format(sid="sess1")
    redis.hset(key, "42", struct.pack(">3q", 100, 200, 300))
    redis.hset(key, "43", struct.pack(">2q", 400, 500))
    # Add a SID Redis has but the worker didn't restore.
    redis.hset(key, "99", struct.pack(">1q", 99999))

    tracker = ChunkedDirtyTracker()
    # Mark sid 42 and 43 as restored; 99 absent → filtered out.
    storages = {
        42: _make_storage("cuda"),
        43: _make_storage("cuda"),
    }

    loaded = reload_fingerprints("sess1", tracker, storages, redis)
    assert loaded == 2
    raw = tracker.get_raw_fingerprints()
    assert set(raw) == {42, 43}
    assert raw[42].tolist() == [100, 200, 300]
    assert raw[43].tolist() == [400, 500]


def test_reload_fingerprints_skips_cpu_storages():
    """Only cuda storages get fingerprints reloaded. CPU SIDs are not
    on the GPU dirty-tracking path."""
    redis = _FakeRedis()
    key = FINGERPRINTS_KEY_FMT.format(sid="sess_cpu")
    redis.hset(key, "1", struct.pack(">1q", 42))

    tracker = ChunkedDirtyTracker()
    storages = {1: _make_storage("cpu")}

    loaded = reload_fingerprints("sess_cpu", tracker, storages, redis)
    assert loaded == 0
    assert tracker.get_raw_fingerprints() == {}


def test_reload_fingerprints_handles_empty_redis_hash():
    """Cold cluster bring-up: no Redis key yet → reload is a no-op,
    not an error. Tracker stays empty → next save treats everything as
    new (full DMA), which matches the legacy fs-absent behavior."""
    redis = _FakeRedis()
    tracker = ChunkedDirtyTracker()
    storages = {1: _make_storage("cuda")}
    assert reload_fingerprints("none_yet", tracker, storages, redis) == 0
    assert tracker.get_raw_fingerprints() == {}


def test_reload_fingerprints_skips_when_redis_none():
    tracker = ChunkedDirtyTracker()
    storages = {1: _make_storage("cuda")}
    assert reload_fingerprints("sess1", tracker, storages, None) == 0


def test_reload_fingerprints_skips_corrupt_entry():
    """A field whose byte length isn't a multiple of 8 is corrupt
    (truncated write?). Skip it instead of poisoning the tracker with
    a wrong fingerprint."""
    redis = _FakeRedis()
    key = FINGERPRINTS_KEY_FMT.format(sid="sess_bad")
    redis.hset(key, "1", b"\x00" * 7)   # 7 bytes — not a multiple of 8
    redis.hset(key, "2", struct.pack(">2q", 10, 20))   # OK

    tracker = ChunkedDirtyTracker()
    storages = {
        1: _make_storage("cuda"),
        2: _make_storage("cuda"),
    }
    loaded = reload_fingerprints("sess_bad", tracker, storages, redis)
    assert loaded == 1
    assert 1 not in tracker.get_raw_fingerprints()
    assert tracker.get_raw_fingerprints()[2].tolist() == [10, 20]


# ---- roundtrip ---------------------------------------------------------


def test_save_reload_roundtrip_byte_identical():
    """End-to-end: save a tracker's fingerprints, drop the tracker,
    reload from Redis — every restored SID has byte-identical
    fingerprints in the new tracker."""
    redis = _FakeRedis()
    src_tracker = ChunkedDirtyTracker()
    _seed_tracker(src_tracker, {
        1: [0, 1, 2, 3, 4],
        2: [-1, -2, -3],
        3: [9223372036854775807],   # int64 max
    })
    written = save_fingerprints("rt", src_tracker, redis)
    assert written == 3

    dst_tracker = ChunkedDirtyTracker()
    storages = {sid: _make_storage("cuda") for sid in (1, 2, 3)}
    loaded = reload_fingerprints("rt", dst_tracker, storages, redis)
    assert loaded == 3

    src_raw = src_tracker.get_raw_fingerprints()
    dst_raw = dst_tracker.get_raw_fingerprints()
    for sid in src_raw:
        assert dst_raw[sid].tolist() == src_raw[sid].cpu().tolist()


# ---- delete_session_fingerprints --------------------------------------


def test_delete_session_fingerprints_drops_key():
    redis = _FakeRedis()
    key = FINGERPRINTS_KEY_FMT.format(sid="sess_dead")
    redis.hset(key, "1", struct.pack(">1q", 42))
    assert key in redis._data

    delete_session_fingerprints("sess_dead", redis)
    assert key not in redis._data


def test_delete_session_fingerprints_handles_none_redis():
    # Must not raise.
    delete_session_fingerprints("sess1", None)


def test_delete_session_fingerprints_idempotent_on_missing_key():
    redis = _FakeRedis()
    # Key doesn't exist.
    delete_session_fingerprints("never_existed", redis)
    # Still must not exist.
    assert FINGERPRINTS_KEY_FMT.format(sid="never_existed") not in redis._data
