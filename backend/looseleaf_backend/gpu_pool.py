# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
from __future__ import annotations

import asyncio
import os
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any, Iterable, Optional, Protocol

import logging


@dataclass(frozen=True)
class GpuPoolConfig:
    prefix: str = "looseleaf:gpu"
    devices: tuple[str, ...] = ()
    worker_host: str = "127.0.0.1"
    container_port: int = 9000
    worker_ports: tuple[int, ...] = ()
    # Cross-machine: host_id scopes pool-internal keys (pool/container/lease)
    # so multiple hosts writing to the same Redis don't collide. Session
    # keys remain cross-host (one session may span CPU and GPU hosts).
    host_id: str = "default"


LOGGER = logging.getLogger(__name__)


def _require_host_id() -> str:
    """LOOSELEAF_HOST_ID is required — a silent "default" would scope
    every Redis key to a phantom host (09-config-contract 1.4: delete
    the divergent silent defaults; host_agent is the pattern)."""
    hid = os.getenv("LOOSELEAF_HOST_ID", "").strip()
    if not hid:
        raise RuntimeError(
            "LOOSELEAF_HOST_ID is required (set by bringup scripts / "
            "the zygote fork; see docs/design/09-config-contract.md)"
        )
    return hid


# ----------------------------------------------------------------------
# BUSY marker
#
# Per-container Redis key ``container:{name}:transitioning`` is a
# single-bit BUSY signal: any value present means "this worker has work
# in flight; do not evict it" (BUSY-exclusion, invariant I2). Cleared
# on the normal try/finally path.
#
# Batch 2 Phase C: every marker is a lease — SET always carries a TTL.
# Bounded windows (spawn, evict) get a one-shot TTL sized to the window;
# the unbounded window (/run BUSY, arbitrarily long training cells) is
# renewed by the worker's LivenessLease (renew_also) so death = silence
# = expiry, and recover_leaked_devices can reclaim a worker that died
# mid-cell instead of skipping its stale marker forever.
# ----------------------------------------------------------------------


def _transitioning_key(prefix: str, host_id: str, container_name: str) -> str:
    return f"{prefix}:host:{host_id}:container:{container_name}:transitioning"


def set_container_busy(
    redis_client: Any,
    *,
    prefix: str,
    host_id: str,
    container_name: str,
    ttl: int,
) -> None:
    """Mark ``container_name`` as BUSY, for at most ``ttl`` seconds.

    The marker is a lease: a caller whose window can outlive ``ttl``
    (the /run BUSY window) must renew it (LivenessLease.renew_also);
    bounded windows just size ``ttl`` generously. Either way a dead
    claimant's marker expires instead of blocking recovery forever.

    Exposed at module level so worker processes can call it directly
    (mirrors the layering of clear_container_busy below).
    """
    key = _transitioning_key(prefix, host_id, container_name)
    try:
        redis_client.set(key, "1", ex=max(1, int(ttl)))
    except Exception as exc:
        LOGGER.warning(
            "set_container_busy failed: name=%s err=%s",
            container_name, exc,
        )


def clear_container_busy(
    redis_client: Any,
    *,
    prefix: str,
    host_id: str,
    container_name: str,
) -> None:
    """Clear the BUSY marker. Idempotent; safe if absent."""
    key = _transitioning_key(prefix, host_id, container_name)
    try:
        redis_client.delete(key)
    except Exception as exc:
        LOGGER.warning(
            "clear_container_busy failed: name=%s err=%s",
            container_name, exc,
        )


class GpuWorkerManager(Protocol):
    def generate_container_name(self) -> str: ...

    def start_container(
        self,
        *,
        gpu_device: Optional[str] = None,
        host_port: Optional[int] = None,
        container_port: Optional[int] = None,
        container_name: Optional[str] = None,
    ) -> Optional[str]: ...

    def stop_container(self, container_id: str) -> None: ...


class RedisGpuPool:
    def __init__(self, *, redis_client: Any, config: GpuPoolConfig) -> None:
        self._redis = redis_client
        self._config = config

    @classmethod
    def from_env(cls) -> RedisGpuPool:
        """Worker-side constructor: (redis, host_id) only.

        Workers use the pool for markers, transition locks, routing-key
        cleanup and device/port release — never for capacity decisions.
        Device/port/capacity facts live in host.json and reach Redis
        through the host's bringup (initialize_pool / reconcile_pool on
        the registry path); their env twins are deleted
        (09-config-contract 1.2).
        """
        from looseleaf_backend._redis import client_from_env

        return cls(
            redis_client=client_from_env(blocking=True),
            config=GpuPoolConfig(
                prefix="looseleaf:gpu",
                host_id=_require_host_id(),
            ),
        )

    # ------------------------------------------------------------------
    # Redis key construction
    #
    # Pool-internal keys (pool:*, container:*) are host-scoped so multiple
    # hosts writing to the same Redis do not collide on port pools or
    # container registries. Session keys stay cross-host: a session may
    # dispatch CPU cells on one host and GPU cells on another, and both
    # sides need to read the same session record.
    # ------------------------------------------------------------------

    def _host_scoped(self, suffix: str) -> str:
        return (
            f"{self._config.prefix}:host:{self._config.host_id}:{suffix}"
        )

    def _available_key(self) -> str:
        return self._host_scoped("pool:available")

    def _init_key(self) -> str:
        return self._host_scoped("pool:initialized")

    def _all_key(self) -> str:
        return self._host_scoped("pool:all")

    def _available_device_key(self) -> str:
        return self._host_scoped("pool:devices:available")

    def _available_port_key(self) -> str:
        return self._host_scoped("pool:ports:available")

    def _session_device_key(self, session_id: str) -> str:
        return f"{self._config.prefix}:session:{session_id}:device"

    def _session_worker_url_key(self, session_id: str) -> str:
        return f"{self._config.prefix}:session:{session_id}:worker_url"

    def _session_num_gpus_key(self, session_id: str) -> str:
        return f"{self._config.prefix}:session:{session_id}:num_gpus"

    def get_session_num_gpus(self, session_id: str) -> Optional[int]:
        """Get the number of GPUs allocated for a session."""
        raw = self._decode(self._redis.get(self._session_num_gpus_key(session_id)))
        if raw is None:
            return None
        try:
            return int(raw)
        except Exception:
            return None

    def _container_device_key(self, container_id: str) -> str:
        return self._host_scoped(f"container:{container_id}:device")

    def _container_port_key(self, container_id: str) -> str:
        return self._host_scoped(f"container:{container_id}:port")

    def _container_name_key(self, container_id: str) -> str:
        return self._host_scoped(f"container:{container_id}:name")

    def _ready_key(self, container_name: str) -> str:
        return self._host_scoped(f"container:{container_name}:ready")

    def _ready_flag_key(self, container_name: str) -> str:
        return self._host_scoped(f"container:{container_name}:ready_flag")

    def _transitioning_key(self, container_name: str) -> str:
        return self._host_scoped(f"container:{container_name}:transitioning")

    def set_transitioning(
        self,
        container_name: str,
        *,
        ttl: int,
    ) -> None:
        """Mark ``container_name`` as BUSY for at most ``ttl`` seconds.
        The marker is a single bit (key exists / not); lease semantics:
        see module header.
        """
        set_container_busy(
            self._redis,
            prefix=self._config.prefix,
            host_id=self._config.host_id,
            container_name=container_name,
            ttl=ttl,
        )

    def clear_transitioning(self, container_name: str) -> None:
        clear_container_busy(
            self._redis,
            prefix=self._config.prefix,
            host_id=self._config.host_id,
            container_name=container_name,
        )

    def get_container_port(self, container_id: str) -> Optional[int]:
        """Read the worker port bound to a container.

        Exposed so callers outside this module (dispatcher, endpoints) do
        not need to construct host-scoped Redis keys by hand.
        """
        raw = self._decode(
            self._redis.get(self._container_port_key(container_id))
        )
        if raw is None:
            return None
        try:
            return int(raw)
        except Exception:
            return None

    def _warmup_flag_key(self, session_id: str) -> str:
        return f"{self._config.prefix}:session:{session_id}:warmup_done"

    def _warmup_signal_key(self, session_id: str) -> str:
        return f"{self._config.prefix}:session:{session_id}:warmup_signal"

    def set_warmup_done(self, session_id: str, ttl: int = 120) -> None:
        """Mark that speculation warmup is complete for this session."""
        key = self._warmup_flag_key(session_id)
        self._redis.set(key, "1", ex=ttl)
        # Push signal for BLPOP consumer (dispatcher).
        # Only one consumer, so no race condition.
        sig_key = self._warmup_signal_key(session_id)
        self._redis.rpush(sig_key, "1")
        self._redis.expire(sig_key, ttl)

    def is_warmup_done(self, session_id: str) -> bool:
        return self._decode(self._redis.get(self._warmup_flag_key(session_id))) == "1"

    def wait_for_warmup(
        self, session_id: str, timeout_seconds: float = 15.0
    ) -> bool:
        """Wait for speculation warmup to complete via BLPOP (instant)."""
        if self.is_warmup_done(session_id):
            return True
        result = self._redis.blpop(
            self._warmup_signal_key(session_id),
            timeout=int(timeout_seconds),
        )
        return result is not None or self.is_warmup_done(session_id)

    def _session_key(self, session_id: str) -> str:
        return f"{self._config.prefix}:session:{session_id}:gpu"

    # ------------------------------------------------------------------
    # Transition lock (per-session worker lifecycle state machine)
    #
    # At most one lifecycle transition may be active per session at any
    # time.  States: "starting" (spawn / prefetch cold-path in progress)
    # and "stopping" (idle-timeout shutdown in progress).
    #
    # Implementation: a single SET NX key whose value is "state:token".
    # The TTL is a crash-safety net — if the holder dies without
    # releasing, the key expires and a new transition can proceed.
    # A companion list key is used for BLPOP signaling (instant wakeup).
    # ------------------------------------------------------------------

    def _transition_lock_key(self, session_id: str) -> str:
        return f"{self._config.prefix}:session:{session_id}:transition"

    def _transition_done_key(self, session_id: str) -> str:
        return f"{self._config.prefix}:session:{session_id}:transition_done"

    _TRANSITION_RELEASE_LUA = (
        "local v = redis.call('GET', KEYS[1])\n"
        "if v and string.find(v, ARGV[1], 1, true) then\n"
        "  redis.call('DEL', KEYS[1])\n"
        "  return 1\n"
        "end\n"
        "return 0\n"
    )

    def acquire_transition_lock(
        self, session_id: str, state: str, ttl: int = 120,
    ) -> Optional[str]:
        """Try to acquire the per-session transition lock.

        Returns a token string on success, None if another transition is
        already active.  The *ttl* is a crash-safety net; normal callers
        release explicitly via :meth:`release_transition_lock`.
        """
        token = uuid.uuid4().hex
        value = f"{state}:{token}"
        ok = self._redis.set(
            self._transition_lock_key(session_id),
            value,
            nx=True,
            ex=max(1, ttl),
        )
        if ok:
            self._redis.delete(self._transition_done_key(session_id))
            return token
        return None

    def release_transition_lock(
        self, session_id: str, token: str,
    ) -> bool:
        """Release the transition lock (CAS) and push a done signal.

        The done signal is pushed **only** when the CAS succeeds.  If the
        lock has already expired or been taken by a new holder, pushing a
        signal would spuriously wake waiters who should keep waiting for
        the new holder.

        Returns True if we still held the lock (normal path), False if
        the key had already expired or was taken by someone else.
        """
        key = self._transition_lock_key(session_id)
        released = self._redis.eval(
            self._TRANSITION_RELEASE_LUA, 1, key, token,
        )
        if released == 1:
            done_key = self._transition_done_key(session_id)
            self._redis.rpush(done_key, "1")
            self._redis.expire(done_key, 30)
        return released == 1

    def get_transition_state(self, session_id: str) -> Optional[str]:
        """Read the current transition state ("starting" / "stopping" / None)."""
        raw = self._decode(
            self._redis.get(self._transition_lock_key(session_id))
        )
        if raw is None:
            return None
        return raw.split(":", 1)[0] if ":" in raw else raw

    def wait_for_transition_done(
        self, session_id: str, poll_seconds: int = 5,
    ) -> None:
        """Block until no transition is active for this session.

        Loops BLPOP + state-check until ``get_transition_state`` returns
        None.  The lock's TTL (default 120 s) guarantees termination even
        if the holder crashes without releasing.  *poll_seconds* is the
        BLPOP re-check interval, **not** a give-up timeout.
        """
        done_key = self._transition_done_key(session_id)
        while self.get_transition_state(session_id) is not None:
            self._redis.blpop(done_key, timeout=poll_seconds)

    # ------------------------------------------------------------------
    # Evict lock (Phase 3: serializes placement decisions per victim)
    #
    # Per-victim_sid SETNX lock held by the placement layer for the
    # duration of an evict orchestration (POST /evict + advance_clock).
    # Mirrors transition_lock's pattern but simpler: the value is just
    # a token (no state encoding) because the lock has only one purpose.
    #
    # Concurrent placements that pick the same victim:
    #   - Winner: SETNX succeeds → /evict the victim → release lock,
    #     rpush done-signal.
    #   - Loser: SETNX fails → skip to next victim candidate OR
    #     ``wait_evict_done`` for a re-decision (caller's policy).
    #
    # TTL is a crash-safety net for the placement holder. /evict's
    # realistic latency is 5-10s; 20s gives buffer for GC / network
    # jitter without making R1 contention significantly worse.
    # ------------------------------------------------------------------

    def _evict_lock_key(self, victim_sid: str) -> str:
        # Cross-host: evict_lock is session-keyed (not host-scoped),
        # because a session lives on one host at a time and the lock
        # identifies "this session is being evicted globally".
        return f"{self._config.prefix}:evict_lock:{victim_sid}"

    def _evict_done_key(self, victim_sid: str) -> str:
        return f"{self._config.prefix}:evict_done:{victim_sid}"

    _EVICT_RELEASE_LUA = (
        "local v = redis.call('GET', KEYS[1])\n"
        "if v and v == ARGV[1] then\n"
        "  redis.call('DEL', KEYS[1])\n"
        "  return 1\n"
        "end\n"
        "return 0\n"
    )

    def acquire_evict_lock(
        self, victim_sid: str, ttl: int = 20,
    ) -> Optional[str]:
        """Acquire the per-victim evict lock.

        Returns a token on success, None if another placement is
        already evicting this victim. Caller releases via
        :meth:`release_evict_lock` with the token; the TTL is the
        crash-safety net.
        """
        token = uuid.uuid4().hex
        try:
            ok = self._redis.set(
                self._evict_lock_key(victim_sid),
                token,
                nx=True,
                ex=max(1, ttl),
            )
        except Exception as exc:
            LOGGER.warning(
                "acquire_evict_lock failed: sid=%s err=%s",
                victim_sid, exc,
            )
            return None
        if ok:
            try:
                self._redis.delete(self._evict_done_key(victim_sid))
            except Exception:
                pass
            return token
        return None

    def release_evict_lock(
        self, victim_sid: str, token: str,
    ) -> bool:
        """Release the evict lock (CAS on token) and push done-signal.

        The done-signal is rpush'd only when the CAS succeeds — if the
        lock had already expired or been taken by a new holder, pushing
        a signal would spuriously wake waiters who should keep waiting
        for the new holder.

        Returns True if we still held the lock (normal path), False if
        the key had already expired or was taken by someone else.
        """
        key = self._evict_lock_key(victim_sid)
        try:
            released = self._redis.eval(
                self._EVICT_RELEASE_LUA, 1, key, token,
            )
        except Exception as exc:
            LOGGER.warning(
                "release_evict_lock failed: sid=%s err=%s",
                victim_sid, exc,
            )
            return False
        if released == 1:
            try:
                done_key = self._evict_done_key(victim_sid)
                self._redis.rpush(done_key, "1")
                self._redis.expire(done_key, 30)
            except Exception:
                pass
        return released == 1

    def wait_evict_done(
        self, victim_sid: str, poll_seconds: int = 5,
    ) -> None:
        """Block until the evict_lock for ``victim_sid`` is gone.

        Loops BLPOP + key-existence check. The lock's TTL guarantees
        termination even if the holder crashes. ``poll_seconds`` is the
        BLPOP re-check interval, not a give-up timeout. Callers usually
        prefer skip-to-next-victim over waiting; this helper is provided
        for completeness.
        """
        done_key = self._evict_done_key(victim_sid)
        lock_key = self._evict_lock_key(victim_sid)
        while True:
            try:
                if not self._redis.exists(lock_key):
                    return
                self._redis.blpop(done_key, timeout=poll_seconds)
            except Exception:
                # Redis hiccup: bail rather than spin forever.
                return

    @staticmethod
    def _decode(value: Any) -> Optional[str]:
        if value is None:
            return None
        if isinstance(value, bytes):
            return value.decode("utf-8")
        return str(value)

    def initialize_pool(self) -> None:
        # Initialize the pool once per Redis instance.
        if not self._redis.set(self._init_key(), str(time.time()), nx=True):
            return
        # On-demand mode: do not pre-create containers. Containers are started
        # when acquired and stopped on release/TTL.
        if self._config.devices:
            self._redis.rpush(self._available_device_key(), *self._config.devices)
        if self._config.worker_ports:
            self._redis.rpush(
                self._available_port_key(), *self._config.worker_ports
            )

    def reconcile_pool(self) -> dict:
        """Bringup-time accounting repair (Batch 2 Phase D): rebuild the
        available device/port free-lists as (expected from host config)
        minus (held by tracked containers).

        Heals drift the TTL/lease recovery net cannot model: duplicate
        free-list entries from a historic double release, entries lost
        to a crashed pipeline, host.json growing a device. It is
        non-destructive to live workers — anything a tracked container
        holds stays out of the free-lists — unlike sessions.sh
        reset-pool, which tears everything down.

        Contract: call at host bringup, quiescent (no spawn in flight —
        a device LPOPped by an in-flight acquire but not yet bound to
        its container key would be double-added). Only meaningful on
        the host that owns the resources: a no-op ({"skipped": True})
        when the in-memory config lists no devices/ports, so a server-
        side pool for a remote host can never clear that host's lists.
        """
        expected_devices = [str(d) for d in (self._config.devices or ())]
        expected_ports = [str(p) for p in (self._config.worker_ports or ())]
        if not expected_devices and not expected_ports:
            return {"skipped": True}
        in_use_devices: set = set()
        in_use_ports: set = set()
        for raw_id in self._redis.smembers(self._all_key()):
            cid = self._decode(raw_id)
            if not cid:
                continue
            dev = self._decode(
                self._redis.get(self._container_device_key(cid))
            )
            if dev:
                in_use_devices.update(d for d in dev.split(",") if d)
            port_raw = self._decode(
                self._redis.get(self._container_port_key(cid))
            )
            if port_raw:
                in_use_ports.add(port_raw)
        free_devices = [
            d for d in expected_devices if d not in in_use_devices
        ]
        free_ports = [p for p in expected_ports if p not in in_use_ports]
        before = [
            self._decode(x) for x in self._redis.lrange(
                self._available_device_key(), 0, -1,
            )
        ]
        pipe = self._redis.pipeline()
        pipe.delete(self._available_device_key())
        if free_devices:
            pipe.rpush(self._available_device_key(), *free_devices)
        pipe.delete(self._available_port_key())
        if free_ports:
            pipe.rpush(self._available_port_key(), *free_ports)
        pipe.set(self._init_key(), str(time.time()))
        pipe.execute()
        stamped = self._stamp_legacy_flags()
        if stamped:
            LOGGER.warning(
                "GPU pool reconcile: stamped lease TTL on %d legacy "
                "persistent ready_flags (pre-lease epoch); dead ones "
                "expire and recovery reclaims them", stamped,
            )
        if sorted(before) != sorted(free_devices):
            LOGGER.warning(
                "GPU pool reconciled: available devices %s -> %s "
                "(in use: %s)", before, free_devices,
                sorted(in_use_devices),
            )
        return {
            "devices": free_devices,
            "ports": free_ports,
            "in_use_devices": sorted(in_use_devices),
            "in_use_ports": sorted(in_use_ports),
        }

    def _stamp_legacy_flags(self) -> int:
        """Convert pre-lease-epoch persistent ready_flags into leases.

        At bringup, every legitimately live worker runs lease-renewing
        code — so a ready_flag with no TTL can only be debris from the
        previous epoch (old code wrote plain SETs). Its existence makes
        recover_leaked_devices treat the dead container as alive
        forever. Stamping EXPIRE converts it into the lease regime: a
        (theoretically) live owner renews it, a dead one's flag lapses
        and recovery reclaims the container within one sweep.
        """
        from looseleaf_backend._liveness import TTL_SECONDS

        stamped = 0
        pattern = self._host_scoped("container:*:ready_flag")
        for key in self._redis.scan_iter(pattern):
            try:
                if self._redis.ttl(key) == -1:
                    self._redis.expire(key, TTL_SECONDS)
                    stamped += 1
            except Exception:
                continue
        return stamped

    def _acquire_device(self) -> Optional[str]:
        # Don't early-return on empty ``self._config.devices`` — that
        # would be wrong for remote-host pools, where the server's
        # in-memory config has no device knowledge but the host's own
        # ``initialize_pool`` published its devices into the Redis
        # ``available_device_key`` list. Authoritative source is Redis.
        device = self._decode(self._redis.lpop(self._available_device_key()))
        if device is None:
            LOGGER.warning(
                "GPU device pool empty; key=%s",
                self._available_device_key(),
            )
        return device

    def free_gpu_count(self) -> int:
        """Phase 4 placement helper: count of GPU devices currently
        idle in this host's pool (LLEN on the available-device list).

        Returns 0 on any Redis error — placement treats "unknown" as
        "not available" and skips the host, which is the safe default
        for an advisory ranking signal.
        """
        try:
            n = self._redis.llen(self._available_device_key())
            return int(n) if n is not None else 0
        except Exception:
            return 0

    def _release_device(self, device: Optional[str]) -> None:
        if not device:
            return
        # Idempotent release: LREM-then-RPUSH in a MULTI, so releasing
        # the same device from two paths (server release() + the
        # worker's SIGTERM shutdown both fire on a reaper close) nets
        # exactly one free-list entry instead of a corrupting double.
        pipe = self._redis.pipeline()
        pipe.lrem(self._available_device_key(), 0, device)
        pipe.rpush(self._available_device_key(), device)
        pipe.execute()

    def _acquire_devices(self, n: int) -> Optional[list[str]]:
        """Atomically acquire N devices from the pool.

        Uses a Redis Lua script for atomic pop of N elements from the
        device list. Returns None if fewer than N devices are available
        (no partial allocation).

        Source of truth is Redis (each host's ``initialize_pool`` RPUSHes
        its own ``host.json::gpu.devices`` into the host-scoped device
        list). The server's in-memory ``_config.devices`` is empty for
        remote-host pools — don't gate on it.
        """
        if n <= 0:
            return None
        if n == 1:
            device = self._acquire_device()
            return [device] if device is not None else None

        lua = """
        local key = KEYS[1]
        local n = tonumber(ARGV[1])
        if redis.call('llen', key) < n then
            return nil
        end
        local result = {}
        for i = 1, n do
            result[i] = redis.call('lpop', key)
        end
        return result
        """
        result = self._redis.eval(lua, 1, self._available_device_key(), n)
        if result is None:
            LOGGER.warning(
                "GPU device pool: insufficient devices for multi-GPU; requested=%d key=%s",
                n,
                self._available_device_key(),
            )
            return None
        return [self._decode(d) for d in result]

    def _release_devices(self, devices: Optional[list[str]]) -> None:
        """Release multiple devices back to the pool (idempotent)."""
        if not devices:
            return
        pipe = self._redis.pipeline()
        for d in devices:
            if d:
                pipe.lrem(self._available_device_key(), 0, d)
                pipe.rpush(self._available_device_key(), d)
        pipe.execute()

    def _acquire_port(self) -> Optional[int]:
        # Same as ``_acquire_device``: Redis is authoritative (each host's
        # ``initialize_pool`` RPUSHes worker_ports). Don't early-return
        # on empty ``_config.worker_ports`` — that's wrong for remote
        # pools.
        raw = self._decode(self._redis.lpop(self._available_port_key()))
        if raw is None:
            LOGGER.warning(
                "GPU port pool empty; key=%s",
                self._available_port_key(),
            )
            return None
        try:
            return int(raw)
        except Exception:
            LOGGER.warning(
                "GPU port pool value invalid; raw=%s key=%s",
                raw,
                self._available_port_key(),
            )
            return None

    def _release_port(self, port: Optional[int]) -> None:
        if port is None:
            return
        pipe = self._redis.pipeline()
        pipe.lrem(self._available_port_key(), 0, str(port))
        pipe.rpush(self._available_port_key(), str(port))
        pipe.execute()

    def _worker_url_for_port(self, port: Optional[int]) -> Optional[str]:
        if port is None:
            return None
        host = self._config.worker_host
        return f"http://{host}:{port}"

    def get_session_worker_url(self, session_id: str) -> Optional[str]:
        url = self._decode(self._redis.get(self._session_worker_url_key(session_id)))
        if url:
            return url
        container_id = self.get_session_container(session_id)
        if container_id is None:
            return None
        port_raw = self._decode(
            self._redis.get(self._container_port_key(container_id))
        )
        if port_raw is None:
            return None
        try:
            port = int(port_raw)
        except Exception:
            return None
        return self._worker_url_for_port(port)

    def get_session_container(self, session_id: str) -> Optional[str]:
        return self._decode(self._redis.get(self._session_key(session_id)))

    def get_container_name(self, container_id: str) -> Optional[str]:
        return self._decode(self._redis.get(self._container_name_key(container_id)))

    def wait_for_container_ready(
        self,
        container_id: str,
        timeout_seconds: float,
    ) -> bool:
        if timeout_seconds <= 0:
            return True
        name = self.get_container_name(container_id)
        LOGGER.info("wait_for_container_ready: container_id=%s name=%s", container_id, name)
        if not name:
            return True
        flag_key = self._ready_flag_key(name)
        signal_key = self._ready_key(name)
        LOGGER.info("wait_for_container_ready: flag_key=%s signal_key=%s", flag_key, signal_key)
        try:
            # 1. Check persistent flag first (non-blocking)
            flag = self._decode(self._redis.get(flag_key))
            LOGGER.info("wait_for_container_ready: initial flag=%s", flag)
            if flag == "1":
                self.clear_transitioning(name)
                return True
            # 2. Wait for signal (blocking)
            LOGGER.info("wait_for_container_ready: starting blpop timeout=%s", timeout_seconds)
            result = self._redis.blpop(signal_key, timeout=max(1, int(timeout_seconds)))
            LOGGER.info("wait_for_container_ready: blpop result=%s", result)
            # 3. Check flag again (signal might have been consumed by another waiter)
            flag = self._decode(self._redis.get(flag_key))
            LOGGER.info("wait_for_container_ready: final flag=%s", flag)
            if flag == "1":
                self.clear_transitioning(name)
                return True
            return False
        except Exception as e:
            LOGGER.exception("wait_for_container_ready failed: %s", e)
            return False

    def is_container_ready(self, container_id: str) -> bool:
        """Non-blocking check if container is ready."""
        name = self.get_container_name(container_id)
        if not name:
            return False
        flag_key = self._ready_flag_key(name)
        try:
            flag = self._decode(self._redis.get(flag_key))
            return flag == "1"
        except Exception:
            return False

    def acquire(
        self,
        session_id: str,
        *,
        container_manager: Optional[GpuWorkerManager] = None,
        num_gpus: int = 1,
    ) -> Optional[str]:
        existing = self.get_session_container(session_id)
        if existing:
            return existing

        container_id = self._decode(self._redis.spop(self._available_key()))
        container_name: Optional[str] = None  # Will be set when container is created or looked up
        device_id: Optional[str] = None  # Comma-separated for multi-GPU (e.g. "0,1")
        port: Optional[int] = None
        if container_id is not None:
            device_id = self._decode(
                self._redis.get(self._container_device_key(container_id))
            )
            if self._config.devices and device_id is None:
                LOGGER.warning(
                    "GPU container missing device assignment; container=%s",
                    container_id,
                )
                if num_gpus > 1:
                    devices = self._acquire_devices(num_gpus)
                    if devices is None:
                        self._redis.sadd(self._available_key(), container_id)
                        return None
                    device_id = ",".join(devices)
                else:
                    device_id = self._acquire_device()
                    if device_id is None:
                        self._redis.sadd(self._available_key(), container_id)
                        return None
                self._redis.set(
                    self._container_device_key(container_id), device_id
                )
            port_raw = self._decode(
                self._redis.get(self._container_port_key(container_id))
            )
            if self._config.worker_ports and port_raw is None:
                LOGGER.warning(
                    "GPU container missing port assignment; container=%s",
                    container_id,
                )
                self._redis.sadd(self._available_key(), container_id)
                return None
            if port_raw is not None:
                try:
                    port = int(port_raw)
                except Exception:
                    LOGGER.warning(
                        "GPU container port value invalid; container=%s raw=%s",
                        container_id,
                        port_raw,
                    )
                    port = None
        if container_id is None and container_manager is not None:
            # Spawn path: pull device + port from Redis (each host
            # publishes via initialize_pool). Authoritative source is
            # Redis — config-based gating doesn't work for remote pools.
            if num_gpus > 1:
                devices = self._acquire_devices(num_gpus)
                if devices is None:
                    LOGGER.warning(
                        "GPU devices unavailable; requested=%d key=%s",
                        num_gpus, self._available_device_key(),
                    )
                    return None
                device_id = ",".join(devices)
            else:
                device_id = self._acquire_device()
                if device_id is None:
                    LOGGER.warning(
                        "GPU device unavailable; key=%s",
                        self._available_device_key(),
                    )
                    return None
            port = self._acquire_port()
            if port is None:
                LOGGER.warning(
                    "GPU worker port unavailable; key=%s",
                    self._available_port_key(),
                )
                if num_gpus > 1 and device_id:
                    self._release_devices(device_id.split(","))
                else:
                    self._release_device(device_id)
                return None
            # Capacity is gated by ``_acquire_device()`` / ``_acquire_port()``
            # above — those return None when the published list is empty,
            # which already bails the spawn. The earlier ``scard(pool:all)
            # < pool_size`` guard here was redundant for same-host pools
            # and a footgun for remote pools (server's view of remote
            # pool_size defaults to 1 because it can't see remote
            # host.json, so a single stale entry would block all further
            # spawns until the cluster-wide recovery thread reaped it).
            container_name = container_manager.generate_container_name()
            try:
                self._redis.delete(self._ready_key(container_name))
                container_id = container_manager.start_container(
                    gpu_device=device_id,
                    host_port=port,
                    container_port=self._config.container_port,
                    container_name=container_name,
                )
            except Exception:
                # Leak-by-pop guard: device/port were LPOPped above but
                # no container tracking exists yet, so an exception here
                # (e.g. the zygote still booting -> connect refused)
                # would otherwise evaporate them until the next bringup
                # reconcile. Return them, then let the error surface.
                if num_gpus > 1 and device_id:
                    self._release_devices(device_id.split(","))
                else:
                    self._release_device(device_id)
                self._release_port(port)
                raise
            if container_id is not None:
                self._redis.sadd(self._all_key(), container_id)
                self._redis.set(
                    self._container_name_key(container_id),
                    container_name,
                )
                # Mark as spawning so the watchdog skips this container
                # in the window between SADD and the worker publishing
                # its ready_flag. Cleared inside ``wait_for_container_ready``
                # once the flag is observed; the TTL covers a spawn that
                # dies before ever publishing (crashed container, failed
                # preload) so the slot is reclaimed instead of leaking.
                if container_name is not None:
                    spawn_ttl = int(os.getenv(
                        "LOOSELEAF_GPU_SPAWN_TTL_SECONDS", "300",
                    ))
                    self.set_transitioning(
                        container_name, ttl=spawn_ttl,
                    )
                if device_id is not None:
                    self._redis.set(
                        self._container_device_key(container_id), device_id
                    )
                if port is not None:
                    self._redis.set(
                        self._container_port_key(container_id), str(port)
                    )
            else:
                if num_gpus > 1 and device_id:
                    self._release_devices(device_id.split(","))
                else:
                    self._release_device(device_id)
                self._release_port(port)
        if container_id is None:
            return None

        # Minimal session tracking (no lease — worker lifecycle is managed
        # by cache-driven /evict; long safety TTL prevents orphaned keys
        # on unclean shutdown).
        _safety_ttl = 86400  # 24h
        if container_name is None:
            container_name = self.get_container_name(container_id)
        worker_url = self._worker_url_for_port(port)
        try:
            pipe = self._redis.pipeline()
            pipe.set(self._session_key(session_id), container_id, ex=_safety_ttl)
            if device_id is not None:
                pipe.set(self._session_device_key(session_id), device_id, ex=_safety_ttl)
            if num_gpus > 1:
                pipe.set(self._session_num_gpus_key(session_id), str(num_gpus), ex=_safety_ttl)
            if worker_url is not None:
                pipe.set(
                    self._session_worker_url_key(session_id),
                    worker_url,
                    ex=_safety_ttl,
                )
            pipe.execute()
        except Exception:
            self._redis.sadd(self._available_key(), container_id)
            return None
        return container_id

    async def acquire_with_start_lock(
        self,
        session_id: str,
        *,
        container_manager: Optional[GpuWorkerManager] = None,
        lock_ttl_seconds: Optional[int] = None,
        wait_seconds: Optional[float] = None,
        num_gpus: int = 1,
    ) -> Optional[str]:
        container_id = self.acquire(session_id, num_gpus=num_gpus)
        if container_id is not None:
            return container_id
        if container_manager is None:
            return None
        if lock_ttl_seconds is None:
            lock_ttl_seconds = int(
                os.getenv("LOOSELEAF_GPU_START_LOCK_TTL_SECONDS", "120")
            )
        if wait_seconds is None:
            wait_seconds = float(
                os.getenv("LOOSELEAF_GPU_START_LOCK_WAIT_SECONDS", "15")
            )

        token = self.acquire_transition_lock(
            session_id, "starting", ttl=lock_ttl_seconds,
        )
        if token:
            try:
                container_id = self.acquire(session_id, num_gpus=num_gpus)
                if container_id is not None:
                    return container_id
                return self.acquire(
                    session_id, container_manager=container_manager,
                    num_gpus=num_gpus,
                )
            finally:
                self.release_transition_lock(session_id, token)

        if wait_seconds <= 0:
            return None

        def _blpop_wait() -> Optional[str]:
            cid = self.acquire(session_id, num_gpus=num_gpus)
            if cid is not None:
                return cid
            self.wait_for_transition_done(session_id, wait_seconds)
            return self.acquire(session_id, num_gpus=num_gpus)

        return await asyncio.to_thread(_blpop_wait)

    def release(
        self,
        session_id: str,
        *,
        container_manager: Optional[GpuWorkerManager] = None,
    ) -> Optional[str]:
        """Tear down a session's worker fully — server-side complement to
        the worker's ``_perform_shutdown``.

        Phase 4 (TTL retirement) made this method unconditional: the
        idle timer that used to clean up half-released state is gone,
        so leaving a container alive after clearing its session binding
        creates an unreachable zombie that placement cannot evict
        (worker URL is deleted before the kill could be addressed).

        Symmetric with ``_perform_shutdown`` Phase 4b: clears L1 state
        (``host:H:sessions``, anchor, loaded_sids, last_access_at) so
        placement no longer sees a phantom session on this host.

        There is no keep-the-container gate: no code path exists where
        leaving the container alive after release is correct.
        """
        container_id = self.get_session_container(session_id)
        if container_id is None:
            return None

        container_name = self.get_container_name(container_id)

        device_id = self._decode(
            self._redis.get(self._container_device_key(container_id))
        )
        port_raw = self._decode(
            self._redis.get(self._container_port_key(container_id))
        )
        port = None
        if port_raw is not None:
            try:
                port = int(port_raw)
            except Exception:
                port = None

        # Self-guard against cross-host misrouting. ``_container_device_key``
        # is host-scoped, so a pool whose host doesn't actually own this
        # container reads device_id=None (and port_raw=None). Acting in
        # that state would let this pool's zygote manager try to kill a
        # pid that lives elsewhere (failed kill), and clobber session-
        # level Redis state that the real owner needs to see. Bail and
        # let the owning host's pool do the work.
        if device_id is None and port is None:
            LOGGER.debug(
                "GPU release: session=%s container=%s not on host=%s "
                "(skipping; another pool owns it)",
                session_id, container_id, self._config.host_id,
            )
            return None

        LOGGER.info(
            "GPU release: session=%s container=%s host=%s "
            "device=%s port=%s",
            session_id, container_id, self._config.host_id,
            device_id, port,
        )

        # Single Redis pipeline: session routing + L1 state + container metadata.
        pipe = self._redis.pipeline()
        # Session-level routing (what /spawn populated)
        pipe.delete(self._session_key(session_id))
        pipe.delete(self._session_device_key(session_id))
        pipe.delete(self._session_worker_url_key(session_id))
        pipe.delete(self._session_num_gpus_key(session_id))
        pipe.delete(self._warm_worker_key(session_id))
        # L1 state (Phase 4b mirror) — same set the worker's
        # _perform_shutdown clears. Without this, placement still
        # sees the sid in host:H:sessions and treats the dead worker
        # as an eviction candidate it can't actually reach.
        pipe.srem(
            self._host_sessions_key(self._config.host_id), session_id,
        )
        pipe.delete(self._anchor_key(self._config.host_id, session_id))
        pipe.delete(self._loaded_sids_key(session_id))
        pipe.delete(self._last_access_key(session_id))
        # Container-level keys
        pipe.srem(self._all_key(), container_id)
        pipe.srem(self._available_key(), container_id)
        pipe.delete(self._container_device_key(container_id))
        pipe.delete(self._container_port_key(container_id))
        pipe.delete(self._container_name_key(container_id))
        if container_name:
            pipe.delete(self._ready_flag_key(container_name))
            pipe.delete(self._ready_key(container_name))
            pipe.delete(self._transitioning_key(container_name))
        pipe.execute()

        # Kill the worker process, return device + port to the
        # available pool, drain mailbox, clear local kernel state.
        if container_manager is not None:
            try:
                container_manager.stop_container(container_id)
            except Exception as exc:
                LOGGER.warning(
                    "GPU release: stop_container failed sid=%s cid=%s "
                    "err=%s", session_id, container_id, exc,
                )
        if device_id and "," in device_id:
            self._release_devices(device_id.split(","))
        else:
            self._release_device(device_id)
        self._release_port(port)
        self.clear_prefetch_mailbox(session_id)
        # Note: session-scoped redis state cleanup (state_store,
        # manifest, last_home) is the orchestrator's responsibility
        # (``sessions.py:_release_gpu_worker``) — it must run even when
        # this method is skipped (e.g., when the worker was already
        # killed by /evict and warm_worker is nil). Embedding it here
        # made it conditional on a live worker, which leaked session
        # state for cache-evicted sessions.
        return container_id

    def available(self) -> Iterable[str]:
        values = self._redis.smembers(self._available_key())
        return [self._decode(v) for v in values if self._decode(v) is not None]

    # ------------------------------------------------------------------
    # Warm worker tracking
    # ------------------------------------------------------------------

    def _warm_worker_key(self, session_id: str) -> str:
        return f"{self._config.prefix}:session:{session_id}:warm_worker"

    def set_warm_worker(
        self,
        session_id: str,
        worker_url: str,
        device_ids: str,
        port: int,
    ) -> None:
        """Record warm worker for reuse (24h safety TTL).

        Workers live until cache eviction (``/evict``) or WS-close, not
        idle timeout. The key is deleted by ``release_after_cell``
        (post-exec cleanup) and by ``orchestrate_evict_and_advance_clock``
        (cache-driven eviction); the safety TTL only guards against a
        routing hint outliving every other trace of a dead worker
        (session keys carry the same 24h bound).

        Also records ``host_id`` so cross-host callers can route to the
        right per-host pool / zygote.
        """
        import json as _json

        data = _json.dumps({
            "url": worker_url,
            "devices": device_ids,
            "port": port,
            "host_id": self._config.host_id,
        })
        self._redis.set(self._warm_worker_key(session_id), data, ex=86400)

    def get_warm_worker(self, session_id: str) -> Optional[dict[str, Any]]:
        """Get warm worker info if available.

        Returns dict with keys: url, devices, port.  None if no warm worker.
        """
        import json as _json

        raw = self._decode(self._redis.get(self._warm_worker_key(session_id)))
        if raw is None:
            return None
        try:
            return _json.loads(raw)
        except Exception:
            return None

    def delete_warm_worker(self, session_id: str) -> None:
        self._redis.delete(self._warm_worker_key(session_id))
        self._redis.delete(self._reserved_key(session_id))

    # ------------------------------------------------------------------
    # Reserved marking (prepared worker awaiting its Run)
    # ------------------------------------------------------------------
    #
    # A "reserved" worker is one whose speculation is in flight: prefetch
    # completed, the Run has not arrived, the user is still editing the
    # cell. Evicting it converts hidden preparation into a user-visible
    # run miss, so:
    #   (a) eviction treats reserved workers as the LAST victim class
    #       (``list_idle_workers`` orders keep-warm before reserved);
    #   (b) the autoscaling demand signal counts them
    #       (demand = busy + reserved — see /serverless/metrics).
    # One key per session (value = cell_id): a new cell's prefetch simply
    # overwrites it — the reservation transfers, bounded at ≤1/session.
    # Cleared by EVENTS, never by TTL: the Run consumes the warm worker,
    # the cell finishes (release_after_cell), or the routing is torn down.

    def _reserved_key(self, session_id: str) -> str:
        return f"{self._config.prefix}:session:{session_id}:reserved"

    def set_reserved(self, session_id: str, cell_id: str = "") -> None:
        # TTL: a reservation is a promise that a /run is imminent. If
        # the Run never comes (page closed between prefetch and run),
        # the key must expire rather than demote this worker's
        # eviction priority forever. Expiry costs only priority — the
        # worker stays warm and reachable.
        ttl = int(os.getenv("LOOSELEAF_GPU_RESERVED_TTL_SECONDS", "600"))
        try:
            self._redis.set(
                self._reserved_key(session_id), cell_id or "1",
                ex=max(1, ttl),
            )
        except Exception:
            LOGGER.exception("set_reserved failed for %s", session_id)

    def clear_reserved(self, session_id: str) -> None:
        try:
            self._redis.delete(self._reserved_key(session_id))
        except Exception:
            LOGGER.exception("clear_reserved failed for %s", session_id)

    def is_reserved(self, session_id: str) -> bool:
        try:
            return bool(self._redis.exists(self._reserved_key(session_id)))
        except Exception:
            # Conservative: treat as reserved so eviction spares it.
            return True

    def delete_session_routing(
        self, session_id: str, container_id: Optional[str] = None,
    ) -> None:
        """Delete all routing keys that make a worker reachable.

        After this call, ``get_warm_worker``, ``get_session_container``,
        and ``get_session_worker_url`` all return None for the session,
        and container membership / ready-flag keys are gone.

        Device/port are NOT released back to the available pool — the
        caller is still using the GPU for save / unpin and must call
        ``release_device_and_port`` separately after cleanup is complete.
        """
        pipe = self._redis.pipeline()
        # Session-level keys
        pipe.delete(self._warm_worker_key(session_id))
        pipe.delete(self._reserved_key(session_id))
        pipe.delete(self._session_key(session_id))
        pipe.delete(self._session_device_key(session_id))
        pipe.delete(self._session_worker_url_key(session_id))
        pipe.delete(self._session_num_gpus_key(session_id))
        # Container-level keys (if container_id known)
        if container_id is not None:
            container_name = self.get_container_name(container_id)
            pipe.srem(self._all_key(), container_id)
            pipe.srem(self._available_key(), container_id)
            pipe.delete(self._container_device_key(container_id))
            pipe.delete(self._container_port_key(container_id))
            pipe.delete(self._container_name_key(container_id))
            if container_name:
                pipe.delete(self._ready_flag_key(container_name))
                pipe.delete(self._ready_key(container_name))
                pipe.delete(self._transitioning_key(container_name))
        pipe.execute()

    def release_device_and_port(
        self,
        device_id: Optional[str],
        port: Optional[int],
    ) -> None:
        """Return device(s) and port to the available pools."""
        if device_id:
            if "," in device_id:
                self._release_devices(device_id.split(","))
            else:
                self._release_device(device_id)
        self._release_port(port)

    def release_after_cell(self, session_id: str) -> None:
        """Clean up after GPU cell completion (no container reuse model).

        Releases device/port back to available pools, deletes warm worker
        and session binding. Does NOT stop the container; Phase 4 removed
        the idle-shutdown timer, so the worker now exits only via
        ``/evict`` (cache eviction) or WS-close.
        """
        container_id = self.get_session_container(session_id)
        if container_id is None:
            self.delete_warm_worker(session_id)
            return

        container_name = self.get_container_name(container_id)

        device_id = self._decode(
            self._redis.get(self._container_device_key(container_id))
        )
        port_raw = self._decode(
            self._redis.get(self._container_port_key(container_id))
        )
        port = None
        if port_raw is not None:
            try:
                port = int(port_raw)
            except Exception:
                port = None

        pipe = self._redis.pipeline()
        # Session keys
        pipe.delete(self._session_key(session_id))
        pipe.delete(self._session_device_key(session_id))
        pipe.delete(self._session_worker_url_key(session_id))
        pipe.delete(self._session_num_gpus_key(session_id))
        pipe.delete(self._warm_worker_key(session_id))
        # Container keys
        pipe.srem(self._all_key(), container_id)
        pipe.srem(self._available_key(), container_id)
        pipe.delete(self._container_device_key(container_id))
        pipe.delete(self._container_port_key(container_id))
        pipe.delete(self._container_name_key(container_id))
        if container_name:
            pipe.delete(self._ready_flag_key(container_name))
            pipe.delete(self._ready_key(container_name))
            pipe.delete(self._transitioning_key(container_name))
        pipe.execute()

        # Release resources back to available pools
        if device_id and "," in device_id:
            self._release_devices(device_id.split(","))
        else:
            self._release_device(device_id)
        self._release_port(port)

    # ------------------------------------------------------------------
    # Prefetch mailbox (per-session HASH; producer = endpoint, consumer = worker)
    #
    # The endpoint HSETs an item per cell (newer item with the same cellId
    # overwrites the older one — last write wins for that cell). The worker
    # /drain handler atomically pops items one-by-one via Lua, calling
    # warmup_one() per cell. A single per-session lock inside the worker
    # serializes drain vs /run vs /warmup; new HSETs that arrive while drain
    # is in flight will be picked up by the same drain loop's next pop.
    # ------------------------------------------------------------------

    _MAILBOX_TTL_SECONDS = 300

    # Lua: atomically pop one (field, value) pair from the mailbox HASH.
    # Uses HKEYS instead of HRANDFIELD because the latter is poorly
    # supported in some Redis-compatible Lua engines (e.g. fakeredis used
    # in tests). Picking the first field is fine — drain order is
    # irrelevant since each item is processed independently and the loop
    # continues until the hash is empty.
    _MAILBOX_POP_LUA = (
        "local keys = redis.call('HKEYS', KEYS[1])\n"
        "if #keys == 0 then return nil end\n"
        "local f = keys[1]\n"
        "local v = redis.call('HGET', KEYS[1], f)\n"
        "redis.call('HDEL', KEYS[1], f)\n"
        "return {f, v}\n"
    )

    def _mailbox_key(self, session_id: str) -> str:
        return f"{self._config.prefix}:session:{session_id}:prefetch_mailbox"

    def put_prefetch_item(
        self,
        session_id: str,
        cell_id: str,
        refs: list[str],
        ref_imports: list[dict[str, Any]],
    ) -> None:
        """Enqueue (or overwrite) a per-cell prefetch item in the mailbox.

        Stores ref_imports (ref-closure-driven). The broader minImports is not
        carried on the prefetch path, so the mailbox never holds it.
        """
        import json as _json

        # JSON field name kept as `ref_imports` to make the wire format
        # self-describing and consistent with the new prefetch payload.
        payload = _json.dumps({"refs": refs, "ref_imports": ref_imports})
        key = self._mailbox_key(session_id)
        pipe = self._redis.pipeline()
        pipe.hset(key, cell_id, payload)
        pipe.expire(key, self._MAILBOX_TTL_SECONDS)
        pipe.execute()

    def pop_prefetch_item(
        self, session_id: str
    ) -> Optional[tuple[str, list[str], list[dict[str, Any]]]]:
        """Atomically pop one item from the mailbox.

        Returns (cell_id, refs, ref_imports) or None when the mailbox is
        empty. Backward-compat: if a payload was written under the old
        schema (`imports` field), it's still read.
        """
        import json as _json

        key = self._mailbox_key(session_id)
        result = self._redis.eval(self._MAILBOX_POP_LUA, 1, key)
        if not result:
            return None
        cell_id_raw, payload_raw = result
        cell_id = self._decode(cell_id_raw) or ""
        raw = self._decode(payload_raw) or ""
        try:
            data = _json.loads(raw)
        except Exception:
            return cell_id, [], []
        refs = list(data.get("refs", []))
        # New schema uses `ref_imports`; fall back to legacy `imports`.
        ref_imports = list(data.get("ref_imports", data.get("imports", [])))
        return cell_id, refs, ref_imports

    def clear_prefetch_mailbox(self, session_id: str) -> None:
        """Drop the entire mailbox for the session (used on session reset)."""
        self._redis.delete(self._mailbox_key(session_id))

    # ------------------------------------------------------------------
    # L1 state (Buffer Pool Design — GreedyDual replacement policy)
    #
    # Per-host clock + per-(host, session) anchor + session-wide
    # loaded_sids drive the GreedyDual decision-making in placement
    # (see BUFFER_POOL_IMPLEMENTATION_PLAN.md §11-12). Mirror
    # discipline (worker writes loaded_sids + anchor *before* the
    # ``transitioning`` marker is cleared) guarantees the L1 view in
    # Redis reflects the worker's actual VRAM state — that's
    # invariant I1.
    #
    # Phase 1 (current): helpers below are populated by workers and
    # readable by placement; no decision consumes them yet.
    # ------------------------------------------------------------------

    def _clock_key(self, host_id: Optional[str] = None) -> str:
        hid = host_id if host_id is not None else self._config.host_id
        return f"{self._config.prefix}:host:{hid}:clock"

    def _anchor_key(
        self, host_id: Optional[str], session_id: str,
    ) -> str:
        hid = host_id if host_id is not None else self._config.host_id
        return (
            f"{self._config.prefix}:host:{hid}"
            f":session:{session_id}:anchor"
        )

    def _loaded_sids_key(self, session_id: str) -> str:
        # Session-wide (not host-scoped). The session lives on one
        # host at a time; the owning host can be looked up via
        # ``gpu_arena_last_home``.
        return (
            f"{self._config.prefix}:session:{session_id}:loaded_sids"
        )

    def _last_access_key(self, session_id: str) -> str:
        return (
            f"{self._config.prefix}:session:{session_id}:last_access_at"
        )

    def _host_sessions_key(
        self, host_id: Optional[str] = None,
    ) -> str:
        hid = host_id if host_id is not None else self._config.host_id
        return f"{self._config.prefix}:host:{hid}:sessions"

    def get_clock(self, host_id: Optional[str] = None) -> int:
        """Read this host's GreedyDual clock. 0 if never advanced.

        Phase 1: no one advances it yet; Phase 3 will set
        ``clock := L[victim]`` on every eviction.
        """
        try:
            raw = self._decode(self._redis.get(self._clock_key(host_id)))
        except Exception:
            return 0
        if raw is None:
            return 0
        try:
            return int(raw)
        except (ValueError, TypeError):
            return 0

    def advance_clock(
        self, host_id: Optional[str], value: int,
    ) -> None:
        """Set clock to ``value`` (= L[victim] after eviction).

        GreedyDual sets ``clock := L[victim]``, not ``clock += 1``.
        Caller computes victim's L before calling. Monotonic non-
        increase is acceptable in failure paths (R4 in
        BUFFER_POOL_IMPLEMENTATION_PLAN §13).
        """
        try:
            self._redis.set(self._clock_key(host_id), str(int(value)))
        except Exception as exc:
            LOGGER.warning(
                "advance_clock failed: host=%s value=%s err=%s",
                host_id, value, exc,
            )

    def get_anchor(
        self, host_id: Optional[str], session_id: str,
    ) -> Optional[int]:
        """Read ``anchor[host][sid]``. ``None`` if the session has
        never been admitted to L1 on this host.
        """
        try:
            raw = self._decode(
                self._redis.get(self._anchor_key(host_id, session_id))
            )
        except Exception:
            return None
        if raw is None:
            return None
        try:
            return int(raw)
        except (ValueError, TypeError):
            return None

    def set_anchor(
        self, host_id: Optional[str], session_id: str, value: int,
    ) -> None:
        """Set ``anchor[host][sid] = value``. Called by worker
        immediately after ``loaded_sids`` actually changes (I4).
        """
        try:
            self._redis.set(
                self._anchor_key(host_id, session_id),
                str(int(value)),
            )
        except Exception as exc:
            LOGGER.warning(
                "set_anchor failed: host=%s sid=%s err=%s",
                host_id, session_id, exc,
            )

    def delete_anchor(
        self, host_id: Optional[str], session_id: str,
    ) -> None:
        try:
            self._redis.delete(self._anchor_key(host_id, session_id))
        except Exception:
            pass

    def get_loaded_sids(
        self, session_id: str,
    ) -> list[tuple[int, int]]:
        """Read the session's ``loaded_sids`` list.

        Returns ``[(sid_int, arena_bytes_int), ...]`` or empty list
        (cold session / parse error). The bytes are GPU arena bytes
        only — design §5.5 cross-resource defense.
        """
        import json as _json
        try:
            raw = self._decode(
                self._redis.get(self._loaded_sids_key(session_id))
            )
        except Exception:
            return []
        if raw is None:
            return []
        try:
            parsed = _json.loads(raw)
        except Exception:
            return []
        out: list[tuple[int, int]] = []
        for item in parsed:
            if (
                isinstance(item, (list, tuple)) and len(item) == 2
            ):
                try:
                    out.append((int(item[0]), int(item[1])))
                except (ValueError, TypeError):
                    continue
        return out

    def set_loaded_sids(
        self,
        session_id: str,
        entries: list[tuple[int, int]],
    ) -> None:
        """Replace the session's ``loaded_sids`` list.

        Each entry is ``(sid, arena_bytes)``. Empty list is valid
        (initial admit before first load). Atomicity with anchor
        refresh is the caller's responsibility — use Redis
        ``pipeline()`` if both writes must be visible together.
        """
        import json as _json
        try:
            payload = _json.dumps(
                [[int(s), int(b)] for s, b in entries]
            )
            self._redis.set(self._loaded_sids_key(session_id), payload)
        except Exception as exc:
            LOGGER.warning(
                "set_loaded_sids failed: sid=%s err=%s",
                session_id, exc,
            )

    def delete_loaded_sids(self, session_id: str) -> None:
        try:
            self._redis.delete(self._loaded_sids_key(session_id))
        except Exception:
            pass

    def compute_c(self, session_id: str) -> int:
        """``c[s] = sum(arena_bytes for sid in loaded_sids[s])``.

        Derived; not stored. GPU arena bytes only (no OOB) — see
        design §5.5. Returns 0 for cold sessions.
        """
        return sum(b for _, b in self.get_loaded_sids(session_id))

    def compute_L(
        self, host_id: Optional[str], session_id: str,
    ) -> Optional[int]:
        """``L[s] = anchor[host][s] + c[s]``.

        ``None`` if the session has no anchor on this host (i.e.
        not L1-resident here). Phase 1 callers should treat ``None``
        as "skip this row".
        """
        anchor = self.get_anchor(host_id, session_id)
        if anchor is None:
            return None
        return anchor + self.compute_c(session_id)

    def get_last_access(self, session_id: str) -> Optional[float]:
        try:
            raw = self._decode(
                self._redis.get(self._last_access_key(session_id))
            )
        except Exception:
            return None
        if raw is None:
            return None
        try:
            return float(raw)
        except (ValueError, TypeError):
            return None

    def set_last_access(
        self, session_id: str, ts: Optional[float] = None,
    ) -> None:
        """Update session's ``last_access_at`` (Unix epoch seconds).

        Server-side; called on every access arrival at the endpoint
        layer. Phase 3 tie-break reads this to break ties on equal L.
        """
        try:
            value = ts if ts is not None else time.time()
            self._redis.set(
                self._last_access_key(session_id),
                repr(float(value)),
            )
        except Exception as exc:
            LOGGER.warning(
                "set_last_access failed: sid=%s err=%s",
                session_id, exc,
            )

    def delete_last_access(self, session_id: str) -> None:
        try:
            self._redis.delete(self._last_access_key(session_id))
        except Exception:
            pass

    def add_session_to_host(
        self, host_id: Optional[str], session_id: str,
    ) -> None:
        """Mark ``session_id`` as L1-resident on this host. Called
        on admit.
        """
        try:
            self._redis.sadd(
                self._host_sessions_key(host_id), session_id,
            )
        except Exception as exc:
            LOGGER.warning(
                "add_session_to_host failed: host=%s sid=%s err=%s",
                host_id, session_id, exc,
            )

    def remove_session_from_host(
        self, host_id: Optional[str], session_id: str,
    ) -> None:
        try:
            self._redis.srem(
                self._host_sessions_key(host_id), session_id,
            )
        except Exception:
            pass

    def list_sessions_on_host(
        self, host_id: Optional[str] = None,
    ) -> list[str]:
        """Return sids currently L1-resident on this host.

        Read-only; callers (placement) usually further filter by
        BUSY status via the ``transitioning`` marker before using
        the list for victim selection.
        """
        try:
            raw = self._redis.smembers(self._host_sessions_key(host_id))
        except Exception:
            return []
        out: list[str] = []
        for v in raw:
            s = self._decode(v)
            if s:
                out.append(s)
        return out

    def is_busy(self, container_name: str) -> bool:
        """True iff the container's ``transitioning`` marker is set.

        Implements invariant I2 (BUSY-exclusion): server-side
        victim selection consults this to filter out workers that
        are in-flight on warmup / run / save / shutdown.
        """
        if not container_name:
            return False
        try:
            return bool(
                self._redis.exists(self._transitioning_key(container_name))
            )
        except Exception:
            # Conservative: if we can't tell, treat as BUSY so we
            # don't accidentally evict a worker mid-work.
            return True

    def list_idle_workers(
        self, host_id: Optional[str] = None,
    ) -> list[tuple[str, int, Optional[float]]]:
        """Return ``(sid, L, last_access_at)`` for every IDLE session
        L1-resident on ``host_id``. Filters out BUSY sessions.

        Sorted by ascending L so the first row is the GreedyDual
        victim candidate. ``last_access_at`` is the LRU tie-break
        when two sessions have equal L (Phase 3 consumer).

        Phase 3 uses this for cross-host victim picking; in Phase 2
        it's primarily a diagnostic.
        """
        rows: list[tuple[str, int, Optional[float]]] = []
        reserved_rows: list[tuple[str, int, Optional[float]]] = []
        sids = self.list_sessions_on_host(host_id)
        for sid in sids:
            container_id = self.get_session_container(sid)
            if container_id is None:
                continue
            name = self.get_container_name(container_id)
            if name is None:
                continue
            if self.is_busy(name):
                continue
            L = self.compute_L(host_id, sid)
            if L is None:
                continue
            row = (sid, L, self.get_last_access(sid))
            # Two-class victim ordering: keep-warm workers (cell done)
            # are cheap to lose (~0.5s re-fork, miss hidden in the edit
            # window); a RESERVED worker (prepared, awaiting its Run)
            # returns its preparation to the critical path — evict it
            # only when no keep-warm victim exists. Within each class
            # the order stays min-L (GreedyDual) with LRU tie-break.
            if self.is_reserved(sid):
                reserved_rows.append(row)
            else:
                rows.append(row)
        _key = lambda r: (r[1], r[2] if r[2] is not None else 0.0)  # noqa: E731
        rows.sort(key=_key)
        reserved_rows.sort(key=_key)
        return rows + reserved_rows

    # ------------------------------------------------------------------
    # Per-session GPU lock (prevent concurrent GPU cells for same session)
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Crash recovery
    # ------------------------------------------------------------------

    def recover_leaked_devices(self) -> int:
        """Recover devices from crashed workers.

        Scans all tracked containers. If a container has no live
        ``ready_flag`` (TTL-expired — worker died unclean) and is not
        currently in a lifecycle transition, releases its devices and
        port back to the pool.

        Phase 4 note: this is now the *only* GC path for unclean exits.
        Clean exits go through ``/evict`` (cache-driven) or WS-close,
        which delete container tracking directly.

        Returns the number of devices recovered.
        """
        recovered = 0
        container_ids = self._redis.smembers(self._all_key())
        for raw_id in container_ids:
            container_id = self._decode(raw_id)
            if not container_id:
                continue
            container_name = self.get_container_name(container_id)
            if not container_name:
                continue
            # Check if the container's ready flag still exists
            # (worker deletes it on clean exit; TTL-based expiry on crash)
            flag_key = self._ready_flag_key(container_name)
            if self._redis.exists(flag_key):
                continue  # Worker still alive
            # Skip if a lifecycle transition (spawn / stop / save) is in
            # flight. Marker carries a TTL so a SIGKILL'd container is
            # eventually reaped after the TTL elapses.
            if self._redis.exists(self._transitioning_key(container_name)):
                continue
            # Worker is dead — recover resources
            device_id = self._decode(
                self._redis.get(self._container_device_key(container_id))
            )
            port_raw = self._decode(
                self._redis.get(self._container_port_key(container_id))
            )
            port = None
            if port_raw is not None:
                try:
                    port = int(port_raw)
                except Exception:
                    port = None
            # Clean up container tracking
            pipe = self._redis.pipeline()
            pipe.srem(self._all_key(), container_id)
            pipe.srem(self._available_key(), container_id)
            pipe.delete(self._container_device_key(container_id))
            pipe.delete(self._container_port_key(container_id))
            pipe.delete(self._container_name_key(container_id))
            pipe.execute()
            # Release resources
            if device_id and "," in device_id:
                self._release_devices(device_id.split(","))
                recovered += len(device_id.split(","))
            elif device_id:
                self._release_device(device_id)
                recovered += 1
            self._release_port(port)
            LOGGER.info(
                "Recovered leaked resources: container=%s device=%s port=%s",
                container_id,
                device_id,
                port,
            )
        return recovered


_recovery_thread: Optional[threading.Thread] = None
_recovery_lock = threading.Lock()


def start_gpu_pool_recovery_thread() -> None:
    """Start a background thread that periodically recovers leaked devices.

    Cluster-wide: each tick, walk every GPU host's pool and run the
    per-host ``recover_leaked_devices``. ``recover_leaked_devices``
    only mutates Redis state (SREM container from ``pool:all``,
    return device/port to the available lists) and never reaches for
    a remote docker daemon, so it's safe to run from the
    looseleaf-server even for hosts the server can't docker-control.

    Was previously single-host (``RedisGpuPool.from_env()`` →
    server's own pool only). In multi-host deployments that left
    remote hosts' stale entries un-reaped, eventually blocking
    ``acquire`` once a single failed worker exhausted that host's
    visible capacity.
    """
    global _recovery_thread
    interval = int(os.getenv("LOOSELEAF_GPU_RECOVERY_INTERVAL_SECONDS", "60"))
    if interval <= 0:
        return
    with _recovery_lock:
        if _recovery_thread and _recovery_thread.is_alive():
            return

        def _loop() -> None:
            from looseleaf_backend import host_registry
            failures = 0
            while True:
                try:
                    registry = host_registry.get_gpu_registry()
                    total = 0
                    for host_id in registry.all_hosts():
                        try:
                            total += registry.for_host(
                                host_id
                            ).recover_leaked_devices()
                        except Exception:
                            LOGGER.debug(
                                "Recovery for host %s failed",
                                host_id, exc_info=True,
                            )
                    if total > 0:
                        LOGGER.info(
                            "Recovery thread: recovered %d devices "
                            "across cluster", total,
                        )
                    failures = 0
                except Exception:
                    # A repeatedly failing tick must not be invisible
                    # (13-D3): this loop is the crash-recovery net; if
                    # it dies silently, leaks accumulate with no signal.
                    failures += 1
                    LOGGER.warning(
                        "GPU recovery tick failed (%d consecutive)",
                        failures, exc_info=True,
                    )
                time.sleep(interval)

        _recovery_thread = threading.Thread(
            target=_loop,
            name="looseleaf-gpu-pool-recovery",
            daemon=True,
        )
        _recovery_thread.start()
