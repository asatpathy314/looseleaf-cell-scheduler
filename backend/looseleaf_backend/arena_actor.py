# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""Per-host arena owner, implemented as a Ray detached actor.

Each GPU host runs one ``ArenaOwnerActor``, pinned via Ray custom resource
``host_<host_id>``. Its job:

- Know where local session arena files live (``arena.bin``,
  ``arena_layout.json``, ``oob_arena.bin``, ``oob_arena_layout.json``)
- Serve cross-host pull requests: listen on an ephemeral TCP port, send
  those 4 files back-to-back via MSG_ZEROCOPY to a peer's receiver
- Initiate cross-host pulls on behalf of the local GPU worker: contact
  a peer actor, allocate local destination files, recv via
  MsgZerocopyReceiver, commit

Actor discovery via ``get_arena_actor(host_id)`` — lazy singleton modeled
after ``RayObjectStore._init_ref_store``.

Data plane is **raw TCP + MSG_ZEROCOPY** — Ray is only the control plane
(method calls, discovery, per-actor serialization).
"""
from __future__ import annotations

import ctypes
import json
import logging
import mmap
import os
import secrets
import shutil
import socket
import struct
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from looseleaf_backend.arena_pool import (
    ArenaPoolAllocator,
    OutOfPool,
)
from looseleaf_backend.msg_zerocopy import (
    MsgZerocopyError,
    MsgZerocopyReceiver,
    MsgZerocopySender,
    MsgZerocopyTruncated,
    open_or_create_mmap,
)

LOGGER = logging.getLogger("looseleaf.arena_actor")

ACTOR_NAMESPACE = "looseleaf"
ACTOR_NAME_FMT = "arena_owner_{host_id}"
RESOURCE_LABEL_FMT = "host_{host_id}"
ACTOR_RESOURCE_UNITS = 0.01  # fractional so many actors can share a host label
PREPARE_SEND_ACCEPT_TIMEOUT = 30.0  # seconds; accept waits this long then gives up

# --- Arena pool config (ARENA_POOL_DESIGN.md §3.1) ---
DEFAULT_POOL_PATH = "/mnt/hugepages/global_pool.bin"
DEFAULT_POOL_SIZE_GIB = 64
ENV_POOL_PATH = "LOOSELEAF_ARENA_POOL_PATH"
ENV_POOL_SIZE_GIB = "LOOSELEAF_ARENA_POOL_SIZE_GIB"

_libc_for_pool = ctypes.CDLL("libc.so.6")
_MADV_POPULATE_WRITE = 23  # Linux 5.14+; older kernels return EINVAL (ignored)


def _pool_path_from_env() -> str:
    return os.environ.get(ENV_POOL_PATH, DEFAULT_POOL_PATH)


def _pool_size_bytes_from_env() -> int:
    raw = os.environ.get(ENV_POOL_SIZE_GIB, str(DEFAULT_POOL_SIZE_GIB))
    try:
        gib = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"{ENV_POOL_SIZE_GIB} must be an integer GiB, got {raw!r}"
        ) from exc
    if gib <= 0:
        raise ValueError(f"{ENV_POOL_SIZE_GIB} must be positive, got {gib}")
    return gib * (1 << 30)
TOKEN_BYTES = 16


# ---- Config / path helpers ----


def _default_arena_base() -> str:
    return os.environ.get("LOOSELEAF_CHECKPOINT_ARENA_DIR", "/dev/shm/looseleaf_ckpt")


def _default_session_base() -> str:
    # Unified with checkpoint.VariableStore.__init__ default so CPU
    # worker + this actor resolve the same session directory. Session
    # dir holds arena_layout.json, oob_arena_layout.json,
    # oob_local_layout.json, fingerprints.json. arena.bin + oob_arena.bin
    # may live under a separate arena_base (hugetlbfs) via
    # LOOSELEAF_CHECKPOINT_ARENA_DIR.
    return os.environ.get(
        "LOOSELEAF_CHECKPOINT_SESSION_DIR", "/dev/shm/looseleaf_ckpt",
    )


# ---- The Ray actor class ----
#
# Decorated with @ray.remote at module import time if Ray is importable.
# Discovery via get_arena_actor(host_id) is the public entry point.


class _ArenaOwnerActor:
    """Do not instantiate directly — use :func:`get_arena_actor`.

    The class is defined unwrapped for unit-test ergonomics (can be
    instantiated without Ray). The Ray-decorated version is
    ``ArenaOwnerActorRemote`` below.
    """

    def __init__(
        self,
        host_id: str,
        *,
        fqdn: Optional[str] = None,
        arena_base_dir: Optional[str] = None,
        session_base_dir: Optional[str] = None,
        pool_path: Optional[str] = None,
        pool_size_bytes: Optional[int] = None,
    ) -> None:
        self._host_id = host_id
        self._fqdn = fqdn or self._detect_fqdn()
        self._arena_base = arena_base_dir or _default_arena_base()
        self._session_base = session_base_dir or _default_session_base()

        # Arena pool — host-wide hugetlbfs region. Caller may pass
        # explicit ``(pool_path, pool_size_bytes)``; otherwise the actor
        # resolves both from ``LOOSELEAF_ARENA_POOL_PATH`` /
        # ``LOOSELEAF_ARENA_POOL_SIZE_GIB`` (with defaults). Phase 5 made
        # the pool mandatory — ``pool_* `` RPCs raise if init fails.
        self._pool: Optional[ArenaPoolAllocator] = None
        self._pool_path: Optional[str] = None
        self._pool_size: int = 0
        self._pool_fd: int = -1
        self._pool_mm: Optional[mmap.mmap] = None
        self._pool_addr: int = 0

        # Lazy Redis client for pool_free_bytes publication. Constructed
        # on first use (when LOOSELEAF_REDIS_URL is set);
        # ``_publish_pool_free_bytes`` is fire-forget so absent Redis
        # just degrades placement to "host invisible" (skip), not crash.
        self._redis_client: Optional[Any] = None
        self._redis_init_attempted: bool = False

        # Resolve pool config: explicit kwargs win; otherwise fall back
        # to env / defaults. Pool init is attempted when (a) the caller
        # passed explicit args, or (b) the resolved parent dir already
        # exists on disk (production deployments mount /mnt/hugepages at
        # boot; unit tests have neither and skip silently). Init errors
        # are raised — a misconfigured hugetlbfs mount should fail loud.
        explicit = pool_path is not None or pool_size_bytes is not None
        resolved_path = pool_path or _pool_path_from_env()
        resolved_size = (
            pool_size_bytes if pool_size_bytes is not None
            else _pool_size_bytes_from_env()
        )
        parent = os.path.dirname(resolved_path) or "/"
        if explicit or os.path.isdir(parent):
            self._init_arena_pool(resolved_path, resolved_size)
            # Publish initial free_bytes so placement sees full capacity
            # before the first alloc happens.
            self._publish_pool_free_bytes()

        LOGGER.info(
            "ArenaOwnerActor up: host_id=%s fqdn=%s arena_base=%s pool=%s",
            host_id, self._fqdn, self._arena_base,
            (
                "off"
                if self._pool is None
                else f"{self._pool_path} ({self._pool_size >> 30} GiB)"
            ),
        )

    # ------------------------------------------------------------------
    # Arena pool lifecycle (ARENA_POOL_DESIGN.md §3.1, §3.2)
    # ------------------------------------------------------------------

    def _init_arena_pool(self, path: str, size: int) -> None:
        """Open the host's pool file, prefault, and stand up the
        ArenaPoolAllocator. Called once from __init__; idempotent on
        the file (ftruncate to same size is a no-op on hugetlbfs).

        Faulting 100 GiB at ~125 ms/GiB takes ~12 s — synchronous, but
        gates only actor construction, not request handling.
        """
        os.makedirs(os.path.dirname(path) or "/", exist_ok=True)
        fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            os.ftruncate(fd, size)
            mm = mmap.mmap(
                fd, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE,
            )
            addr = ctypes.addressof(ctypes.c_ubyte.from_buffer(mm))
        except Exception:
            os.close(fd)
            raise

        # Prefault — best effort. madvise(POPULATE_WRITE) only on Linux
        # 5.14+; on older kernels it returns EINVAL and workers fault
        # lazily on first access (correct, just slower per-worker).
        t0 = time.perf_counter_ns()
        rc = _libc_for_pool.madvise(
            ctypes.c_void_p(addr),
            ctypes.c_size_t(size),
            _MADV_POPULATE_WRITE,
        )
        prefault_ms = (time.perf_counter_ns() - t0) / 1e6
        if rc != 0:
            LOGGER.warning(
                "arena pool prefault: madvise(POPULATE_WRITE) rc=%d (kernel "
                "lacks POPULATE_WRITE? workers will fault lazily)",
                rc,
            )
        else:
            LOGGER.info(
                "arena pool prefault: %d GiB in %.0f ms (%.1f ms/GiB)",
                size >> 30, prefault_ms, prefault_ms / max(size >> 30, 1),
            )

        # Build the allocator on top.
        self._pool = ArenaPoolAllocator(addr, size)
        self._pool_path = path
        self._pool_size = size
        self._pool_fd = fd
        self._pool_mm = mm
        self._pool_addr = addr

    # ------------------------------------------------------------------
    # Arena pool RPCs (per-region — see ARENA_POOL_DESIGN §3.7)
    # ------------------------------------------------------------------

    def pool_alloc_region(
        self, sid: str, region_id: int, nbytes: int,
    ) -> tuple[int, int]:
        """Allocate ``nbytes`` for ``(sid, region_id)``; returns
        ``(offset, size)`` of the slice in the host pool. Raises
        ``OutOfPool`` (over Ray as ``RayTaskError(OutOfPool)``) if the
        pool can't satisfy the request — caller is responsible for
        evicting + retrying.

        ``region_id`` is opaque (caller-chosen int): typical mapping is
        the SID number for tensor storages, ``-(buf_idx + 1)`` (or any
        disjoint range) for OOB buffers."""
        if self._pool is None:
            raise RuntimeError(
                "arena pool not initialized on this actor "
                "(pass pool_path/size or set LOOSELEAF_ARENA_POOL_PATH/LOOSELEAF_ARENA_POOL_SIZE_GIB)"
            )
        s = self._pool.alloc_region(sid, region_id, nbytes)
        self._publish_pool_free_bytes()
        return (s.offset, s.size)

    def pool_free_region(self, sid: str, region_id: int) -> None:
        """Release a single ``(sid, region_id)``. No-op if unknown."""
        if self._pool is None:
            return
        self._pool.free_region(sid, region_id)
        self._publish_pool_free_bytes()

    def pool_free_session(self, sid: str) -> None:
        """Release every region owned by ``sid``. No-op if unknown.
        Use this on session evict / WS close / cross-host migration."""
        if self._pool is None:
            return
        self._pool.free_session(sid)
        self._publish_pool_free_bytes()

    def pool_regions_for_session(
        self, sid: str,
    ) -> dict[int, tuple[int, int]]:
        """Return ``{region_id: (offset, size)}`` for all regions owned
        by ``sid``, or empty dict if unknown."""
        if self._pool is None:
            return {}
        return {
            rid: (s.offset, s.size)
            for rid, s in self._pool.regions_for_session(sid).items()
        }

    def pool_info(self) -> dict[str, Any]:
        """Pool capacity / usage snapshot. Used by placement to gauge
        per-host byte budget."""
        if self._pool is None:
            return {"enabled": False}
        return {
            "enabled": True,
            "host_id": self._host_id,
            "pool_path": self._pool_path,
            "pool_size": self._pool_size,
            "in_use_bytes": self._pool.total_allocated(),
            "free_bytes": self._pool.free_bytes(),
            "n_sessions": self._pool.n_sessions(),
            "n_regions": self._pool.n_regions(),
        }

    def _get_redis_client(self) -> Optional[Any]:
        """Lazy Redis client for ``_publish_pool_free_bytes``. Returns
        ``None`` when ``LOOSELEAF_REDIS_URL`` is unset or the
        ``redis`` package is missing — publishes degrade to no-op,
        placement sees the host as "no capacity signal" and skips it
        (safe default; better than landing a session on a host whose
        pool state is unknown).
        """
        if self._redis_init_attempted:
            return self._redis_client
        self._redis_init_attempted = True
        try:
            from looseleaf_backend._redis import client_from_env
            self._redis_client = client_from_env()
        except Exception as exc:
            # Loud, once: without this client the host publishes no
            # pool_free_bytes and placement silently skips it (17-D6).
            LOGGER.warning(
                "arena actor: redis client init failed — this host will "
                "publish NO pool capacity and placement will skip it "
                "(err=%s)", exc,
            )
            self._redis_client = None
        return self._redis_client

    def _publish_pool_free_bytes(self) -> None:
        """Fire-forget publish of the current pool ``free_bytes`` to
        Redis. Placement reads ``looseleaf:host:{host_id}:pool_free_bytes``
        without going through Ray (cheap path) to gate cluster-wide
        capacity decisions.

        Called after every pool-mutating RPC (alloc / free / pull /
        bulk-free / session-free) and once on actor init so placement
        sees full capacity before the first alloc.

        Best-effort: failures are logged at WARNING but never re-raised
        — the actor's primary job is to serve pool ops; capacity
        publication is a side channel for routing hints.
        """
        if self._pool is None:
            return
        client = self._get_redis_client()
        if client is None:
            return
        try:
            client.set(
                POOL_FREE_BYTES_KEY_FMT.format(host_id=self._host_id),
                str(self._pool.free_bytes()),
                ex=POOL_FREE_BYTES_TTL_SECONDS,
            )
        except Exception as exc:
            LOGGER.warning(
                "arena actor: pool_free_bytes publish failed: %s", exc,
            )

    def _detect_fqdn(self) -> str:
        """Read FQDN from cluster config for this host.

        Workers call ``ClusterConfig.for_self()`` elsewhere; the actor
        mirrors that so its TCP listener binds on a peer-reachable IP
        rather than 127.0.0.1.
        """
        try:
            from looseleaf_backend.cluster_config import (
                ClusterConfig,
            )
            host = ClusterConfig.load().get(self._host_id)
            return host.fqdn
        except Exception as exc:
            LOGGER.warning(
                "arena actor: cluster_config lookup failed for host_id=%s, "
                "falling back to 0.0.0.0: %s",
                self._host_id, exc,
            )
            return "0.0.0.0"

    def host_id(self) -> str:
        return self._host_id

    # ------------------------------------------------------------------
    # Send side: prepare_send + accept loop
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # ARENA_POOL_DESIGN Phase 4 — cross-host pool region transport.
    #
    # Wire shape mirrors prepare_send_ranges / pull_oob_ranges (one TCP
    # connection per (src, dst, batch); regions streamed sequentially via
    # MsgZerocopySender on the same socket; one MsgZerocopyReceiver per
    # region into the destination pool mmap at the allocator-chosen
    # offset).
    #
    # Differences from the OOB-range path:
    #   - source bytes come from self._pool_mm (no per-part on-disk file
    #     mmap) at offsets resolved via self._pool.regions_for_session
    #   - destination bytes go directly into self._pool_mm at offsets
    #     returned by self._pool.alloc_region (no ftruncate, no separate
    #     local mmap)
    #   - receiver is idempotent: if the requested (sid, region_id) is
    #     already present locally with a slot ≥ requested size, it is
    #     skipped and recorded as ``already_local`` in placements
    # ------------------------------------------------------------------

    def pool_prepare_send_regions(
        self,
        sid: str,
        region_specs: list[tuple[int, int]],
    ) -> dict[str, Any]:
        """Phase 4 source side: stream multiple pool regions over one TCP.

        ``region_specs = [(region_id, expected_size), ...]`` in the order
        the receiver will consume them. Each region must be currently
        allocated on this host's pool for ``sid``; ``expected_size`` is
        validated against the allocator-reported size to catch caller
        bugs (typically receiver passing a stale size from the manifest).

        Returns ``{host, port, token_hex, region_specs}``. Receiver
        connects to ``(host, port)``, sends ``token``, then drives N
        ``MsgZerocopyReceiver.recv_into_mmap`` calls in the same order.

        Source-side region release is NOT done here; the receiver
        triggers ``pool_free_regions.remote(sid, [region_ids])`` after
        a successful pull (so a partial-recv failure doesn't lose
        bytes on the source).
        """
        if self._pool is None:
            raise RuntimeError(
                "arena pool not initialized on this actor "
                "(pass pool_path/size or set LOOSELEAF_ARENA_POOL_PATH/LOOSELEAF_ARENA_POOL_SIZE_GIB)"
            )
        if not region_specs:
            raise ValueError(
                f"pool_prepare_send_regions: empty specs (sid={sid})"
            )
        live = self._pool.regions_for_session(sid)
        resolved: list[tuple[int, int, int]] = []   # (rid, offset, size)
        for rid, expected_size in region_specs:
            slot = live.get(rid)
            if slot is None:
                raise ValueError(
                    f"pool region absent: sid={sid} region_id={rid} "
                    f"(host={self._host_id})"
                )
            if expected_size > slot.size:
                raise ValueError(
                    f"pool region too small: sid={sid} region_id={rid} "
                    f"requested={expected_size} have={slot.size}"
                )
            resolved.append((rid, slot.offset, expected_size))

        token = secrets.token_bytes(TOKEN_BYTES)
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("0.0.0.0", 0))
        listener.listen(1)
        port = listener.getsockname()[1]

        thread = threading.Thread(
            target=self._run_accept_and_send_pool_regions,
            args=(listener, token, list(resolved), sid),
            name=f"pool-send-regions-{sid[:8]}-n{len(resolved)}",
            daemon=True,
        )
        thread.start()

        return {
            "host": self._fqdn,
            "port": port,
            "token_hex": token.hex(),
            "region_specs": [(rid, sz) for rid, _off, sz in resolved],
        }

    def _run_accept_and_send_pool_regions(
        self,
        listener: socket.socket,
        token: bytes,
        resolved: list[tuple[int, int, int]],
        sid: str,
    ) -> None:
        """Accept one peer, verify token, then stream each pool region
        on the same socket via one MsgZerocopySender."""
        try:
            listener.settimeout(PREPARE_SEND_ACCEPT_TIMEOUT)
            try:
                conn, peer = listener.accept()
            except socket.timeout:
                raise RuntimeError(
                    f"accept timed out for pool-region set sid={sid} "
                    f"n={len(resolved)} after {PREPARE_SEND_ACCEPT_TIMEOUT}s"
                )
            finally:
                try:
                    listener.close()
                except Exception:
                    pass

            token_buf = b""
            while len(token_buf) < TOKEN_BYTES:
                chunk = conn.recv(TOKEN_BYTES - len(token_buf))
                if not chunk:
                    raise RuntimeError(
                        f"peer closed before token (sid={sid} pool-regions)"
                    )
                token_buf += chunk
            if token_buf != token:
                raise RuntimeError(
                    f"token mismatch from {peer} (sid={sid} pool-regions)"
                )

            pool_mm = self._pool_mm
            if pool_mm is None:
                raise RuntimeError(
                    f"pool mmap unavailable on send (sid={sid})"
                )

            try:
                with MsgZerocopySender(conn) as sender:
                    for rid, off, sz in resolved:
                        if sz == 0:
                            continue
                        sender.send_mmap(pool_mm, off, sz)
                    sender.drain_and_close(timeout=120.0)
            except BaseException as exc:
                LOGGER.exception(
                    "pool regions send mid-stream failure sid=%s n=%d: %s",
                    sid, len(resolved), exc,
                )
                raise

            LOGGER.info(
                "pool regions send done: sid=%s n=%d bytes=%d",
                sid, len(resolved), sum(sz for _, _, sz in resolved),
            )
        except BaseException as exc:
            LOGGER.exception(
                "pool regions send failed sid=%s n=%d: %s",
                sid, len(resolved), exc,
            )

    def pool_pull_regions(
        self,
        sid: str,
        src_host_id: str,
        region_specs: list[tuple[int, int]],
        *,
        connect_timeout: float = 10.0,
    ) -> dict[str, Any]:
        """Phase 4 receiver side: pull N pool regions from ``src_host_id``.

        ``region_specs = [(region_id, expected_size), ...]``. For each
        region already present locally with a slot ≥ expected_size,
        skip (idempotent — handles concurrent kickoffs in the hot path).
        For each missing region, allocate locally, RPC the source to
        open one listener, then receive all in one TCP via
        MsgZerocopyReceiver.

        On success: returns ``placements`` (per-region offsets),
        ``pulled`` (count moved over the wire), and ``skipped_local``
        (idempotent skips). The caller (dispatcher kickoff) is
        responsible for writing the pool_owner overlay and firing
        ``pool_free_regions.remote`` on the source — this keeps the
        actor stateless wrt Redis, the dispatcher is the natural
        coordinator that already holds a Redis client.

        Failure mode: partial mid-stream raises ``MsgZerocopyTruncated``
        or ``MsgZerocopyError``; this function frees any locally-allocated
        slot for the regions we hadn't completed yet (best-effort) and
        re-raises.
        """
        if self._pool is None:
            raise RuntimeError(
                "arena pool not initialized on this actor "
                "(pass pool_path/size or set LOOSELEAF_ARENA_POOL_PATH/LOOSELEAF_ARENA_POOL_SIZE_GIB)"
            )
        if not region_specs:
            return {
                "ok": True, "sid": sid, "src_host_id": src_host_id,
                "placements": [], "pulled": 0, "skipped_local": 0,
            }

        import ray  # lazy

        # 1. Idempotent triage.
        live = self._pool.regions_for_session(sid)
        to_pull: list[tuple[int, int]] = []           # (rid, expected_size)
        already_local: list[dict[str, Any]] = []      # placements
        for rid, expected_size in region_specs:
            slot = live.get(rid)
            if slot is not None and slot.size >= expected_size:
                already_local.append({
                    "region_id": int(rid),
                    "local_offset": int(slot.offset),
                    "local_size": int(slot.size),
                    "size": int(expected_size),
                    "already_local": True,
                })
                continue
            to_pull.append((int(rid), int(expected_size)))

        if not to_pull:
            return {
                "ok": True, "sid": sid, "src_host_id": src_host_id,
                "placements": already_local,
                "pulled": 0,
                "skipped_local": len(already_local),
            }

        # 2. Allocate matching local slots for the regions we need to
        #    pull. Track per-region success so we can free on failure.
        allocated: list[tuple[int, int, int]] = []   # (rid, off, size)
        try:
            for rid, expected_size in to_pull:
                slot = self._pool.alloc_region(sid, rid, expected_size)
                allocated.append((rid, slot.offset, slot.size))

            # 3. Set up source-side listener.
            src_actor = _get_actor_handle(src_host_id)
            endpoint = ray.get(src_actor.pool_prepare_send_regions.remote(
                sid, [(rid, sz) for rid, sz in to_pull],
            ))
            host = endpoint["host"]
            port = endpoint["port"]
            token = bytes.fromhex(endpoint["token_hex"])

            pool_mm = self._pool_mm
            if pool_mm is None:
                raise RuntimeError(
                    f"pool mmap unavailable on receive (sid={sid})"
                )

            # 4. TCP connect + token + sequential recv.
            sock: Optional[socket.socket] = None
            try:
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.settimeout(connect_timeout)
                try:
                    sock.connect((host, port))
                except (socket.timeout, OSError) as exc:
                    raise MsgZerocopyError(
                        f"connect to {host}:{port} for pool-region pull "
                        f"(sid={sid} n={len(to_pull)}) failed: {exc}"
                    ) from exc
                sock.settimeout(None)
                sock.sendall(token)

                t0 = time.perf_counter()
                for (rid, off, _local_sz), (_rid2, expected_size) in zip(
                    allocated, to_pull,
                ):
                    if expected_size == 0:
                        continue
                    receiver = MsgZerocopyReceiver(
                        sock, pool_mm,
                        total_bytes=expected_size,
                        dst_offset=off,
                    )
                    receiver.recv_into_mmap()
                elapsed = time.perf_counter() - t0
            finally:
                if sock is not None:
                    try:
                        sock.close()
                    except Exception:
                        pass

            # 5. Overlay HSET is now done by the dispatcher kickoff
            # caller after this RPC returns success (keeps the actor
            # stateless wrt Redis). Receiver records the host_id of
            # newly-pulled regions only in the response placements.

            placements = already_local + [
                {
                    "region_id": int(rid),
                    "local_offset": int(off),
                    "local_size": int(local_sz),
                    "size": int(expected_size),
                    "already_local": False,
                }
                for (rid, off, local_sz), (_rid2, expected_size) in zip(
                    allocated, to_pull,
                )
            ]
            LOGGER.info(
                "pool regions pull done: sid=%s src=%s pulled=%d "
                "skipped_local=%d bytes=%d elapsed=%.3fs",
                sid, src_host_id, len(allocated), len(already_local),
                sum(sz for _, sz in to_pull), elapsed,
            )
            # L1 data-plane summary, sibling of [POOL-WRITE].
            try:
                from looseleaf_backend._log import dlog as _dlog
                _bytes = sum(sz for _, sz in to_pull)
                _dlog(
                    level=1, depth=2, tag="POOL-PULL",
                    msg=(
                        f"sid={sid} src={src_host_id} "
                        f"pulled={len(allocated)} "
                        f"skipped_local={len(already_local)} "
                        f"bytes={_bytes} "
                        f"elapsed_ms={elapsed*1000:.1f}"
                    ),
                )
            except Exception:
                pass
            # Publish the new free_bytes once after the whole bulk pull
            # (vs per-alloc in the loop) — placement only needs the
            # net change.
            self._publish_pool_free_bytes()
            return {
                "ok": True,
                "sid": sid,
                "src_host_id": src_host_id,
                "placements": placements,
                "pulled": len(allocated),
                "skipped_local": len(already_local),
                "elapsed_seconds": elapsed,
            }

        except BaseException:
            # Free any local slots we allocated; the partial bytes are
            # discarded along with the slot. Best-effort.
            for rid, _off, _sz in allocated:
                try:
                    self._pool.free_region(sid, rid)
                except Exception:
                    pass
            # Publish the post-cleanup free_bytes so placement reflects
            # the freed-back state (not the high-water mark mid-pull).
            self._publish_pool_free_bytes()
            LOGGER.exception(
                "pool regions pull failed (sid=%s src=%s n=%d, "
                "freed %d local slots)",
                sid, src_host_id, len(to_pull), len(allocated),
            )
            raise

    def pool_free_regions(
        self, sid: str, region_ids: list[int],
    ) -> dict[str, Any]:
        """Phase 4: idempotent bulk free of pool regions.

        Returns ``{ok, freed, missing}``. Called by the dispatcher
        kickoff after a successful ``pool_pull_regions`` to release the
        source's slots.
        """
        if self._pool is None:
            return {"ok": True, "freed": 0, "missing": len(region_ids)}
        freed = 0
        missing = 0
        live = self._pool.regions_for_session(sid)
        for rid in region_ids:
            if rid in live:
                try:
                    self._pool.free_region(sid, rid)
                    freed += 1
                except Exception:
                    LOGGER.warning(
                        "pool_free_regions: free failed sid=%s rid=%s",
                        sid, rid,
                    )
            else:
                missing += 1
        if freed:
            self._publish_pool_free_bytes()
        return {
            "ok": True, "sid": sid,
            "freed": freed, "missing": missing,
        }

    # ------------------------------------------------------------------
    # Phase 4: unit pickle blob cross-host transfer.
    #
    # Pool regions carry the raw tensor bytes (GPU SIDs + OOB CPU
    # tensors), but each checkpoint-backend unit ALSO writes a pickle
    # blob to ``session_base/<sid>/unit_<uid>.pkl`` holding the object
    # graph, dtype/shape metadata, and ExternalRef placeholders. The
    # restore path reads this blob first then splices pool bytes back
    # in via the placeholders — so the blob is mandatory for restore.
    #
    # Closure-scoped: caller passes the unit ids it actually needs;
    # source ships exactly those over a single MSG_ZEROCOPY TCP socket.
    #
    # Protocol mirrors ``pool_prepare_send_regions`` /
    # ``pool_pull_regions``: source opens an ephemeral TCP listener,
    # sender thread mmaps each pkl file and pipes through
    # ``MsgZerocopySender.send_mmap`` (zero-copy from page cache);
    # receiver pre-allocates each local file via ``open_or_create_mmap``
    # (ftruncate + mmap) and ``MsgZerocopyReceiver.recv_into_mmap``
    # writes the kernel-recv'd bytes directly into the destination page
    # cache. End-to-end userspace 0 memcpy + no pickle round-trip.
    # ------------------------------------------------------------------

    _BLOB_NAME_RE = __import__("re").compile(r"unit_\d+\.g\d+\.pkl")

    def pool_prepare_send_blobs(
        self,
        sid: str,
        filenames: list[str],
    ) -> dict[str, Any]:
        """Phase 4 source side: stream per-unit pickle blobs via
        MSG_ZEROCOPY.

        Mirrors ``pool_prepare_send_regions`` but the mmap source is
        each ``session_base/<sid>/<filename>`` rather than the pool's
        big mmap. Closure-scoped — the caller passes the exact
        generation-qualified blob filenames the manifest names
        (``unit_<uid>.g<gen>.pkl``, 16·A1), so a stale generation on
        either side can never be confused with the current one. Names
        not matching that pattern are rejected (path-traversal guard);
        missing files are silently dropped from the part list (the
        receiver detects them by comparing its request against the
        returned ``parts``).

        Session-level metadata (manifest, fingerprints baselines,
        ``pool_owner`` overlay, last_home hint) all live in Redis and
        do NOT travel through this bundle — cluster-wide visibility
        comes for free without the cross-host file transfer.

        Returns ``{host, port, token_hex, parts}`` where ``parts`` is
        ``[[filename, size], ...]`` in send order. When no files are
        present, returns empty endpoint (``port == 0``) and the
        receiver short-circuits.
        """
        session_dir = os.path.join(self._session_base, sid)
        parts: list[tuple[str, int]] = []   # (filename, size)

        # Per-unit pkl blobs only — session-level metadata lives in
        # Redis (manifest, fingerprints, pool_owner overlay).
        for filename in filenames:
            if not isinstance(filename, str) or not self._BLOB_NAME_RE.fullmatch(filename):
                LOGGER.warning(
                    "pool_prepare_send_blobs: rejecting blob name %r "
                    "(must match unit_<uid>.g<gen>.pkl)", filename,
                )
                continue
            path = os.path.join(session_dir, filename)
            try:
                size = os.stat(path).st_size
            except FileNotFoundError:
                continue
            except Exception as exc:
                LOGGER.warning(
                    "pool_prepare_send_blobs: stat failed %s: %s",
                    path, exc,
                )
                continue
            if size > 0:
                parts.append((filename, int(size)))

        if not parts:
            return {
                "host": self._fqdn, "port": 0, "token_hex": "",
                "parts": [],
            }

        token = secrets.token_bytes(TOKEN_BYTES)
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("0.0.0.0", 0))
        listener.listen(1)
        port = listener.getsockname()[1]

        thread = threading.Thread(
            target=self._run_accept_and_send_blobs,
            args=(listener, token, list(parts), sid),
            name=f"pool-send-blobs-{sid[:8]}-n{len(parts)}",
            daemon=True,
        )
        thread.start()

        return {
            "host": self._fqdn,
            "port": port,
            "token_hex": token.hex(),
            "parts": [[name, sz] for name, sz in parts],
        }

    def _run_accept_and_send_blobs(
        self,
        listener: socket.socket,
        token: bytes,
        parts: list[tuple[str, int]],
        sid: str,
    ) -> None:
        """Accept one peer, verify token, then stream each file on the
        same socket via one ``MsgZerocopySender``. ``parts`` is
        ``[(filename, size), ...]`` — each filename is resolved against
        ``session_base/<sid>/`` regardless of whether it's a per-unit
        ``unit_<uid>.pkl`` or a session-level extra like
        ``fingerprints.json``."""
        try:
            listener.settimeout(PREPARE_SEND_ACCEPT_TIMEOUT)
            try:
                conn, peer = listener.accept()
            except socket.timeout:
                raise RuntimeError(
                    f"accept timed out for blob send sid={sid} "
                    f"n={len(parts)} after {PREPARE_SEND_ACCEPT_TIMEOUT}s"
                )
            finally:
                try:
                    listener.close()
                except Exception:
                    pass

            token_buf = b""
            while len(token_buf) < TOKEN_BYTES:
                chunk = conn.recv(TOKEN_BYTES - len(token_buf))
                if not chunk:
                    raise RuntimeError(
                        f"peer closed before token (sid={sid} blobs)"
                    )
                token_buf += chunk
            if token_buf != token:
                raise RuntimeError(
                    f"token mismatch from {peer} (sid={sid} blobs)"
                )

            session_dir = os.path.join(self._session_base, sid)
            with MsgZerocopySender(conn) as sender:
                for filename, size in parts:
                    if size == 0:
                        continue
                    path = os.path.join(session_dir, filename)
                    fd = os.open(path, os.O_RDONLY)
                    mm: Optional[mmap.mmap] = None
                    try:
                        # File may have shrunk between prepare_send and
                        # now (concurrent overwrite). Shrunk → caller
                        # short-recvs and surfaces a clear error.
                        file_size = os.fstat(fd).st_size
                        if file_size < size:
                            raise RuntimeError(
                                f"blob {filename} shrunk between "
                                f"prepare and send ({size} → {file_size})"
                            )
                        mm = mmap.mmap(
                            fd, size, mmap.MAP_SHARED, mmap.PROT_READ,
                        )
                    finally:
                        os.close(fd)
                    try:
                        sender.send_mmap(mm, 0, size)
                    finally:
                        try:
                            mm.close()
                        except Exception:
                            pass
                sender.drain_and_close(timeout=120.0)

            LOGGER.info(
                "blob send done: sid=%s parts=%d bytes=%d",
                sid, len(parts), sum(sz for _, sz in parts),
            )
        except BaseException as exc:
            LOGGER.exception(
                "blob send failed sid=%s n=%d: %s", sid, len(parts), exc,
            )

    def pull_unit_blobs(
        self,
        sid: str,
        src_host_id: str,
        filenames: list[str],
        *,
        connect_timeout: float = 10.0,
    ) -> dict[str, Any]:
        """Phase 4 receiver side: pull unit pickle blobs from
        ``src_host_id`` via MSG_ZEROCOPY.

        ``filenames`` are the exact generation-qualified blob names the
        manifest records (``unit_<uid>.g<gen>.pkl``, 16·A1). A non-empty
        local file with that exact name is current by construction —
        the skip is safe against re-migration staleness, because a
        previous generation has a different name (review 17·D1). For
        each missing name, RPC the source to open one listener and recv
        via ``MsgZerocopyReceiver.recv_into_mmap`` into a ``.tmp`` file
        + atomic ``os.replace`` so a partial recv can't poison a future
        restore.

        Session-level metadata (manifest, fingerprints, pool_owner
        overlay, last_home hint) lives in Redis and is visible to the
        receiver cluster-wide without going through this transport.

        Returns ``{ok, sid, src_host_id, pulled, skipped_local,
        missing, bytes, elapsed_seconds}``. ``missing`` counts blobs
        the source didn't have — typically a manifest-vs-filesystem
        mismatch.
        """
        import ray  # lazy

        if not filenames:
            return {
                "ok": True, "sid": sid, "src_host_id": src_host_id,
                "pulled": 0, "skipped_local": 0, "missing": 0, "bytes": 0,
            }

        session_dir = os.path.join(self._session_base, sid)
        os.makedirs(session_dir, exist_ok=True)

        # 1. Idempotent triage — a non-empty local file under the exact
        # generation-qualified name is current by construction; skip.
        # (Handles concurrent kickoff races; stale generations have
        # different filenames and never match.)
        to_pull: list[str] = []
        skipped_local = 0
        for filename in filenames:
            if not isinstance(filename, str) or not self._BLOB_NAME_RE.fullmatch(filename):
                LOGGER.warning(
                    "pull_unit_blobs: rejecting blob name %r", filename,
                )
                continue
            path = os.path.join(session_dir, filename)
            try:
                if os.path.getsize(path) > 0:
                    skipped_local += 1
                    continue
            except OSError:
                pass
            to_pull.append(filename)

        if not to_pull:
            return {
                "ok": True, "sid": sid, "src_host_id": src_host_id,
                "pulled": 0, "skipped_local": skipped_local,
                "missing": 0, "bytes": 0,
            }

        # 2. RPC source for endpoint + accepted parts (filtered to what
        #    actually exists on src; may include session extras like
        #    fingerprints.json appended after the per-unit pkls).
        src_actor = _get_actor_handle(src_host_id)
        endpoint = ray.get(
            src_actor.pool_prepare_send_blobs.remote(sid, list(to_pull))
        )
        raw_parts = endpoint.get("parts") or []
        parts: list[tuple[str, int]] = [
            (str(p[0]), int(p[1])) for p in raw_parts
        ]

        # Report blobs the source didn't have (manifest-vs-filesystem
        # mismatch on the source).
        present = {name for name, _sz in parts}
        missing_names = [f for f in to_pull if f not in present]
        for name in missing_names:
            LOGGER.warning(
                "pull_unit_blobs: blob missing on src sid=%s blob=%s "
                "src=%s",
                sid, name, src_host_id,
            )

        if not parts:
            return {
                "ok": True, "sid": sid, "src_host_id": src_host_id,
                "pulled": 0, "skipped_local": skipped_local,
                "missing": len(missing_names), "bytes": 0,
            }

        host = endpoint["host"]
        port = int(endpoint["port"])
        token = bytes.fromhex(endpoint["token_hex"])

        # 3. Pre-allocate local .tmp files (ftruncate + mmap RW).
        # tmp paths separate so a mid-stream failure can't replace a
        # previously-good blob.
        tmp_paths: list[str] = []
        final_paths: list[str] = []
        mms: list[mmap.mmap] = []
        sock: Optional[socket.socket] = None
        try:
            for filename, size in parts:
                final = os.path.join(session_dir, filename)
                tmp = final + f".tmp.{os.getpid()}"
                final_paths.append(final)
                tmp_paths.append(tmp)
                mms.append(open_or_create_mmap(tmp, size))

            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(connect_timeout)
            try:
                sock.connect((host, port))
            except (socket.timeout, OSError) as exc:
                raise MsgZerocopyError(
                    f"connect to {host}:{port} for blob pull "
                    f"(sid={sid} n={len(parts)}) failed: {exc}"
                ) from exc
            sock.settimeout(None)
            sock.sendall(token)

            # 4. Receive each part in declared order on the same socket.
            t0 = time.perf_counter()
            for (_filename, size), mm in zip(parts, mms):
                receiver = MsgZerocopyReceiver(
                    sock, mm, total_bytes=size,
                )
                receiver.recv_into_mmap()
            elapsed = time.perf_counter() - t0

            # 5. Close mmaps before rename so the page cache is durable.
            for mm in mms:
                try:
                    mm.close()
                except BufferError:
                    # MsgZerocopy side may still hold a buffer export;
                    # OS reclaims on rename / process exit.
                    pass
                except Exception:
                    pass
            mms.clear()

            # 6. Atomic rename .tmp → final.
            total_bytes = 0
            for (_filename, size), tmp, final in zip(
                parts, tmp_paths, final_paths,
            ):
                os.replace(tmp, final)
                total_bytes += size

            LOGGER.info(
                "unit blobs pull done: sid=%s src=%s pulled=%d "
                "skipped_local=%d missing=%d bytes=%d elapsed=%.3fs",
                sid, src_host_id, len(parts), skipped_local,
                len(missing_names), total_bytes, elapsed,
            )
            try:
                from looseleaf_backend._log import dlog as _dlog
                _dlog(
                    level=1, depth=2, tag="POOL-BLOB-PULL",
                    msg=(
                        f"sid={sid} src={src_host_id} "
                        f"pulled={len(parts)} skipped_local={skipped_local} "
                        f"missing={len(missing_names)} bytes={total_bytes} "
                        f"elapsed_ms={elapsed*1000:.1f}"
                    ),
                )
            except Exception:
                pass

            return {
                "ok": True, "sid": sid, "src_host_id": src_host_id,
                "pulled": len(parts), "skipped_local": skipped_local,
                "missing": len(missing_names), "bytes": total_bytes,
                "elapsed_seconds": elapsed,
            }
        except BaseException:
            # Cleanup: close any mmaps still open, unlink .tmp files.
            for mm in mms:
                try:
                    mm.close()
                except Exception:
                    pass
            for tmp in tmp_paths:
                try:
                    os.unlink(tmp)
                except Exception:
                    pass
            LOGGER.exception(
                "unit blobs pull failed (sid=%s src=%s n=%d)",
                sid, src_host_id, len(parts),
            )
            raise
        finally:
            if sock is not None:
                try:
                    sock.close()
                except Exception:
                    pass

    # ------------------------------------------------------------------
    # Release: free pool regions + session dirs
    # ------------------------------------------------------------------

    def release(self, sid: str) -> dict[str, Any]:
        """Session-end release: free every dlmalloc region this session
        owned in the host pool, then drop empty per-session directories.
        Idempotent.

        Pre-Phase 5 also unlinked per-session ``arena.bin`` /
        ``oob_arena.bin`` / layout JSON files. Phase 5 doesn't produce
        those — all storage lives in the host-wide pool — so the
        cleanup collapsed to ``pool.free_session(sid)`` plus an
        ``rmdir`` of any leftover empty session dir.
        """
        if self._pool is not None:
            self._pool.free_session(sid)
            self._publish_pool_free_bytes()
            LOGGER.info(
                "arena pool: released session=%s, "
                "in_use_bytes=%d n_sessions=%d n_regions=%d",
                sid,
                self._pool.total_allocated(),
                self._pool.n_sessions(),
                self._pool.n_regions(),
            )
        for base in (self._arena_base, self._session_base):
            session_dir = os.path.join(base, sid)
            if os.path.isdir(session_dir):
                try:
                    os.rmdir(session_dir)   # only succeeds when empty
                except OSError:
                    pass
        return {"ok": True, "sid": sid}


# ---- Ray-decorated wrapper ----
#
# Defined lazily so the module is importable (and unit-testable) on
# machines without Ray. The decorator is applied at actor creation time
# in get_arena_actor, copying the pattern in runtime.py.


def _is_actor_exists_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return "already" in msg and ("actor" in msg or "exists" in msg)


def _get_actor_handle(host_id: str) -> Any:
    """Return a Ray actor handle for the given host_id; create if missing."""
    import ray

    name = ACTOR_NAME_FMT.format(host_id=host_id)
    namespace = os.environ.get(
        "LOOSELEAF_RAY_NAMESPACE", ACTOR_NAMESPACE,
    )
    try:
        return ray.get_actor(name, namespace=namespace)
    except ValueError:
        pass
    # Actor not found — try to create it. Resource label pins it to the
    # host that declared "host_<host_id>: 1" in its ray start.
    decorated = ray.remote(num_cpus=0, max_concurrency=1)(_ArenaOwnerActor)
    options = {
        "name": name,
        "namespace": namespace,
        "lifetime": "detached",
        "resources": {
            RESOURCE_LABEL_FMT.format(host_id=host_id): ACTOR_RESOURCE_UNITS,
        },
    }
    try:
        return decorated.options(**options).remote(host_id=host_id)
    except Exception as exc:
        if _is_actor_exists_error(exc):
            return ray.get_actor(name, namespace=namespace)
        raise


def get_arena_actor(host_id: str) -> Any:
    """Return the ``ArenaOwnerActor`` handle for ``host_id``.

    Idempotent: first caller creates, subsequent callers look up by name.
    Raises if Ray is not initialized or the host's resource label is not
    declared on any node in the cluster (in which case actor creation
    would hang waiting for a matching node).
    """
    return _get_actor_handle(host_id)


# ARENA_POOL_DESIGN Phase 4: per-region ownership overlay.
#
# Redis HASH keyed by sid; field = str(region_id), value = host_id.
# region_id encoding follows the rest of Phase 3/4:
#   ≥ 0  → unit_id (GPU slice in that unit's pool region)
#   < 0  → -unit_id - 1 (OOB slice)
#
# Writers: save (origin host), pool_pull_regions (receiver host).
# Readers: dispatcher kickoff (closure scan), restore guard,
# session-end fan-out.
#
# Partition by region_id makes the overlay lock-free: a given region
# physically lives on exactly one host at a time, and every writer
# knows its own host_id, so concurrent HSETs on the same field always
# carry the same value (last-write-wins is a no-op).
#
# Fallback: when a field is missing (cold cluster bring-up, Redis
# eviction), readers consult ``manifest.units[uid].arena_host /
# oob_host`` (immutable origin host set at save).
POOL_OWNER_KEY_FMT = "looseleaf:session:{sid}:pool_owner"
POOL_OWNER_TTL_SECONDS = 7 * 24 * 3600   # matches gpu_arena_last_home

# Per-host pool free byte budget published by the arena actor on every
# pool mutation (alloc / free / pull). Placement reads this to size
# cluster-wide capacity decisions without a Ray round-trip to the
# actor. TTL is shorter than overlay/last_home because a stale value
# would silently mis-route — better to drop the host from candidates
# when its actor stops publishing than to send work somewhere that
# can no longer accept it.
POOL_FREE_BYTES_KEY_FMT = "looseleaf:host:{host_id}:pool_free_bytes"
POOL_FREE_BYTES_TTL_SECONDS = 60 * 60   # 1 h


def pool_owner_hset(
    redis_client: Any,
    sid: str,
    region_to_host: dict[int, str],
) -> None:
    """Phase 4: HSET multiple region_id → host mappings in one pipeline.

    No-op when ``redis_client`` is None (tests, flag-off paths) or the
    mapping is empty. Failures logged, never raised — overlay is a hint
    cached over manifest; readers fall back to manifest origin host.
    """
    if redis_client is None or not region_to_host:
        return
    key = POOL_OWNER_KEY_FMT.format(sid=sid)
    try:
        pipe = redis_client.pipeline()
        for region_id, host_id in region_to_host.items():
            pipe.hset(key, str(region_id), host_id)
        pipe.expire(key, POOL_OWNER_TTL_SECONDS)
        pipe.execute()
    except Exception as exc:
        LOGGER.warning(
            "pool_owner_hset: redis HSET failed sid=%s n=%d err=%s",
            sid, len(region_to_host), exc,
        )


def pool_owner_hgetall(
    redis_client: Any, sid: str,
) -> dict[int, str]:
    """Phase 4: HGETALL pool_owner overlay → {region_id: host_id}.

    Returns empty dict when ``redis_client`` is None or the key is
    missing. Caller should fall back to ``manifest.units[uid].arena_host
    / oob_host`` for any region_id absent from the result.
    """
    if redis_client is None:
        return {}
    key = POOL_OWNER_KEY_FMT.format(sid=sid)
    try:
        raw = redis_client.hgetall(key)
    except Exception as exc:
        LOGGER.warning(
            "pool_owner_hgetall: redis HGETALL failed sid=%s err=%s",
            sid, exc,
        )
        return {}
    out: dict[int, str] = {}
    for k, v in (raw or {}).items():
        k_s = k.decode("utf-8") if isinstance(k, bytes) else str(k)
        v_s = v.decode("utf-8") if isinstance(v, bytes) else str(v)
        try:
            out[int(k_s)] = v_s
        except ValueError:
            continue
    return out


def pool_owner_delete(redis_client: Any, sid: str) -> None:
    """Phase 4: DEL the pool_owner overlay for a session (end-of-life)."""
    if redis_client is None:
        return
    key = POOL_OWNER_KEY_FMT.format(sid=sid)
    try:
        redis_client.delete(key)
    except Exception as exc:
        LOGGER.warning(
            "pool_owner_delete: redis DEL failed sid=%s err=%s",
            sid, exc,
        )


def pool_release_all_hosts(
    redis_client: Any,
    sid: str,
    *,
    exclude_host: str | None = None,
) -> dict[str, Any]:
    """ARENA_POOL_DESIGN Phase 4: session-end fan-out pool cleanup.

    Walks the ``pool_owner`` overlay to find every host that holds a
    pool region for this session, then fire-and-forget
    ``actor.pool_free_session.remote(sid)`` on each. Finally drops the
    overlay key itself.

    Mirrors ``release_all_oob_hosts`` but uses the pool-owner overlay
    (Phase 4 ownership truth) as the host directory instead of the OOB
    layout file (Phase 3 OOB directory).

    Best-effort: failures logged, never raised. The pool's own
    ``free_session`` is idempotent, so retries are harmless if a fan-out
    is repeated.
    """
    hosts = set(pool_owner_hgetall(redis_client, sid).values())
    if exclude_host:
        hosts.discard(exclude_host)
    if not hosts:
        # Even with no overlay state, drop the (possibly stale) key.
        pool_owner_delete(redis_client, sid)
        return {"ok": True, "sid": sid, "released_hosts": []}

    released: list[str] = []
    failures: list[tuple[str, str]] = []
    for host in sorted(hosts):
        try:
            actor = get_arena_actor(host)
            actor.pool_free_session.remote(sid=sid)   # fire-forget
            released.append(host)
        except Exception as exc:
            failures.append((host, str(exc)))
            LOGGER.warning(
                "pool_release_all_hosts: pool_free_session on %s "
                "failed: sid=%s err=%s",
                host, sid, exc,
            )
    # Drop the overlay key now that the data is being torn down.
    pool_owner_delete(redis_client, sid)
    # Drop the per-SID fingerprint baselines key. ChunkedDirtyTracker
    # baselines are only meaningful for live sessions; freed regions
    # imply the baselines are orphaned. Cleanup at the same site keeps
    # the session-end teardown atomic from Redis' perspective.
    try:
        from looseleaf_backend.checkpoint import (
            delete_session_fingerprints,
        )
        delete_session_fingerprints(sid, redis_client)
    except Exception as exc:
        LOGGER.warning(
            "pool_release_all_hosts: fingerprints DEL failed: "
            "sid=%s err=%s",
            sid, exc,
        )
    return {
        "ok": not failures,
        "sid": sid,
        "released_hosts": released,
        "failures": failures,
    }


def flip_arena_ownership(
    redis_client: Any,
    sid: str,
    old_home: str,
    new_host_id: str,
) -> None:
    """Atomic-ish ownership flip for cross-host arena migration.

    Called from two places after a successful ``pull_from``:

    - dispatcher's ``_maybe_kickoff_arena_pull`` when it pulls
      ahead-of-time (wrapped in ``asyncio.to_thread``)
    - GPU worker's ``_record_arena_home_transition`` when dispatcher
      kickoff was skipped / failed and the worker pulled itself

    Exactly one of the two runs in a given migration: if dispatcher
    succeeds, it flips ownership and the worker sees ``last_home==self``
    and bails out before reaching its transition helper.

    Both steps are best-effort (each wrapped in try/except):

    - ``redis.set(gpu_arena_last_home, new_host_id, ex=7d)``
    - ``ray.get(get_arena_actor(old_home).release.remote(sid))``

    A missed writeback is self-corrected on the next cell's
    ``_refresh_arena_home``; a missed release leaves stale files on
    the old host (manual/reaper cleanup).
    """
    # Local import to keep this module usable from test paths that
    # haven't imported placement yet (avoids a circular with dispatcher).
    from looseleaf_backend.placement import SESSION_GPU_HOME_KEY_FMT

    if redis_client is not None:
        try:
            redis_client.set(
                SESSION_GPU_HOME_KEY_FMT.format(sid=sid),
                new_host_id,
                ex=7 * 24 * 3600,
            )
        except Exception as exc:
            LOGGER.warning(
                "arena ownership flip: last_home writeback failed: "
                "sid=%s err=%s", sid, exc,
            )

    # Phase 5: pool is mandatory — there is no whole ``arena.bin`` file
    # on the old host to release. Per-region cleanup is handled by the
    # dispatcher kickoff's fire-forget ``pool_free_regions`` right after
    # the pull succeeds.


__all__ = [
    "ACTOR_NAMESPACE",
    "ACTOR_NAME_FMT",
    "DEFAULT_POOL_PATH",
    "DEFAULT_POOL_SIZE_GIB",
    "ENV_POOL_PATH",
    "ENV_POOL_SIZE_GIB",
    "OutOfPool",
    "flip_arena_ownership",
    "RESOURCE_LABEL_FMT",
    "_ArenaOwnerActor",
    "get_arena_actor",
]
