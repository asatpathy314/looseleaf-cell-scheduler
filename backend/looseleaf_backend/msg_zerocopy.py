# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""MSG_ZEROCOPY TCP transport for cross-host arena migration.

Wraps Linux's ``send(MSG_ZEROCOPY)`` (kernel 4.14+) into ``MsgZerocopySender``
and ``MsgZerocopyReceiver`` classes that exchange mmap regions between two
TCP sockets without a userspace memcpy on the source side.

Usage (sender side)::

    with MsgZerocopySender(sock) as sender:
        sender.send_mmap(mm, 0, len(mm))
        sender.drain_and_close(timeout=60.0)
    # sender.stats.kernel_copied_count must be 0 for true zero-copy

Usage (receiver side)::

    receiver = MsgZerocopyReceiver(sock, mm, total_bytes=len(mm))
    receiver.recv_into_mmap()
    # mm now contains the bytes

This module has NO dependency on the rest of looseleaf serverless. It is a
pure transport primitive. See ``arena_actor.py`` for the service that
uses it.

Kernel requirement: Linux 4.14+ for ``SO_ZEROCOPY`` + ``MSG_ZEROCOPY`` on
TCP. Below that, ``setsockopt(SO_ZEROCOPY, 1)`` raises ``OSError``. Tests
are gated on ``requires_msg_zerocopy``.
"""
from __future__ import annotations

import logging
import mmap
import os
import select
import socket
import struct
import threading
import weakref
from dataclasses import dataclass, field
from typing import Optional

LOGGER = logging.getLogger("looseleaf.msg_zerocopy")


# ---- Linux MSG_ZEROCOPY constants (not all reliably exported by Python) ----

MSG_ZEROCOPY = 0x4000000
MSG_ERRQUEUE = 0x2000
SO_ZEROCOPY = 60
IP_RECVERR = 11
IPPROTO_IP = 0

# struct sock_extended_err { u32 ee_errno; u8 ee_origin; u8 ee_type;
#                            u8 ee_code; u8 ee_pad;
#                            u32 ee_info; u32 ee_data; }
SOCK_EXTENDED_ERR_FMT = "=IBBBBII"
SOCK_EXTENDED_ERR_SIZE = struct.calcsize(SOCK_EXTENDED_ERR_FMT)

SO_EE_ORIGIN_ZEROCOPY = 5
SO_EE_CODE_ZEROCOPY_COPIED = 1  # bit 0 in ee_code: kernel fell back to copy


DEFAULT_CHUNK_SIZE = 2 * 1024 * 1024  # 2 MiB — above MSG_ZEROCOPY's ~10 KiB fallback threshold


# ---- Exceptions ----


class MsgZerocopyError(Exception):
    """Base exception for MSG_ZEROCOPY transport errors."""


class MsgZerocopyTruncated(MsgZerocopyError):
    """Receiver got EOF before ``total_bytes`` were received.

    Indicates source host closed mid-transfer (crashed / network dropped).
    The caller must treat the partial destination as corrupt.
    """


class MsgZerocopyCompletionTimeout(MsgZerocopyError):
    """Completion drain did not see the final sequence number in time.

    Hard-fails the sender to avoid leaking kernel-pinned pages. Raising
    here is preferable to closing the socket with outstanding completions
    (which is what silently leaks kernel memory).
    """


# ---- Stats (for assertions in tests + production observability) ----


@dataclass
class SenderStats:
    bytes_sent: int = 0
    send_calls: int = 0
    # Highest sequence number reported completed by the kernel.
    last_completed_seq: int = -1
    # How many sends the kernel fell back to copy for (should be 0 for
    # true zero-copy on chunks above the ~10 KiB threshold).
    kernel_copied_count: int = 0


@dataclass
class ReceiverStats:
    bytes_received: int = 0
    recv_calls: int = 0


# ---- Helpers ----


def open_or_create_mmap(
    path: str,
    size: int,
    *,
    truncate: bool = True,
) -> mmap.mmap:
    """Open a file and mmap it RW with the given size.

    If ``truncate``, forces the file's size to ``size`` via ``ftruncate``
    (safe to call on an existing file — resizes it). Caller is responsible
    for closing/munmapping and deleting the file.
    """
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        if truncate:
            os.ftruncate(fd, 0)
            os.ftruncate(fd, size)
        mm = mmap.mmap(fd, size, mmap.MAP_SHARED,
                       mmap.PROT_READ | mmap.PROT_WRITE)
    finally:
        # mmap holds its own reference; close the fd.
        os.close(fd)
    return mm


# ---- Sender ----


class MsgZerocopySender:
    """Chunked MSG_ZEROCOPY send + completion-drain manager.

    Usage as a context manager ensures ``drain_and_close`` is called
    before the socket is released, so kernel-pinned pages are released.
    Orphan detection: a ``weakref.finalize`` hook logs if the sender is
    GC'd without explicit drain, which would leak kernel pages.
    """

    def __init__(
        self,
        sock: socket.socket,
        *,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
    ) -> None:
        self._sock = sock
        self._chunk_size = chunk_size
        self._stats = SenderStats()
        self._drained = False
        # Enable zero-copy on the socket. If kernel doesn't support it,
        # this raises OSError immediately — we do not silently degrade
        # to regular send because that defeats the purpose.
        try:
            sock.setsockopt(socket.SOL_SOCKET, SO_ZEROCOPY, 1)
        except OSError as exc:
            raise MsgZerocopyError(
                f"SO_ZEROCOPY not supported on this kernel: {exc}"
            ) from exc
        # Orphan detection: if this sender is GC'd without drain, log
        # loudly. Drain flips a flag; finalizer checks it.
        self._finalizer = weakref.finalize(
            self, self._warn_undrained, self._stats, id(self),
        )

    @staticmethod
    def _warn_undrained(stats: SenderStats, obj_id: int) -> None:
        # Called when sender is GC'd. If drained was never set, the
        # kernel may still hold pinned pages we sent.
        if stats.bytes_sent > 0 and stats.last_completed_seq < stats.send_calls - 1:
            LOGGER.warning(
                "MsgZerocopySender id=%d GC'd with unreaped completions "
                "(bytes_sent=%d, sends=%d, last_completed=%d). "
                "Kernel pages may be leaked. Use drain_and_close().",
                obj_id,
                stats.bytes_sent,
                stats.send_calls,
                stats.last_completed_seq,
            )

    @property
    def stats(self) -> SenderStats:
        return self._stats

    def __enter__(self) -> "MsgZerocopySender":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        # On normal exit, drain. On exception, best-effort drain with
        # short timeout so we don't mask the original exception.
        if not self._drained:
            timeout = 5.0 if exc_type is not None else 60.0
            try:
                self.drain_and_close(timeout=timeout)
            except Exception:
                # Don't let drain failure mask the original exception.
                LOGGER.exception(
                    "drain_and_close failed in __exit__ (exc_type=%s)",
                    exc_type,
                )

    def send_mmap(
        self,
        mm: mmap.mmap,
        offset: int,
        nbytes: int,
    ) -> None:
        """Send ``nbytes`` starting at ``offset`` in ``mm`` via zero-copy.

        Blocks until all bytes are handed to the kernel (not the peer).
        Completion drain happens in ``drain_and_close``.
        """
        if offset < 0 or nbytes < 0 or offset + nbytes > len(mm):
            raise ValueError(
                f"send_mmap range out of bounds: offset={offset} "
                f"nbytes={nbytes} mm_len={len(mm)}"
            )
        view = memoryview(mm)
        end = offset + nbytes
        cur = offset
        while cur < end:
            chunk_end = min(cur + self._chunk_size, end)
            # memoryview slice is zero-copy; sock.send passes the buffer
            # pointer straight through to the kernel without copying.
            slc = view[cur:chunk_end]
            try:
                n = self._sock.send(slc, MSG_ZEROCOPY)
            except (BrokenPipeError, ConnectionResetError) as exc:
                raise MsgZerocopyError(
                    f"peer closed mid-send at offset={cur} "
                    f"(sent {self._stats.bytes_sent} bytes so far)"
                ) from exc
            if n <= 0:
                raise MsgZerocopyError(
                    f"send returned {n} at offset={cur}"
                )
            cur += n
            self._stats.bytes_sent += n
            self._stats.send_calls += 1

    def drain_and_close(self, timeout: float = 60.0) -> None:
        """Wait for all MSG_ZEROCOPY completions, then close the socket.

        MUST be called before socket close or kernel pinned pages leak.
        Raises ``MsgZerocopyCompletionTimeout`` if the final sequence
        number is not reported within ``timeout`` seconds.
        """
        if self._drained:
            return
        # Mark as drained even on error, so the finalizer doesn't also
        # log — we already handle the error here.
        self._drained = True
        try:
            # No sends → nothing to drain. Just close.
            if self._stats.send_calls == 0:
                return
            expected_last_seq = self._stats.send_calls - 1
            self._drain_until(expected_last_seq, timeout)
        finally:
            try:
                self._sock.close()
            except Exception:
                pass
            # Release the finalizer so it doesn't warn in __del__.
            try:
                self._finalizer.detach()
            except Exception:
                pass

    def _drain_until(self, expected_seq: int, timeout_s: float) -> None:
        """Pull ``MSG_ERRQUEUE`` completions until last_seq >= expected."""
        sock = self._sock
        prev_blocking = sock.getblocking()
        sock.setblocking(False)
        poller = select.poll()
        poller.register(sock.fileno(), select.POLLERR | select.POLLIN)
        try:
            import time as _time
            t_end = _time.perf_counter() + timeout_s
            while self._stats.last_completed_seq < expected_seq:
                remaining = t_end - _time.perf_counter()
                if remaining <= 0:
                    raise MsgZerocopyCompletionTimeout(
                        f"drain timed out after {timeout_s}s: "
                        f"last_completed={self._stats.last_completed_seq} "
                        f"expected={expected_seq}"
                    )
                # Block up to 200 ms for readiness; we poll in a tight
                # loop because completions can arrive in bursts.
                poller.poll(min(200, int(remaining * 1000) or 1))
                try:
                    _, ancdata, _, _ = sock.recvmsg(
                        0, socket.CMSG_SPACE(SOCK_EXTENDED_ERR_SIZE),
                        MSG_ERRQUEUE,
                    )
                except BlockingIOError:
                    continue
                for lvl, typ, cdata in ancdata:
                    if lvl == IPPROTO_IP and typ == IP_RECVERR:
                        ee = struct.unpack_from(
                            SOCK_EXTENDED_ERR_FMT, cdata,
                        )
                        (
                            _ee_errno, ee_origin, _ee_type, ee_code,
                            _ee_pad, _ee_info, ee_data,
                        ) = ee
                        if ee_origin == SO_EE_ORIGIN_ZEROCOPY:
                            if ee_code & SO_EE_CODE_ZEROCOPY_COPIED:
                                self._stats.kernel_copied_count += 1
                            if ee_data > self._stats.last_completed_seq:
                                self._stats.last_completed_seq = ee_data
        finally:
            try:
                sock.setblocking(prev_blocking)
            except Exception:
                pass


# ---- Receiver ----


class MsgZerocopyReceiver:
    """Receive MSG_ZEROCOPY-sent bytes into a pre-mmap'd region.

    Despite the name, this is **not zero-copy on the receive side** —
    Linux has no ``MSG_ZEROCOPY`` flag for ``recv``. Flow:

      NIC → kernel skb buffer (DMA)
           → user mmap           (kernel memcpy during recv_into)

    So one memcpy is always paid on the target. Cost scales with
    network rate: ~1% CPU at 10 GbE, ~10-20% at 100 GbE, serious at
    200 GbE+. For the prototype's 1-10 GbE targets this is negligible.
    If the target-side memcpy ever starts to limit migration
    throughput, the fix is ``io_uring`` with registered buffers (NIC
    DMAs straight into user mmap, skipping the skb copy) — see
    cross-machine implementation plan §8.3.

    Named ``MsgZerocopyReceiver`` only because it receives the peer's
    MSG_ZEROCOPY-sent bytes; the symmetry mirrors ``MsgZerocopySender``
    but the zero-copy guarantee is one-sided.
    """

    def __init__(
        self,
        sock: socket.socket,
        mm: mmap.mmap,
        total_bytes: int,
        *,
        dst_offset: int = 0,
    ) -> None:
        """``dst_offset`` lets us write into a sub-region of ``mm`` — used
        by Phase 3's per-range OOB pull, where the target maps the full
        sparse ``oob_arena.bin`` once but each ``pull_oob_range`` call
        writes bytes at its own offset within that mapping.
        """
        if total_bytes < 0 or dst_offset < 0:
            raise ValueError(
                f"negative range: total_bytes={total_bytes} "
                f"dst_offset={dst_offset}"
            )
        if dst_offset + total_bytes > len(mm):
            raise ValueError(
                f"range out of bounds: dst_offset+total_bytes="
                f"{dst_offset + total_bytes} (mm_len={len(mm)})"
            )
        self._sock = sock
        self._mm = mm
        self._total = total_bytes
        self._dst_offset = dst_offset
        self._stats = ReceiverStats()

    @property
    def stats(self) -> ReceiverStats:
        return self._stats

    def recv_into_mmap(self) -> None:
        """Block until ``total_bytes`` have been received into the mmap
        starting at ``dst_offset``.

        Raises ``MsgZerocopyTruncated`` if the peer closes before we
        have all the bytes.
        """
        if self._total == 0:
            return
        view = memoryview(self._mm)
        received = 0
        end = self._dst_offset + self._total
        while received < self._total:
            cur = self._dst_offset + received
            try:
                n = self._sock.recv_into(view[cur:end])
            except (ConnectionResetError, BrokenPipeError) as exc:
                raise MsgZerocopyTruncated(
                    f"peer reset after {received}/{self._total} bytes"
                ) from exc
            if n == 0:
                raise MsgZerocopyTruncated(
                    f"peer closed after {received}/{self._total} bytes"
                )
            received += n
            self._stats.bytes_received += n
            self._stats.recv_calls += 1


__all__ = [
    "DEFAULT_CHUNK_SIZE",
    "MSG_ERRQUEUE",
    "MSG_ZEROCOPY",
    "MsgZerocopyCompletionTimeout",
    "MsgZerocopyError",
    "MsgZerocopyReceiver",
    "MsgZerocopySender",
    "MsgZerocopyTruncated",
    "ReceiverStats",
    "SO_ZEROCOPY",
    "SenderStats",
    "open_or_create_mmap",
]
