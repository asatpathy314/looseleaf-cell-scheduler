# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""Unit tests for msg_zerocopy.py.

Tests run via ``socketpair`` + anonymous ``mmap.mmap(-1, ...)`` so they
exercise transport correctness without requiring real hugetlbfs or two
hosts. Kernel capability is gated via ``requires_msg_zerocopy`` —
skipped on < 4.14 or when ``setsockopt(SO_ZEROCOPY)`` is rejected.
"""
from __future__ import annotations

import mmap
import socket
import threading
from typing import Iterator

import pytest

from looseleaf_backend.msg_zerocopy import (
    DEFAULT_CHUNK_SIZE,
    MsgZerocopyCompletionTimeout,
    MsgZerocopyError,
    MsgZerocopyReceiver,
    MsgZerocopySender,
    MsgZerocopyTruncated,
    open_or_create_mmap,
)


def _msg_zerocopy_available() -> bool:
    """Probe whether this kernel supports SO_ZEROCOPY on TCP."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    except OSError:
        return False
    try:
        # SO_ZEROCOPY sockopt = 60 on Linux 4.14+.
        s.setsockopt(socket.SOL_SOCKET, 60, 1)
        return True
    except OSError:
        return False
    finally:
        s.close()


requires_msg_zerocopy = pytest.mark.skipif(
    not _msg_zerocopy_available(),
    reason="SO_ZEROCOPY not supported (needs Linux 4.14+ TCP)",
)


@pytest.fixture()
def tcp_pair() -> Iterator[tuple[socket.socket, socket.socket]]:
    """Connected TCP socket pair on 127.0.0.1.

    Can't use ``socket.socketpair`` because that gives AF_UNIX sockets
    which don't support SO_ZEROCOPY. Accept/connect on localhost.
    """
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]

    client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    client.setblocking(False)
    try:
        client.connect(("127.0.0.1", port))
    except BlockingIOError:
        pass
    client.setblocking(True)

    server, _ = listener.accept()
    listener.close()

    yield client, server

    for s in (client, server):
        try:
            s.close()
        except Exception:
            pass


def _anon_mmap(size: int) -> mmap.mmap:
    return mmap.mmap(-1, size, mmap.MAP_SHARED | mmap.MAP_ANONYMOUS,
                     mmap.PROT_READ | mmap.PROT_WRITE)


def _fill_pattern(mm: mmap.mmap, seed: int = 0) -> None:
    """Fill with tile 0..255, starting at offset = seed."""
    tile = bytes(range(256)) * ((4 * 1024 * 1024) // 256)
    tile_len = len(tile)
    off = 0
    size = len(mm)
    while off < size:
        end = min(off + tile_len, size)
        mm[off:end] = tile[: end - off]
        off = end


class TestRoundTrip:
    @requires_msg_zerocopy
    def test_small_roundtrip_1mib(
        self,
        tcp_pair: tuple[socket.socket, socket.socket],
    ) -> None:
        client, server = tcp_pair
        size = 1024 * 1024
        src = _anon_mmap(size)
        dst = _anon_mmap(size)
        _fill_pattern(src)

        def _recv() -> None:
            MsgZerocopyReceiver(server, dst, total_bytes=size).recv_into_mmap()

        t = threading.Thread(target=_recv, daemon=True)
        t.start()

        with MsgZerocopySender(client) as sender:
            sender.send_mmap(src, 0, size)
            sender.drain_and_close(timeout=10.0)

        t.join(timeout=10.0)
        assert not t.is_alive()
        assert bytes(dst) == bytes(src)

    @requires_msg_zerocopy
    def test_medium_roundtrip_64mib(
        self,
        tcp_pair: tuple[socket.socket, socket.socket],
    ) -> None:
        """64 MiB chunked transfer via loopback.

        We do NOT assert ``kernel_copied_count == 0`` here because on
        loopback, the Linux kernel may opportunistically fall back to
        memcpy (the pinning cost isn't worth it over a same-machine
        socket). The Phase 0 spike (10.0.0.1/2, real 25 GbE)
        validated ``kernel_copied_count == 0`` on real NICs. Unit test
        just verifies byte correctness + drain completion.
        """
        client, server = tcp_pair
        size = 64 * 1024 * 1024
        src = _anon_mmap(size)
        dst = _anon_mmap(size)
        _fill_pattern(src)

        def _recv() -> None:
            MsgZerocopyReceiver(server, dst, total_bytes=size).recv_into_mmap()

        t = threading.Thread(target=_recv, daemon=True)
        t.start()

        with MsgZerocopySender(client, chunk_size=DEFAULT_CHUNK_SIZE) as sender:
            sender.send_mmap(src, 0, size)
            sender.drain_and_close(timeout=30.0)
            assert sender.stats.bytes_sent == size
            assert sender.stats.last_completed_seq == sender.stats.send_calls - 1

        t.join(timeout=30.0)
        assert not t.is_alive()
        assert bytes(dst) == bytes(src)

    @requires_msg_zerocopy
    def test_partial_range(
        self,
        tcp_pair: tuple[socket.socket, socket.socket],
    ) -> None:
        """Send a slice of a larger mmap, verify only that slice moves."""
        client, server = tcp_pair
        size = 4 * 1024 * 1024
        src = _anon_mmap(size)
        _fill_pattern(src)
        # Receiver only expects a 1 MiB slice.
        slice_size = 1024 * 1024
        dst = _anon_mmap(slice_size)

        def _recv() -> None:
            MsgZerocopyReceiver(
                server, dst, total_bytes=slice_size,
            ).recv_into_mmap()

        t = threading.Thread(target=_recv, daemon=True)
        t.start()

        with MsgZerocopySender(client) as sender:
            sender.send_mmap(src, 1024 * 1024, slice_size)
            sender.drain_and_close(timeout=10.0)

        t.join(timeout=10.0)
        assert not t.is_alive()
        assert bytes(dst) == bytes(src[1024 * 1024: 2 * 1024 * 1024])


class TestFailureModes:
    @requires_msg_zerocopy
    def test_peer_closed_early_raises_truncated(
        self,
        tcp_pair: tuple[socket.socket, socket.socket],
    ) -> None:
        client, server = tcp_pair
        size = 4 * 1024 * 1024
        dst = _anon_mmap(size)

        # Sender closes without sending anything; receiver gets EOF.
        client.close()
        with pytest.raises(MsgZerocopyTruncated):
            MsgZerocopyReceiver(server, dst, total_bytes=size).recv_into_mmap()

    @requires_msg_zerocopy
    def test_zero_bytes_no_drain_needed(
        self,
        tcp_pair: tuple[socket.socket, socket.socket],
    ) -> None:
        """Zero-length transfer: sender has no sends, no drain needed."""
        client, _server = tcp_pair
        with MsgZerocopySender(client) as sender:
            # No send_mmap call.
            sender.drain_and_close(timeout=1.0)
        assert sender.stats.bytes_sent == 0
        assert sender.stats.send_calls == 0

    def test_setsockopt_rejected_raises(self) -> None:
        """Non-TCP socket rejects SO_ZEROCOPY → informative error."""
        # AF_UNIX doesn't support SO_ZEROCOPY.
        left, right = socket.socketpair(socket.AF_UNIX)
        try:
            with pytest.raises(MsgZerocopyError, match="SO_ZEROCOPY"):
                MsgZerocopySender(left)
        finally:
            left.close()
            right.close()

    @requires_msg_zerocopy
    def test_send_out_of_range_raises(
        self,
        tcp_pair: tuple[socket.socket, socket.socket],
    ) -> None:
        client, _server = tcp_pair
        src = _anon_mmap(4096)
        with MsgZerocopySender(client) as sender:
            with pytest.raises(ValueError, match="out of bounds"):
                sender.send_mmap(src, offset=0, nbytes=8192)
            sender.drain_and_close(timeout=1.0)


class TestOpenOrCreateMmap:
    def test_creates_new_file_with_size(
        self,
        tmp_path,
    ) -> None:
        path = tmp_path / "a.bin"
        mm = open_or_create_mmap(str(path), 4096)
        try:
            assert len(mm) == 4096
            assert path.stat().st_size == 4096
            mm[0:4] = b"test"
        finally:
            mm.close()

    def test_truncates_existing_file(self, tmp_path) -> None:
        path = tmp_path / "b.bin"
        path.write_bytes(b"\x00" * 1024)
        mm = open_or_create_mmap(str(path), 2048)
        try:
            assert len(mm) == 2048
        finally:
            mm.close()


class TestStats:
    @requires_msg_zerocopy
    def test_stats_track_send_calls_and_bytes(
        self,
        tcp_pair: tuple[socket.socket, socket.socket],
    ) -> None:
        client, server = tcp_pair
        size = 8 * 1024 * 1024
        src = _anon_mmap(size)
        dst = _anon_mmap(size)
        _fill_pattern(src)

        def _recv() -> None:
            MsgZerocopyReceiver(server, dst, total_bytes=size).recv_into_mmap()

        t = threading.Thread(target=_recv, daemon=True)
        t.start()

        chunk = 2 * 1024 * 1024
        with MsgZerocopySender(client, chunk_size=chunk) as sender:
            sender.send_mmap(src, 0, size)
            sender.drain_and_close(timeout=10.0)
            assert sender.stats.bytes_sent == size
            # send_mmap may short-write and retry; at minimum we got
            # size/chunk calls, possibly more.
            assert sender.stats.send_calls >= size // chunk
            assert sender.stats.last_completed_seq == sender.stats.send_calls - 1

        t.join(timeout=10.0)
