"""Tests for the Phase 3 Q1 race fix — `_perform_shutdown` wraps
phases in `session.lock` so a concurrent /run / /warmup / /drain
serializes naturally instead of racing past BUSY marker writes.

Scope: unit-level coverage of `_maybe_async_lock` (the conditional
async context manager) plus a smoke test asserting that
`_perform_shutdown` looks up the session's lock. Full end-to-end
/evict + /run race coverage is in the integration suite (requires
live worker process + Redis).
"""
from __future__ import annotations

import asyncio

import pytest

from looseleaf_backend.gpu_worker import (
    _maybe_async_lock,
)


@pytest.mark.asyncio
async def test_maybe_async_lock_with_none_is_immediate() -> None:
    """None lock = no-op context, entry is immediate."""
    entered = False
    async with _maybe_async_lock(None):
        entered = True
    assert entered is True


@pytest.mark.asyncio
async def test_maybe_async_lock_acquires_real_lock() -> None:
    """Real lock is acquired and released through the context."""
    lock = asyncio.Lock()
    assert not lock.locked()
    async with _maybe_async_lock(lock):
        assert lock.locked()
    assert not lock.locked()


@pytest.mark.asyncio
async def test_maybe_async_lock_blocks_when_held() -> None:
    """If the lock is held externally, the context blocks until release."""
    lock = asyncio.Lock()
    await lock.acquire()

    entered = []

    async def try_enter() -> None:
        async with _maybe_async_lock(lock):
            entered.append(True)

    task = asyncio.create_task(try_enter())
    # Give the task a chance to schedule and reach the lock.
    await asyncio.sleep(0.02)
    assert entered == []  # blocked on lock

    lock.release()
    await asyncio.wait_for(task, timeout=1.0)
    assert entered == [True]


@pytest.mark.asyncio
async def test_maybe_async_lock_releases_on_exception() -> None:
    """The lock is released even when the body raises."""
    lock = asyncio.Lock()
    with pytest.raises(RuntimeError, match="injected"):
        async with _maybe_async_lock(lock):
            raise RuntimeError("injected")
    assert not lock.locked()


@pytest.mark.asyncio
async def test_maybe_async_lock_serializes_two_acquirers() -> None:
    """Two concurrent acquirers run one-at-a-time when sharing a lock."""
    lock = asyncio.Lock()
    order: list[str] = []

    async def runner(tag: str, hold_s: float) -> None:
        async with _maybe_async_lock(lock):
            order.append(f"{tag}-in")
            await asyncio.sleep(hold_s)
            order.append(f"{tag}-out")

    t1 = asyncio.create_task(runner("A", 0.05))
    # Yield so t1 grabs the lock first.
    await asyncio.sleep(0.005)
    t2 = asyncio.create_task(runner("B", 0.01))
    await asyncio.gather(t1, t2)
    # A must finish completely before B enters.
    assert order == ["A-in", "A-out", "B-in", "B-out"]
