"""Tests for ``orchestrate_evict_and_advance_clock`` — the helper that
performs /evict RPC on a victim worker, acquires the evict_lock to
serialize concurrent placements, and advances the host's clock on
success.

Scope: unit tests with a real fakeredis-backed pool but a mocked
httpx client. We assert the RPC contract (each response shape maps
to the correct return value) and side effects on Redis (clock
advanced or not, lock released).
"""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

fakeredis = pytest.importorskip("fakeredis")

from looseleaf_backend.gpu_pool import (
    GpuPoolConfig,
    RedisGpuPool,
)
from looseleaf_backend.placement import (
    orchestrate_evict_and_advance_clock,
)


@pytest.fixture
def pool() -> RedisGpuPool:
    client = fakeredis.FakeRedis()
    return RedisGpuPool(
        redis_client=client,
        config=GpuPoolConfig(host_id="host_a"),
    )


def _seed_victim(
    pool: RedisGpuPool,
    sid: str,
    anchor: int,
    loaded: list[tuple[int, int]],
    worker_url: str = "http://victim-worker:9000",
) -> None:
    """Seed L1 state for a victim session so compute_L + worker URL
    lookup succeed."""
    pool.set_anchor("host_a", sid, anchor)
    pool.set_loaded_sids(sid, loaded)
    # The worker URL is read via pool.get_session_worker_url which
    # looks at session_worker_url_key or falls back to container_port.
    prefix = pool._config.prefix
    pool._redis.set(
        f"{prefix}:session:{sid}:worker_url", worker_url,
    )


def _mock_httpx_response(json_data: dict, status_code: int = 200):
    """Build a mock httpx response."""
    mock_response = MagicMock()
    mock_response.status_code = status_code
    mock_response.json = MagicMock(return_value=json_data)
    return mock_response


def _patch_httpx_post(response):
    """Patch httpx.AsyncClient to return the given response from .post."""
    mock_client = MagicMock()
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)
    mock_client.post = AsyncMock(return_value=response)
    return patch(
        "httpx.AsyncClient",
        return_value=mock_client,
    )


# ---------------------------------------------------------------------------


class TestOrchestrateEvict:

    @pytest.mark.asyncio
    async def test_success_advances_clock_and_returns_true(
        self, pool: RedisGpuPool,
    ) -> None:
        _seed_victim(pool, "victim_a", anchor=100, loaded=[(1, 5000)])
        # L = 100 + 5000 = 5100
        # clock starts at 0
        assert pool.get_clock("host_a") == 0

        response = _mock_httpx_response({"ok": True})
        with _patch_httpx_post(response):
            result = await orchestrate_evict_and_advance_clock(
                pool, "host_a", "victim_a",
            )

        assert result is True
        # Clock advanced to L[victim] = 5100
        assert pool.get_clock("host_a") == 5100
        # Lock was released
        assert pool.acquire_evict_lock("victim_a") is not None

    @pytest.mark.asyncio
    async def test_busy_response_returns_false_clock_unchanged(
        self, pool: RedisGpuPool,
    ) -> None:
        _seed_victim(pool, "victim_a", anchor=100, loaded=[(1, 5000)])

        response = _mock_httpx_response({"ok": False, "busy": True})
        with _patch_httpx_post(response):
            result = await orchestrate_evict_and_advance_clock(
                pool, "host_a", "victim_a",
            )

        assert result is False
        assert pool.get_clock("host_a") == 0  # unchanged
        # Lock released so caller can retry with another victim
        assert pool.acquire_evict_lock("victim_a") is not None

    @pytest.mark.asyncio
    async def test_deferred_response_returns_false(
        self, pool: RedisGpuPool,
    ) -> None:
        _seed_victim(pool, "victim_a", anchor=100, loaded=[(1, 5000)])

        response = _mock_httpx_response({"ok": False, "deferred": True})
        with _patch_httpx_post(response):
            result = await orchestrate_evict_and_advance_clock(
                pool, "host_a", "victim_a",
            )

        assert result is False
        assert pool.get_clock("host_a") == 0

    @pytest.mark.asyncio
    async def test_http_error_returns_false(
        self, pool: RedisGpuPool,
    ) -> None:
        _seed_victim(pool, "victim_a", anchor=100, loaded=[(1, 5000)])

        response = _mock_httpx_response({}, status_code=500)
        with _patch_httpx_post(response):
            result = await orchestrate_evict_and_advance_clock(
                pool, "host_a", "victim_a",
            )

        assert result is False
        assert pool.get_clock("host_a") == 0

    @pytest.mark.asyncio
    async def test_lock_contention_returns_false_immediately(
        self, pool: RedisGpuPool,
    ) -> None:
        """Another placement is already evicting → SETNX fails → return
        False without issuing the RPC."""
        _seed_victim(pool, "victim_a", anchor=100, loaded=[(1, 5000)])
        # Manually acquire the lock first.
        existing_token = pool.acquire_evict_lock("victim_a")
        assert existing_token is not None

        # Now orchestrate_evict tries — should fail immediately,
        # never even building an httpx client.
        with patch("httpx.AsyncClient") as mock_client_class:
            result = await orchestrate_evict_and_advance_clock(
                pool, "host_a", "victim_a",
            )
            # httpx should never be called when lock fails
            mock_client_class.assert_not_called()

        assert result is False
        # Original lock holder still has the lock
        assert pool.release_evict_lock(
            "victim_a", existing_token,
        ) is True

    @pytest.mark.asyncio
    async def test_no_L_returns_false(
        self, pool: RedisGpuPool,
    ) -> None:
        """If victim has no L state (already torn down), return False
        without trying to RPC."""
        # No _seed_victim call — victim has no anchor, no loaded_sids.
        with patch("httpx.AsyncClient") as mock_client_class:
            result = await orchestrate_evict_and_advance_clock(
                pool, "host_a", "nonexistent",
            )
            mock_client_class.assert_not_called()

        assert result is False

    @pytest.mark.asyncio
    async def test_no_worker_url_returns_false(
        self, pool: RedisGpuPool,
    ) -> None:
        """L state exists but worker_url has been cleared (mid-shutdown)
        → return False without issuing an RPC to a stale URL."""
        # Seed L but skip the worker_url SET
        pool.set_anchor("host_a", "victim_a", 100)
        pool.set_loaded_sids("victim_a", [(1, 5000)])

        with patch("httpx.AsyncClient") as mock_client_class:
            result = await orchestrate_evict_and_advance_clock(
                pool, "host_a", "victim_a",
            )
            mock_client_class.assert_not_called()

        assert result is False

    @pytest.mark.asyncio
    async def test_lock_released_on_exception(
        self, pool: RedisGpuPool,
    ) -> None:
        """If something raises mid-flight, the evict_lock is still
        released (finally block)."""
        _seed_victim(pool, "victim_a", anchor=100, loaded=[(1, 5000)])

        # Make httpx raise.
        mock_client = MagicMock()
        mock_client.__aenter__ = AsyncMock(side_effect=RuntimeError("boom"))
        mock_client.__aexit__ = AsyncMock(return_value=None)
        with patch("httpx.AsyncClient", return_value=mock_client):
            result = await orchestrate_evict_and_advance_clock(
                pool, "host_a", "victim_a",
            )

        assert result is False
        # Lock released despite exception
        assert pool.acquire_evict_lock("victim_a") is not None

    @pytest.mark.asyncio
    async def test_clock_advance_failure_still_returns_true(
        self, pool: RedisGpuPool,
    ) -> None:
        """If /evict succeeded but advance_clock fails (Redis hiccup),
        the eviction did happen — return True. Stale clock is a soft
        issue that the next evict resolves."""
        _seed_victim(pool, "victim_a", anchor=100, loaded=[(1, 5000)])

        # Mock pool.advance_clock to raise.
        with patch.object(
            pool, "advance_clock",
            side_effect=RuntimeError("redis-hiccup"),
        ):
            response = _mock_httpx_response({"ok": True})
            with _patch_httpx_post(response):
                result = await orchestrate_evict_and_advance_clock(
                    pool, "host_a", "victim_a",
                )

        assert result is True  # eviction did happen

    @pytest.mark.asyncio
    async def test_success_deletes_warm_worker(
        self, pool: RedisGpuPool,
    ) -> None:
        """Phase 4: warm_worker keys are persistent. A successful evict
        must delete the victim's warm_worker key, otherwise stale routing
        would point at a now-dead worker."""
        _seed_victim(pool, "victim_a", anchor=100, loaded=[(1, 5000)])
        pool.set_warm_worker(
            "victim_a",
            worker_url="http://victim-worker:9000",
            device_ids="0",
            port=9000,
        )
        assert pool.get_warm_worker("victim_a") is not None

        response = _mock_httpx_response({"ok": True})
        with _patch_httpx_post(response):
            result = await orchestrate_evict_and_advance_clock(
                pool, "host_a", "victim_a",
            )

        assert result is True
        assert pool.get_warm_worker("victim_a") is None

    @pytest.mark.asyncio
    async def test_delete_warm_worker_failure_still_returns_true(
        self, pool: RedisGpuPool,
    ) -> None:
        """If delete_warm_worker raises (redis hiccup), eviction is still
        considered successful — the worker did /evict. Stale key is a
        soft issue (next /spawn for the sid overwrites it)."""
        _seed_victim(pool, "victim_a", anchor=100, loaded=[(1, 5000)])

        with patch.object(
            pool, "delete_warm_worker",
            side_effect=RuntimeError("redis-hiccup"),
        ):
            response = _mock_httpx_response({"ok": True})
            with _patch_httpx_post(response):
                result = await orchestrate_evict_and_advance_clock(
                    pool, "host_a", "victim_a",
                )

        assert result is True

    @pytest.mark.asyncio
    async def test_busy_response_does_not_delete_warm_worker(
        self, pool: RedisGpuPool,
    ) -> None:
        """If /evict was rejected (busy/deferred), the worker is still
        alive — must NOT delete warm_worker."""
        _seed_victim(pool, "victim_a", anchor=100, loaded=[(1, 5000)])
        pool.set_warm_worker(
            "victim_a",
            worker_url="http://victim-worker:9000",
            device_ids="0",
            port=9000,
        )

        response = _mock_httpx_response({"ok": False, "busy": True})
        with _patch_httpx_post(response):
            result = await orchestrate_evict_and_advance_clock(
                pool, "host_a", "victim_a",
            )

        assert result is False
        assert pool.get_warm_worker("victim_a") is not None
