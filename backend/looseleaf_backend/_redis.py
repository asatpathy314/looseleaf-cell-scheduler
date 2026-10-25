# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""One Redis client factory for the whole backend (13·A3).

Every process reads exactly one variable — ``LOOSELEAF_REDIS_URL``
(default ``redis://localhost:6379/0``). The old 4-part form
(``LOOSELEAF_REDIS_HOST/_PORT/_DB/_PASSWORD``) was never set anywhere
in the repo and is deleted per 09-config-contract 1.3; a password,
when introduced for real, belongs in the URL or a secret store.

Socket timeouts are set here so a wedged Redis fails loudly instead of
blocking a worker thread forever (the same class of fix as the Batch 3
timeout sweep). Long-blocking commands (BLPOP etc.) pass their own
timeout and stay under ``socket_timeout``'s slack via
``socket_timeout=None`` clients — callers that need one create it with
``blocking=True``.
"""
from __future__ import annotations

import os
from typing import Any

DEFAULT_URL = "redis://localhost:6379/0"


def client_from_env(*, blocking: bool = False) -> Any:
    """Build a Redis client from ``LOOSELEAF_REDIS_URL``.

    ``blocking=True`` disables the socket timeout for clients that
    issue long-blocking commands (BLPOP/BRPOP with server-side
    timeouts); everything else gets a 10s socket timeout and a 5s
    connect timeout.
    """
    import redis

    url = os.getenv("LOOSELEAF_REDIS_URL", DEFAULT_URL)
    if blocking:
        return redis.Redis.from_url(url, socket_connect_timeout=5)
    return redis.Redis.from_url(
        url, socket_timeout=10, socket_connect_timeout=5,
    )


__all__ = ["client_from_env", "DEFAULT_URL"]
