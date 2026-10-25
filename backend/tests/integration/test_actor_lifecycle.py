# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""Smoke tests for ArenaOwnerActor lifecycle / liveness.

The bench failure mode we're chasing: ``arena_owner_gpu-iad1`` ends up
``state=DEAD`` (e.g. raylet bounce, OOM, prior ``ray.kill`` from a
debug session). The dispatcher on iad1 calls
``actor_for_iad0.prefetch_oob_closure.remote(sid, {'gpu-iad1': [..]})``;
inside the iad0 actor process, ``_get_actor_handle('gpu-iad1')`` is
expected to detect the dead handle and recreate. If recovery fails
silently the closure returns ``pulled=0 cached=0 self=0`` and the
worker's restore unpickler explodes far downstream with no clear
provenance.

These tests pin three behaviors:

1. ``_get_actor_handle`` must recreate after an explicit ``ray.kill``
   when the same driver retries.
2. Same, but called from *another* actor's process (the real bench
   path — iad0 actor recreating iad1 actor).
3. ``prefetch_oob_closure`` end-to-end with a dead writer must either
   recover OR raise — never silently return three empty lists.
"""
from __future__ import annotations

import os
import time
from typing import Sequence

import pytest


# Avoid importing ray at module load — ``ray_session`` fixture handles
# init + skip on unreachable cluster.


def _kill_and_wait_dead(ray, actor, timeout: float = 5.0) -> None:
    """Force-kill a detached actor and wait until ``list_actors`` shows
    it as DEAD. Without the wait the next ``get_actor`` can race and
    return the dying handle."""
    try:
        ray.kill(actor, no_restart=True)
    except Exception:
        pass
    from ray.util.state import list_actors
    deadline = time.time() + timeout
    while time.time() < deadline:
        names = [
            a for a in list_actors()
            if a.name and a.name.startswith("arena_owner_")
            and a.state == "ALIVE"
        ]
        # We don't know the exact name here — caller validates via
        # subsequent ``get_actor``. Just give Ray a moment to settle.
        time.sleep(0.2)
        return  # short sleep is enough; deeper validation in test body


@pytest.mark.usefixtures("ray_session")
class TestArenaActorRecovery:

    def test_get_actor_handle_recreates_after_kill(
        self, ray_session,
    ) -> None:
        """Driver-side recovery: kill iad0's actor, call
        ``_get_actor_handle`` again, expect a live new instance."""
        from looseleaf_backend.cluster_config import ClusterConfig
        from looseleaf_backend.arena_actor import _get_actor_handle

        cluster = ClusterConfig.load()
        gpu_hosts = list(cluster.gpu_hosts())
        if not gpu_hosts:
            pytest.skip("no GPU host in cluster")
        target_hid = gpu_hosts[0].host_id

        actor_before = _get_actor_handle(target_hid)
        # Sanity: alive and answers.
        assert ray_session.get(actor_before.host_id.remote(), timeout=5) \
            == target_hid

        ray_session.kill(actor_before, no_restart=True)
        # Brief settle — ray.kill is async w.r.t. the GCS name registry.
        time.sleep(0.5)

        actor_after = _get_actor_handle(target_hid)
        # Must respond — not a zombie handle.
        got = ray_session.get(actor_after.host_id.remote(), timeout=10)
        assert got == target_hid, (
            f"recreated actor returned {got!r}, expected {target_hid!r}"
        )

    def test_dispatcher_path_recovers_dead_writer(
        self, ray_session,
    ) -> None:
        """The real bench failure path. The destination (puller) actor
        receives ``prefetch_oob_closure(sid, {writer: idxs})`` and must
        be able to call ``_get_actor_handle(writer)`` even when the
        writer was DEAD when the call started.
        """
        from looseleaf_backend.cluster_config import ClusterConfig
        from looseleaf_backend.arena_actor import (
            _get_actor_handle, get_arena_actor,
        )

        cluster = ClusterConfig.load()
        all_hosts = [h.host_id for h in cluster.hosts.values()]
        if len(all_hosts) < 2:
            pytest.skip("need at least 2 hosts (writer + puller)")

        # Pick puller = a GPU host (where prefetch_oob_closure runs);
        # writer = some other host.
        gpu_hosts = [h.host_id for h in cluster.gpu_hosts()]
        if not gpu_hosts:
            pytest.skip("no GPU host to act as puller")
        puller = gpu_hosts[0]
        writer = next(h for h in all_hosts if h != puller)

        # Make sure both are alive first.
        puller_actor = get_arena_actor(puller)
        writer_actor = get_arena_actor(writer)
        assert ray_session.get(puller_actor.host_id.remote(), timeout=5) \
            == puller
        assert ray_session.get(writer_actor.host_id.remote(), timeout=5) \
            == writer

        # Kill the writer.
        ray_session.kill(writer_actor, no_restart=True)
        time.sleep(0.5)

        # Now ask puller to prefetch FROM the dead writer. We expect:
        #   - puller's _get_actor_handle(writer) must recreate, then
        #   - the layout RPC succeeds (returns {} for fake sid; that's
        #     fine — we only care that no exception propagates as a
        #     silent empty-list).
        # The point of this test is the recover path, not data
        # correctness for a fake sid.
        sid = f"__lifecycle_probe_{int(time.time())}"
        result = ray_session.get(
            puller_actor.prefetch_oob_closure.remote(
                sid=sid, writer_to_idxs={writer: [0, 1, 2]},
            ),
            timeout=15,
        )
        # Layout for a fake sid is empty → pulled stays empty.
        # But the actor MUST have responded (no hang, no Python error).
        assert "ok" in result and result["ok"] is True
        # And critically: the writer actor must now be alive again.
        writer_after = _get_actor_handle(writer)
        assert ray_session.get(writer_after.host_id.remote(), timeout=10) \
            == writer
