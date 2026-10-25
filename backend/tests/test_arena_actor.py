# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""Tests for ``arena_actor._ArenaOwnerActor``.

Phase 5 collapsed the actor's surface: the legacy ``prepare_send`` /
``pull_from`` whole-arena transport and the Phase 3 per-range OOB
transport are gone, along with their on-disk file conventions
(``PART_ORDER`` / ``RELEASE_PARTS``). What's left here is the
``release`` housekeeping; the pool transport (``pool_pull_regions``,
``pool_prepare_send_regions``, ``pull_unit_blobs``) is covered in
``arena_pool/test_cross_host_pool.py``.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from looseleaf_backend.arena_actor import _ArenaOwnerActor


@pytest.fixture()
def host_dirs(tmp_path: Path) -> dict[str, Path]:
    host_a = tmp_path / "host_a"
    host_b = tmp_path / "host_b"
    host_a.mkdir()
    host_b.mkdir()
    return {"host_a": host_a, "host_b": host_b}


class TestRelease:
    """Phase 5: ``release()`` frees pool regions and rmdirs empty
    session dirs. The legacy per-session ``arena.bin`` / OOB files /
    JSON layouts are gone, so the old "remove all parts" assertions
    no longer apply — Phase 5 release just returns ``{ok, sid}``."""

    def test_release_idempotent_on_unknown_sid(
        self,
        host_dirs: dict[str, Path],
    ) -> None:
        actor = _ArenaOwnerActor(
            host_id="host_a",
            fqdn="127.0.0.1",
            arena_base_dir=str(host_dirs["host_a"]),
            session_base_dir=str(host_dirs["host_a"]),
        )
        result = actor.release("no-such-sid")
        assert result == {"ok": True, "sid": "no-such-sid"}


