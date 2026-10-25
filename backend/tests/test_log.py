# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""Tests for the structured tree-form _log.py module."""
from __future__ import annotations

import io
import sys
import time
from unittest.mock import patch

import pytest


def _capture(level: int) -> tuple[list[str], object]:
    """Run a fixed sequence of dlog calls under the given verbosity
    level and return the captured lines + the level we set.

    Forces the per-plane fds back to ``None`` (legacy fallback) so
    output goes through ``sys.__stdout__`` regardless of whether
    ``LOOSELEAF_LOG_DIR`` is set in the test environment.
    """
    from looseleaf_backend import _log
    _log.set_level(level)
    _log.cell_start()
    buf = io.StringIO()
    # Patch __stdout__ so dlog writes to our buffer.
    with patch.object(sys, "__stdout__", buf), \
         patch.object(_log, "_DATA_FD", None), \
         patch.object(_log, "_CTRL_FD", None):
        _log.dlog(0, 0, "CELL", "start sid=s_x cell=A")
        _log.dlog(1, 1, "UNIT", "uid=1 backend=ray blob=10MB")
        _log.dlog(2, 2, "UNPICKLE-DETAIL", "gc=(1,2,3) minflt=100")
        _log.dlog_phase_end(0, 0, "CELL", "status=ok")
    return buf.getvalue().splitlines(), level


class TestDlog:
    def test_l0_only_emits_level_zero(self) -> None:
        lines, _ = _capture(0)
        # L0 admits dlog calls with level=0 only.
        joined = "\n".join(lines)
        assert "[CELL]" in joined
        assert "start sid=s_x" in joined
        assert "end status=ok" in joined
        # L1 / L2 should be filtered out.
        assert "[UNIT]" not in joined
        assert "[UNPICKLE-DETAIL]" not in joined
        # Two emitted lines total.
        assert len(lines) == 2, lines

    def test_l1_admits_through_level_one(self) -> None:
        lines, _ = _capture(1)
        joined = "\n".join(lines)
        assert "[CELL]" in joined
        assert "[UNIT]" in joined
        assert "[UNPICKLE-DETAIL]" not in joined
        assert len(lines) == 3, lines

    def test_l2_admits_everything(self) -> None:
        lines, _ = _capture(2)
        joined = "\n".join(lines)
        assert "[CELL]" in joined
        assert "[UNIT]" in joined
        assert "[UNPICKLE-DETAIL]" in joined
        assert len(lines) == 4, lines

    def test_indent_two_spaces_per_depth(self) -> None:
        lines, _ = _capture(2)
        # Lines look like:
        #     [pid=N t+Xms]   <indent>[TAG] msg
        # The first ``]`` closes the prefix bracket; everything after
        # that until the next ``[`` is column-padding + per-depth
        # indent. Subtract the constant column-padding to get the
        # logical indent.
        def indent_chars_of(line: str) -> int:
            prefix_close = line.index("]") + 1  # past prefix's closing ]
            tag_open = line.index("[", prefix_close)
            return tag_open - prefix_close
        # The prefix column is padded to a fixed width so the tag
        # column lines up; depth-0 lines hit that constant.
        base = indent_chars_of(lines[0])
        assert indent_chars_of(lines[1]) == base + 2
        assert indent_chars_of(lines[2]) == base + 4

    def test_relative_timestamp_increases(self) -> None:
        from looseleaf_backend import _log
        _log.set_level(0)
        _log.cell_start()
        t1 = _log._ts_inner()
        time.sleep(0.05)
        t2 = _log._ts_inner()
        # Both formatted; t2 should reflect at least 40ms more.
        def parse_ms(s: str) -> int:
            inner = s.strip()
            assert inner.startswith("t+"), inner
            inner = inner[2:]
            if inner.endswith("ms"):
                return int(inner[:-2])
            if inner.endswith("s"):
                return int(float(inner[:-1]) * 1000)
            return 0
        m1, m2 = parse_ms(t1), parse_ms(t2)
        assert m2 - m1 >= 40, (t1, t2)

    def test_set_level_clamps(self) -> None:
        from looseleaf_backend import _log
        _log.set_level(-5)
        assert _log.LEVEL == 0
        _log.set_level(99)
        assert _log.LEVEL == 2
        _log.set_level(0)  # reset

    def test_t0_visible_across_threads(self) -> None:
        """Regression: cell_start() set in one thread must be visible
        to dlog calls from a different thread (asyncio.to_thread,
        background pin / save threads). Previous threading.local
        implementation showed ``[t+?]`` in those threads."""
        import threading as _t
        from looseleaf_backend import _log
        _log.cell_start()
        result = {}

        def _worker():
            result["ts"] = _log._ts_inner()

        th = _t.Thread(target=_worker)
        th.start()
        th.join()
        assert "t+?" not in result["ts"], (
            f"cell_start() not visible cross-thread: {result['ts']!r}"
        )

    def test_t0_initialized_at_import_time(self) -> None:
        """Regression: events that fire BEFORE the first cell_start()
        (zygote container startup: BASE-CUDA-DEBUG, SPAWN, FORK,
        WORKER lifecycle) should NOT show ``[t+?]``. The previous
        implementation initialized _t0 to None and only set it on
        cell_start(), so all pre-cell zygote events were timestamped
        as unknown. Module-import-time init fixes that."""
        from looseleaf_backend import _log
        # Don't call cell_start(); just check the timestamp.
        ts = _log._ts_inner()
        assert "t+?" not in ts, (
            f"_t0 not initialized at import time: {ts!r}"
        )

    def test_reset_after_fork_callback_runs(self) -> None:
        """The ``_reset_after_fork`` callback should reset ``_t0`` to
        the current perf_counter, so a forked child process gets
        timestamps anchored to fork time (not the parent zygote's
        startup time, which could be hours ago for a long-running
        zygote)."""
        from looseleaf_backend import _log
        import time as _t
        _log.cell_start()
        old_t0 = _log._t0
        _t.sleep(0.05)
        _log._reset_after_fork()
        new_t0 = _log._t0
        assert new_t0 > old_t0, (
            f"_reset_after_fork did not advance _t0: {old_t0} → {new_t0}"
        )
        assert (new_t0 - old_t0) >= 0.04, (
            f"_t0 advance too small: {new_t0 - old_t0:.3f}s"
        )
