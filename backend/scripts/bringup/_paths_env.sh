# shellcheck shell=bash
# Single source of truth for shared host-level path env.
#
# Sourced by start_host.sh AND every role script
# (start_server_services.sh, start_raylet.sh, start_zygote.sh,
# start_cpu_agent.sh) so that:
#
#   - When called from start_host.sh, the export happens once at the
#     top and every child script inherits the same value via its
#     environment.
#   - When a role script is hand-run standalone (the documented
#     debug path), it gets the same defaults — nothing diverges.
#
# Idempotent: ``:`` + parameter expansion ``${VAR:=default}`` only
# assigns when VAR is unset/empty, so re-sourcing in a sub-shell that
# already has these set is a no-op.
#
# WHY THIS EXISTS:
# Before, each role script had its own ``HUGEPAGE_MOUNT="${HUGEPAGE_MOUNT:-/mnt/hugepages}"``
# block. The old start_backend.sh additionally used a *local* variable name
# ``CHECKPOINT_ARENA_DIR`` (no MARIMO_ prefix) and never ``export``ed
# the canonical name. Result: the head raylet on the server host
# inherited an empty LOOSELEAF_CHECKPOINT_ARENA_DIR, so its lazy-created
# ArenaOwnerActor fell back to ``/dev/shm/looseleaf_ckpt`` while every
# other host's actor used hugetlbfs. Cross-host OOB pulls then asked
# the server-host actor for byte ranges in a directory that didn't
# exist, got an empty layout, and the GPU side raised
# ``UnpicklingError: pickle stream refers to out-of-band data but no
# *buffers* argument was given``. Centralising the env here removes
# that whole class of bug.

: "${HUGEPAGE_MOUNT:=/mnt/hugepages}"
: "${LOOSELEAF_CHECKPOINT_ARENA_DIR:=${HUGEPAGE_MOUNT}/looseleaf_ckpt}"
: "${LOOSELEAF_CHECKPOINT_SESSION_DIR:=/dev/shm/looseleaf_ckpt}"

# Arena pool (ARENA_POOL_DESIGN.md). Every per-host ArenaOwnerActor
# mmaps a single hugetlbfs file at LOOSELEAF_ARENA_POOL_PATH of
# LOOSELEAF_ARENA_POOL_SIZE_GIB GiB and exposes byte-level slice
# allocation via the pool_* RPCs. ARENA_POOL_DESIGN Phase 5 made the
# pool mandatory; the flag-off legacy per-session arena.bin path is
# gone. ``start_host.sh`` translates ``arena_pool`` from host.json
# into these env vars.
: "${LOOSELEAF_ARENA_POOL_PATH:=${HUGEPAGE_MOUNT}/global_pool.bin}"
: "${LOOSELEAF_ARENA_POOL_SIZE_GIB:=64}"

# Verbosity for looseleaf_backend._log.dlog.
# 0 = phase boundaries only (default; cells/restore/save/error)
# 1 = + per-unit / per-import / per-arena-phase summaries
# 2 = + sub-step internals (find-class-slow, gc counters, per-device DMA)
#
# Read once at process import time, so MUST be set BEFORE the
# zygote / looseleaf-server / cpu-agent processes start. Setting it on
# the bench command line (``LOOSELEAF_LOG_DEBUG=1 python3 run_browser_bench.py``)
# does NOT propagate — the bench is a Playwright driver that talks
# HTTP to already-running workers; their env is fixed at startup.
# Restart the host to pick up a level change.
: "${LOOSELEAF_LOG_DEBUG:=0}"

export HUGEPAGE_MOUNT
export LOOSELEAF_CHECKPOINT_ARENA_DIR
export LOOSELEAF_CHECKPOINT_SESSION_DIR
export LOOSELEAF_LOG_DEBUG
export LOOSELEAF_ARENA_POOL_PATH
export LOOSELEAF_ARENA_POOL_SIZE_GIB
