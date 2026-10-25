#!/usr/bin/env bash
# Start the LooseLeaf backend server (looseleaf_backend.server: /run,
# /prefetch, /metrics, DELETE /sessions/{sid}). Port of the marimo-era
# start_marimo_server.sh: same env block minus the marimo edit server.
# Usage: bash scripts/bringup/start_looseleaf_server.sh
#
# Common environment overrides:
#   PROJECT_ROOT=/abs/path/to/backend       (dir containing looseleaf_backend/)
#   REDIS_HOST=127.0.0.1 REDIS_PORT=6379
#   DOCKER_HOST_IP=172.17.0.1 RAY_PORT=6380
#   LOOSELEAF_SERVER_HOST=127.0.0.1 LOOSELEAF_SERVER_PORT=2718
#   LOOSELEAF_CPU_IMAGE=looseleaf-cpu-worker:latest
#   LOOSELEAF_CPU_CONTAINER_CMD="python -m looseleaf_backend.cpu_worker_entrypoint"
#   CPU_DOCKER_ARGS_EXTRA="--shm-size=8g"
#   LOOSELEAF_PACKAGE_POOL_HOST_PATH=/abs/path/to/package-pool
#   LOOSELEAF_DATA_ROOT=/abs/path/to/data/kaggle_input
#   LOOSELEAF_MOUNT_CONFIG=/abs/path/to/mount_config.json

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
cd "$PROJECT_ROOT"

# Cluster identity/endpoints (LOOSELEAF_CLUSTER_CONFIG, HOST_ID,
# REDIS/RAY addresses) — required for placement; sourcing here makes
# the documented standalone debug launch actually work instead of
# failing at the first GPU dispatch. Idempotent under start_host.sh.
. "$SCRIPT_DIR/_load_cluster_env.sh"
# Canonical arena/session/pool path env — single source of truth.
. "$SCRIPT_DIR/_paths_env.sh"

REDIS_HOST="${REDIS_HOST:-127.0.0.1}"
REDIS_PORT="${REDIS_PORT:-6379}"
DOCKER_HOST_IP="${DOCKER_HOST_IP:-172.17.0.1}"
RAY_PORT="${RAY_PORT:-6380}"
ZYGOTE_PORT="${ZYGOTE_PORT:-8999}"
LOOSELEAF_SERVER_HOST="${LOOSELEAF_SERVER_HOST:-127.0.0.1}"
LOOSELEAF_SERVER_PORT="${LOOSELEAF_SERVER_PORT:-2718}"
RAY_TMPDIR="${RAY_TMPDIR:-$HOME/tmp/ray}"
# Per-session cell-exec output dir; bind-mounted into the CPU/GPU
# containers at the same path so relative writes inside cells land on
# the host-persistent disk and survive container exit.
LOOSELEAF_RUN_DIR="${LOOSELEAF_RUN_DIR:-$HOME/tmp/looseleaf_run}"
mkdir -p "$LOOSELEAF_RUN_DIR"
export LOOSELEAF_RUN_DIR
# Arena/session/pool paths come EXCLUSIVELY from _paths_env.sh (sourced
# below) — no local re-default here. A previous local CHECKPOINT_ARENA_DIR
# variable with its own hard-coded default silently overrode the
# canonical LOOSELEAF_CHECKPOINT_ARENA_DIR whenever HUGEPAGE_MOUNT was
# customized (the exact bug _paths_env.sh exists to prevent).

# Container path == PROJECT_ROOT so cpu-worker logs use the same absolute
# paths as the zygote container (which mounts at $PROJECT_ROOT).
CONTAINER_REPO_PATH="${CONTAINER_REPO_PATH:-$PROJECT_ROOT}"
CPU_DATA_MOUNT_TARGET="${CPU_DATA_MOUNT_TARGET:-/kaggle/input}"
PACKAGE_POOL_HOST_PATH="${LOOSELEAF_PACKAGE_POOL_HOST_PATH:-$HOME/.cache/looseleaf/package-pool}"
PACKAGE_POOL_PATH="${LOOSELEAF_PACKAGE_POOL_PATH:-$PACKAGE_POOL_HOST_PATH}"
LOOSELEAF_DATA_ROOT="${LOOSELEAF_DATA_ROOT:-$PROJECT_ROOT/data/kaggle_input}"
LOOSELEAF_MOUNT_CONFIG="${LOOSELEAF_MOUNT_CONFIG:-$PROJECT_ROOT/data/kaggle_sessions/mount_config.json}"
CPU_DOCKER_ARGS_EXTRA="${CPU_DOCKER_ARGS_EXTRA:-}"

export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
# Three-plane log routing: the server is control plane (session
# lifecycle, dispatch, no cell exec) → control.log alongside zygote /
# host_agent.
export LOGDIR="${LOGDIR:-$PROJECT_ROOT/logs}"
mkdir -p "$LOGDIR"
export LOOSELEAF_LOG_DIR="$LOGDIR"
export RAY_BACKEND_LOG_LEVEL="${RAY_BACKEND_LOG_LEVEL:-warning}"
export LOOSELEAF_STATE_STORE="${LOOSELEAF_STATE_STORE:-redis}"
export LOOSELEAF_REDIS_URL="${LOOSELEAF_REDIS_URL:-redis://$REDIS_HOST:$REDIS_PORT/0}"
export LOOSELEAF_OBJECT_STORE="${LOOSELEAF_OBJECT_STORE:-ray}"
export LOOSELEAF_RAY_ADDRESS="${LOOSELEAF_RAY_ADDRESS:-$DOCKER_HOST_IP:$RAY_PORT}"
# Strict serverless (release worker after every /run) — 0 = cache-only.
export LOOSELEAF_EVAL_RELEASE_PER_CELL="${LOOSELEAF_EVAL_RELEASE_PER_CELL:-0}"

# CPU pool
export LOOSELEAF_CPU_PREWARM_ON_CONNECT="${LOOSELEAF_CPU_PREWARM_ON_CONNECT:-1}"
export LOOSELEAF_CPU_IMAGE="${LOOSELEAF_CPU_IMAGE:-looseleaf-cpu-worker:latest}"
# CPU worker port pool comes from config/host.json::cpu.worker_ports.
export LOOSELEAF_CPU_READY_TTL_SECONDS="${LOOSELEAF_CPU_READY_TTL_SECONDS:-60}"
export LOOSELEAF_CPU_CLEANUP_INTERVAL_SECONDS="${LOOSELEAF_CPU_CLEANUP_INTERVAL_SECONDS:-10}"
# Explicit container command (pre-rebuild images bake another CMD).
export LOOSELEAF_CPU_CONTAINER_CMD="${LOOSELEAF_CPU_CONTAINER_CMD:-python -m looseleaf_backend.cpu_worker_entrypoint}"

cpu_container_redis_url="${CPU_CONTAINER_REDIS_URL:-redis://$DOCKER_HOST_IP:$REDIS_PORT/0}"
cpu_container_ray_address="${CPU_CONTAINER_RAY_ADDRESS:-$DOCKER_HOST_IP:$RAY_PORT}"
# Shared path env (already sourced from _paths_env.sh at the top) is
# propagated into the container below so the in-container VariableStore
# agrees with the host ArenaOwnerActor on arena / session-dir / pool paths.
cpu_args=(
  # --ipc=host: the container's /dev/shm IS the host's — session dirs
  # (unit_<uid>.pkl skeletons, layout JSONs) are shared with the GPU
  # workers and the host actor.
  --ipc=host
  # Run as the host user so files written to bind-mounted dirs are owned
  # by the uid running the host-side ArenaOwnerActor.
  --user "$(id -u):$(id -g)"
  -v "/etc/passwd:/etc/passwd:ro"
  -v "/etc/group:/etc/group:ro"
  -e "HOME=/tmp"
  -e "MPLCONFIGDIR=/tmp/.matplotlib"
  -v "$PROJECT_ROOT:$CONTAINER_REPO_PATH"
  -w "$CONTAINER_REPO_PATH"
  -e "PYTHONPATH=$CONTAINER_REPO_PATH"
  -v "$RAY_TMPDIR:$RAY_TMPDIR"
  -v "$LOOSELEAF_RUN_DIR:$LOOSELEAF_RUN_DIR"
  -e "LOOSELEAF_RUN_DIR=$LOOSELEAF_RUN_DIR"
  -e "LOOSELEAF_REDIS_URL=$cpu_container_redis_url"
  -e "LOOSELEAF_RAY_ADDRESS=$cpu_container_ray_address"
  # hugetlbfs + path env: container's VariableStore == host actor's view.
  # Values come from _paths_env.sh — no per-flag re-defaults here.
  -v "$HUGEPAGE_MOUNT:$HUGEPAGE_MOUNT"
  -e "LOOSELEAF_CHECKPOINT_ARENA_DIR=$LOOSELEAF_CHECKPOINT_ARENA_DIR"
  -e "LOOSELEAF_CHECKPOINT_SESSION_DIR=$LOOSELEAF_CHECKPOINT_SESSION_DIR"
  # Arena pool: same file + size the host actor opened.
  -e "LOOSELEAF_ARENA_POOL_PATH=$LOOSELEAF_ARENA_POOL_PATH"
  -e "LOOSELEAF_ARENA_POOL_SIZE_GIB=$LOOSELEAF_ARENA_POOL_SIZE_GIB"
  -e "LOOSELEAF_LOG_DEBUG=$LOOSELEAF_LOG_DEBUG"
  -v "$LOGDIR:$LOGDIR"
  -e "LOOSELEAF_LOG_DIR=$LOGDIR"
  -e "RAY_BACKEND_LOG_LEVEL=${RAY_BACKEND_LOG_LEVEL:-warning}"
)
# HF cache at the host user's canonical path inside the container.
HF_CACHE_DIR="${HF_CACHE_DIR:-$HOME/.cache/huggingface}"
if [ -d "$HF_CACHE_DIR" ]; then
  _hf_user_home="$(getent passwd "$(id -u)" | cut -d: -f6)"
  _hf_user_home="${_hf_user_home:-/home/$(id -un)}"
  _hf_mount_target="${_hf_user_home}/.cache/huggingface"
  cpu_args+=(
    -v "$HF_CACHE_DIR:${_hf_mount_target}"
    -e "HF_HOME=${_hf_mount_target}"
  )
fi
# Package pool lives outside PROJECT_ROOT; mount explicitly when present.
if [ -d "$PACKAGE_POOL_HOST_PATH" ]; then
  cpu_args+=(
    -v "$PACKAGE_POOL_HOST_PATH:$PACKAGE_POOL_PATH:ro"
    -e "LOOSELEAF_PACKAGE_POOL_PATH=$PACKAGE_POOL_PATH"
  )
fi
if [ -d "$LOOSELEAF_DATA_ROOT" ]; then
  cpu_args+=(-v "$LOOSELEAF_DATA_ROOT:$CPU_DATA_MOUNT_TARGET:ro")
fi
if [ -n "$CPU_DOCKER_ARGS_EXTRA" ]; then
  read -r -a cpu_extra_args <<< "$CPU_DOCKER_ARGS_EXTRA"
  cpu_args+=("${cpu_extra_args[@]}")
fi
printf -v LOOSELEAF_CPU_DOCKER_ARGS '%q ' "${cpu_args[@]}"
export LOOSELEAF_CPU_DOCKER_ARGS

# GPU / zygote path
export LOOSELEAF_ZYGOTE_URL="${LOOSELEAF_ZYGOTE_URL:-http://127.0.0.1:$ZYGOTE_PORT}"

if [ -d "$PACKAGE_POOL_HOST_PATH" ]; then
  export LOOSELEAF_PACKAGE_POOL_HOST_PATH="$PACKAGE_POOL_HOST_PATH"
  export LOOSELEAF_PACKAGE_POOL_PATH="$PACKAGE_POOL_PATH"
fi

if [ -d "$LOOSELEAF_DATA_ROOT" ]; then
  export LOOSELEAF_DATA_ROOT
fi
if [ -f "$LOOSELEAF_MOUNT_CONFIG" ]; then
  export LOOSELEAF_MOUNT_CONFIG
fi

exec python -m uvicorn looseleaf_backend.server:app \
  --host "$LOOSELEAF_SERVER_HOST" \
  --port "$LOOSELEAF_SERVER_PORT" \
  --log-level info
