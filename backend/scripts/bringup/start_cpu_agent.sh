#!/usr/bin/env bash
# Per-host CPU agent bootstrap.
#
# Run this on each host that carries the ``cpu`` role (cluster.json).
# It starts ONE HostAgent process which:
#
#   1. Publishes a Redis heartbeat (placement liveness)
#   2. Exposes ``POST /cpu/spawn`` and ``POST /cpu/release`` over HTTP
#      so the looseleaf-server can ask this host to docker-run / docker-rm
#      a CPU worker container per session, on demand
#
# **No containers are docker-run at boot.** They are spawned per session
# when looseleaf-server RPCs in, and torn down when the session releases.
# This replaces the old prespawn-pool model.
#
# Bringup order (also handled automatically by start_host.sh):
#   1. start_raylet.sh         (raylet + ArenaOwnerActor)
#   2. start_cpu_agent.sh      (this script)
#
# Env overrides:
#   LOOSELEAF_CLUSTER_CONFIG  path to cluster.json (required)
#   LOOSELEAF_HOST_ID         this host's host_id (required;
#                                     auto-derived from config/host.json)
#   LOOSELEAF_CPU_IMAGE       Docker image used by /cpu/spawn
#                                     (default looseleaf-cpu-worker:latest)
#   LOOSELEAF_HOST_AGENT_PORT HTTP port to bind (default 8097;
#                                     must match cluster.json::host_agent_url)
#   LOOSELEAF_HOST_AGENT_BIND bind interface (default 0.0.0.0)
#   LOOSELEAF_REDIS_URL       Redis URL reachable from containers
#   LOOSELEAF_PACKAGE_POOL_HOST_PATH  shared package pool (optional)
#   HUGEPAGE_MOUNT                    host hugetlbfs mount (default
#                                     /mnt/hugepages). Must already be
#                                     mounted on the host.
#   LOOSELEAF_CHECKPOINT_ARENA_DIR       arena dir (arena.bin, oob_arena.bin).
#                                     Default ${HUGEPAGE_MOUNT}/looseleaf_ckpt.
#   LOOSELEAF_CHECKPOINT_SESSION_DIR     session dir (default /dev/shm/looseleaf_ckpt).
#
# Stop:
#   bash scripts/serverless/bringup/start_cpu_agent.sh --stop
#
# Stop also rms any CPU worker containers HostAgent had spawned (best-effort
# scan via the looseleaf-cpu-* name prefix).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
LOGDIR="${LOGDIR:-$PROJECT_ROOT/logs}"
mkdir -p "$LOGDIR"
# Export so the nohup-launched host_agent process below inherits
# them, and so EXTRA_ARGS can re-emit the same values into the
# CPU-worker containers (parent host_agent + child workers all hit
# control.log / data.log under the same dir).
export LOGDIR
export LOOSELEAF_LOG_DIR="$LOGDIR"
export RAY_BACKEND_LOG_LEVEL="${RAY_BACKEND_LOG_LEVEL:-warning}"

# Auto-derive host identity + cluster endpoints from config/.
. "$SCRIPT_DIR/_load_cluster_env.sh"

if [ -z "${LOOSELEAF_HOST_ID:-}" ]; then
    echo "ERROR: LOOSELEAF_HOST_ID is required" >&2
    exit 1
fi

IMAGE="${LOOSELEAF_CPU_IMAGE:-looseleaf-cpu-worker:latest}"
NAME_PREFIX="${LOOSELEAF_CPU_NAME_PREFIX:-looseleaf-cpu-${LOOSELEAF_HOST_ID}}"
HOST_AGENT_PID_FILE="${HOST_AGENT_PID_FILE:-$PROJECT_ROOT/logs/host_agent_${LOOSELEAF_HOST_ID}.pid}"
HOST_AGENT_LOG="${HOST_AGENT_LOG:-$PROJECT_ROOT/logs/host_agent_${LOOSELEAF_HOST_ID}.log}"

# --------------------------------------------------------------
# --stop
# --------------------------------------------------------------
if [ "${1:-}" = "--stop" ]; then
    if [ -f "$HOST_AGENT_PID_FILE" ]; then
        agent_pid="$(cat "$HOST_AGENT_PID_FILE")"
        if [ -n "$agent_pid" ] && kill -0 "$agent_pid" 2>/dev/null; then
            echo "Stopping HostAgent (pid=$agent_pid)..."
            kill -TERM "$agent_pid" 2>/dev/null || true
            sleep 0.5
            kill -KILL "$agent_pid" 2>/dev/null || true
        fi
        rm -f "$HOST_AGENT_PID_FILE"
    fi

    # Best-effort: rm any CPU worker containers HostAgent had spawned
    # under our naming prefix. They have no per-container --stop trail
    # in Redis on the on-demand model — the containers are tied to live
    # sessions and HostAgent rms them on /cpu/release.
    ids="$(docker ps -aq --filter "name=${NAME_PREFIX}-" 2>/dev/null || true)"
    if [ -n "$ids" ]; then
        echo "Removing CPU worker containers from this host..."
        docker stop $ids >/dev/null 2>&1 || true
        docker rm -f $ids >/dev/null 2>&1 || true
        echo "  rm'd: $(echo "$ids" | wc -w) containers"
    fi
    exit 0
fi

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    echo "ERROR: docker image $IMAGE not found locally" >&2
    echo "  build it with: docker build -f docker/Dockerfile.cpu-worker -t $IMAGE ." >&2
    echo "  or set LOOSELEAF_CPU_IMAGE to an existing image" >&2
    exit 1
fi

# --------------------------------------------------------------
# Build the docker run args HostAgent will use for every /cpu/spawn.
#
# CpuContainerManager (cpu_pool.py) reads LOOSELEAF_CPU_DOCKER_ARGS
# at from_env() time and prepends them to ``docker run``. We bake in the
# bind-mounts the on-demand workers need so the per-spawn HostAgent path
# stays slim.
# --------------------------------------------------------------
# Shared path env (HUGEPAGE_MOUNT, LOOSELEAF_CHECKPOINT_ARENA_DIR,
# LOOSELEAF_CHECKPOINT_SESSION_DIR). Sourced by start_host.sh first;
# re-sourcing here for standalone debug invocations is idempotent.
. "$SCRIPT_DIR/_paths_env.sh"

# Both dirs must exist on the host before we hand them to docker as bind-mounts.
mkdir -p "$LOOSELEAF_CHECKPOINT_ARENA_DIR" 2>/dev/null || true
mkdir -p "$LOOSELEAF_CHECKPOINT_SESSION_DIR" 2>/dev/null || true

# --ipc=host so the container shares /dev/shm with the host's
# ArenaOwnerActor (Phase 3 OOB cross-host).
# --user "$(id -u):$(id -g)" so files the CPU worker writes (oob
# arena, layout JSONs) land owned by the host user that runs the
# host-side ArenaOwnerActor — otherwise container-as-root creates
# the session subdir mode 0755 owner=root and the actor can't add
# new files to it during cross-host OOB pull (Bug G).
# Bind-mount /etc/passwd + /etc/group (ro) so the container's
# pwd/getpass lookups for the host uid succeed (the image's
# /etc/passwd doesn't have an entry for the host's $(id -u)).
# HOME=/tmp because the host user's real home dir isn't mounted
# into the container; matplotlib etc. need a writable $HOME.
EXTRA_ARGS="--ipc=host --user $(id -u):$(id -g)"
EXTRA_ARGS+=" -v /etc/passwd:/etc/passwd:ro"
EXTRA_ARGS+=" -v /etc/group:/etc/group:ro"
EXTRA_ARGS+=" -e HOME=/tmp"
EXTRA_ARGS+=" -e MPLCONFIGDIR=/tmp/.matplotlib"
case "$LOOSELEAF_CHECKPOINT_ARENA_DIR" in
    "$HUGEPAGE_MOUNT"/*|"$HUGEPAGE_MOUNT")
        EXTRA_ARGS+=" -v ${HUGEPAGE_MOUNT}:${HUGEPAGE_MOUNT}"
        ;;
    *)
        EXTRA_ARGS+=" -v ${LOOSELEAF_CHECKPOINT_ARENA_DIR}:${LOOSELEAF_CHECKPOINT_ARENA_DIR}"
        ;;
esac
case "$LOOSELEAF_CHECKPOINT_SESSION_DIR" in
    /dev/shm|/dev/shm/*) ;;  # covered by --ipc=host
    *)
        EXTRA_ARGS+=" -v ${LOOSELEAF_CHECKPOINT_SESSION_DIR}:${LOOSELEAF_CHECKPOINT_SESSION_DIR}"
        ;;
esac
# Pass the path env into the container — the bind-mounts above only
# make the directories visible at the same paths inside the
# container, but the worker also needs to KNOW which paths to use.
# Without these, the container's ``VariableStore()`` falls back to
# defaults (``/dev/shm/looseleaf_ckpt`` for both arena and session
# bases), so it writes ``oob_arena.bin`` to ``/dev/shm`` while the
# host-side ``ArenaOwnerActor`` (started via _paths_env.sh) reads
# from ``/mnt/hugepages/looseleaf_ckpt``. Cross-host OOB closure
# prefetch then asks the writer's actor for layout entries the
# actor can't see — ``get_oob_layout_for`` returns ``{}``, the
# closure pulls 0 buffers, and the GPU restore explodes with
# ``UnpicklingError`` on a session whose manifest declares non-empty
# ``oob_range``. (cpu_pool's env_passthrough list also doesn't
# carry these, so adding the docker -e here is the only place that
# closes the leak.)
EXTRA_ARGS+=" -e LOOSELEAF_CHECKPOINT_ARENA_DIR=${LOOSELEAF_CHECKPOINT_ARENA_DIR}"
EXTRA_ARGS+=" -e LOOSELEAF_CHECKPOINT_SESSION_DIR=${LOOSELEAF_CHECKPOINT_SESSION_DIR}"
# ARENA_POOL_DESIGN Phase 5: forward host-pool config into the CPU
# worker container so its attach_pool_for_worker() finds the same
# hugetlbfs file the host actor opened.
EXTRA_ARGS+=" -e LOOSELEAF_ARENA_POOL_PATH=${LOOSELEAF_ARENA_POOL_PATH:-/mnt/hugepages/global_pool.bin}"
EXTRA_ARGS+=" -e LOOSELEAF_ARENA_POOL_SIZE_GIB=${LOOSELEAF_ARENA_POOL_SIZE_GIB:-64}"
# Verbosity for dlog (see _paths_env.sh).
EXTRA_ARGS+=" -e LOOSELEAF_LOG_DEBUG=${LOOSELEAF_LOG_DEBUG:-0}"
# Three-plane log routing: CPU worker entrypoint sets data_plane,
# host agent sets control_plane. Both write to LOOSELEAF_LOG_DIR.
EXTRA_ARGS+=" -e LOOSELEAF_LOG_DIR=${LOGDIR}"
EXTRA_ARGS+=" -e RAY_BACKEND_LOG_LEVEL=${RAY_BACKEND_LOG_LEVEL:-warning}"
EXTRA_ARGS+=" -v ${LOGDIR}:${LOGDIR}"

# Repo mount + PYTHONPATH: host code overrides image's /app/marimo so
# stack traces, log paths, and any source touched by the CPU worker
# match what start_zygote.sh:166-168 and start_looseleaf_server.sh:128-130
# do. Without this, container falls back to image-internal /app, making
# cross-worker debug paths inconsistent and any post-image-build host
# code edit invisible to remote-spawned CPU workers.
EXTRA_ARGS+=" -v ${PROJECT_ROOT}:${PROJECT_ROOT}"
EXTRA_ARGS+=" -w ${PROJECT_ROOT}"
EXTRA_ARGS+=" -e PYTHONPATH=${PROJECT_ROOT}"

# HF cache: mirror start_zygote.sh:209-235 / start_looseleaf_server.sh.
# Mount host's HF cache at the host user's canonical path inside the
# container, set HF_HOME explicitly (container HOME=/tmp so HF's
# default $HOME/.cache/huggingface would otherwise land in /tmp where
# the mount isn't). Without this, CPU cells that touch tokenizer /
# from_pretrained either PermissionError on /root/.cache or try to
# redownload models without an auth token in the container.
HF_CACHE_DIR="${HF_CACHE_DIR:-$HOME/.cache/huggingface}"
if [ -d "$HF_CACHE_DIR" ]; then
    _hf_user_home="$(getent passwd "$(id -u)" | cut -d: -f6)"
    _hf_user_home="${_hf_user_home:-/home/$(id -un)}"
    _hf_mount_target="${_hf_user_home}/.cache/huggingface"
    EXTRA_ARGS+=" -v ${HF_CACHE_DIR}:${_hf_mount_target}"
    EXTRA_ARGS+=" -e HF_HOME=${_hf_mount_target}"
    # Preload $HF_HOME/modules into PYTHONPATH so the
    # transformers_modules.* namespace (HF's runtime cache for
    # trust_remote_code=True models) is importable from a fresh worker
    # before HF's init_hf_modules() lazy setup runs. See start_zygote.sh
    # for the full explanation.
    EXTRA_ARGS+=" -e PYTHONPATH=${_hf_mount_target}/modules${PYTHONPATH:+:${PYTHONPATH}}"
fi

if [ -n "${LOOSELEAF_CPU_DOCKER_ARGS:-}" ]; then
    EXTRA_ARGS+=" ${LOOSELEAF_CPU_DOCKER_ARGS}"
fi

# --------------------------------------------------------------
# Start HostAgent
# --------------------------------------------------------------
mkdir -p "$(dirname "$HOST_AGENT_PID_FILE")"

# Clean up any previous HostAgent for this host.
if [ -f "$HOST_AGENT_PID_FILE" ]; then
    old_pid="$(cat "$HOST_AGENT_PID_FILE")"
    if [ -n "$old_pid" ] && kill -0 "$old_pid" 2>/dev/null; then
        kill -TERM "$old_pid" 2>/dev/null || true
        sleep 0.3
        kill -KILL "$old_pid" 2>/dev/null || true
    fi
    rm -f "$HOST_AGENT_PID_FILE"
fi

# Pass-through env that CpuContainerManager.from_env() + the worker
# entrypoint inside the container both rely on.
export LOOSELEAF_CPU_IMAGE="$IMAGE"
export LOOSELEAF_CPU_DOCKER_ARGS="$EXTRA_ARGS"
export LOOSELEAF_CPU_CONTAINER_PREFIX="$NAME_PREFIX"
# LOOSELEAF_CHECKPOINT_ARENA_DIR / LOOSELEAF_CHECKPOINT_SESSION_DIR are
# already exported by _paths_env.sh.

# Shared package pool. CpuContainerManager.start_container reads
# LOOSELEAF_PACKAGE_POOL_HOST_PATH from this process's env to add
# `-v <host>:<container>:ro` per spawn. Without this export the agent
# never sets the mount and `import datasets` (and other pool-only pkgs)
# fails inside the worker. Mirrors start_zygote.sh's default.
PACKAGE_POOL_HOST_PATH="${LOOSELEAF_PACKAGE_POOL_HOST_PATH:-$HOME/.cache/looseleaf/package-pool}"
if [ -d "$PACKAGE_POOL_HOST_PATH" ]; then
    export LOOSELEAF_PACKAGE_POOL_HOST_PATH="$PACKAGE_POOL_HOST_PATH"
fi

PORT="${LOOSELEAF_HOST_AGENT_PORT:-8097}"

echo "Starting HostAgent on host=$LOOSELEAF_HOST_ID"
echo "  http_port:        $PORT"
echo "  cpu_image:        $IMAGE"
echo "  arena_dir:        $LOOSELEAF_CHECKPOINT_ARENA_DIR"
echo "  session_dir:      $LOOSELEAF_CHECKPOINT_SESSION_DIR"
echo "  cpu_docker_args:  $EXTRA_ARGS"

nohup python3 -m looseleaf_backend.host_agent \
    > "$HOST_AGENT_LOG" 2>&1 &
echo $! > "$HOST_AGENT_PID_FILE"
echo ""
echo "Started HostAgent (pid=$(cat "$HOST_AGENT_PID_FILE"), log=$HOST_AGENT_LOG)"
echo "Verify:"
echo "  curl http://127.0.0.1:${PORT}/health"
echo "  redis-cli GET 'looseleaf:host:${LOOSELEAF_HOST_ID}:heartbeat'"
