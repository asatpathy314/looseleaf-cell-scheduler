#!/usr/bin/env bash
# Start (or stop) the per-host zygote container for this machine.
#
# Zygote is the GPU-worker fork parent: pre-loads ML packages, then
# forks workers on demand. Each GPU-capable host runs exactly one
# zygote container.
#
# When to use this directly:
#   - Bringing up a non-server host (e.g. the second GPU host in a
#     two-machine lab). On every host, start_host.sh dispatches to
#     this script when the host's role list includes ``gpu``.
#   - Restarting zygote after a crash without touching Redis / Ray.
#
# Env (shared path env from _paths_env.sh + zygote-specific):
#   LOOSELEAF_HOST_ID    required — this host's id (gpu-a etc.)
#   REDIS_HOST                    default 127.0.0.1 (on server host) /
#                                 <server_ip> on worker hosts
#   REDIS_PORT                    default 6379
#   DOCKER_HOST_IP                default 172.17.0.1
#   RAY_PORT                      default 6380
#   ZYGOTE_PORT                   default 8999
#   HUGEPAGE_MOUNT                from _paths_env.sh (default /mnt/hugepages)
#   LOOSELEAF_CHECKPOINT_ARENA_DIR   from _paths_env.sh (default $HUGEPAGE_MOUNT/looseleaf_ckpt)
#   HF_CACHE_DIR                  default $HOME/.cache/huggingface
#   ZYGOTE_IMAGE                  default looseleaf-zygote:latest
#   ZYGOTE_CONTAINER_NAME         default looseleaf-zygote
#   ZYGOTE_GPU_ARGS               default "--gpus all"
#   ZYGOTE_EXTRA_DOCKER_ARGS      additional docker run args
#   ZYGOTE_CMD                    container command (default python3 -m looseleaf_backend.zygote)
#   RAY_TMPDIR                    default $HOME/tmp/ray
#   LOOSELEAF_PACKAGE_POOL_HOST_PATH  optional — bind-mount read-only
#   LOOSELEAF_PACKAGE_POOL_PATH       path inside container
#   LOOSELEAF_DATA_ROOT           optional — user data bind mount
#   LOOSELEAF_MOUNT_CONFIG        optional — per-session mount mapping
#   LOOSELEAF_ZYGOTE_PRELOAD_BASE   CSV of base modules to preload
#   LOOSELEAF_ZYGOTE_PRELOAD_EXTRA  CSV of extra modules to preload
#   LOGDIR                        default $PROJECT_ROOT/logs
#
# Usage:
#   # On a worker host (B):
#   export LOOSELEAF_HOST_ID=gpu-iad0
#   export REDIS_HOST=10.0.0.2     # server's IP
#   export DOCKER_HOST_IP=10.0.0.2
#   bash scripts/serverless/bringup/start_zygote.sh
#
#   # Stop:
#   bash scripts/serverless/bringup/start_zygote.sh --stop

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
LOGDIR="${LOGDIR:-$PROJECT_ROOT/logs}"
mkdir -p "$LOGDIR"

# Auto-derive host identity + cluster endpoints from config/.
. "$SCRIPT_DIR/_load_cluster_env.sh"

REDIS_HOST="${REDIS_HOST:-127.0.0.1}"
REDIS_PORT="${REDIS_PORT:-6379}"
DOCKER_HOST_IP="${DOCKER_HOST_IP:-172.17.0.1}"
RAY_PORT="${RAY_PORT:-6380}"
ZYGOTE_PORT="${ZYGOTE_PORT:-8999}"

# Shared path env (HUGEPAGE_MOUNT, LOOSELEAF_CHECKPOINT_ARENA_DIR,
# LOOSELEAF_CHECKPOINT_SESSION_DIR). Sourced by start_host.sh first;
# re-sourcing here for standalone debug invocations is idempotent.
. "$SCRIPT_DIR/_paths_env.sh"
HF_CACHE_DIR="${HF_CACHE_DIR:-$HOME/.cache/huggingface}"
ZYGOTE_IMAGE="${ZYGOTE_IMAGE:-looseleaf-zygote:latest}"
ZYGOTE_CONTAINER_NAME="${ZYGOTE_CONTAINER_NAME:-looseleaf-zygote}"
ZYGOTE_GPU_ARGS="${ZYGOTE_GPU_ARGS:---gpus all}"
ZYGOTE_EXTRA_DOCKER_ARGS="${ZYGOTE_EXTRA_DOCKER_ARGS:-}"
RAY_TMPDIR="${RAY_TMPDIR:-$HOME/tmp/ray}"
# Per-session output dir for cell exec (model.pth, lightning_logs/,
# etc.). Same pattern as RAY_TMPDIR — host-persistent, host-user-
# owned, bind-mounted into the container at the same path.
LOOSELEAF_RUN_DIR="${LOOSELEAF_RUN_DIR:-$HOME/tmp/looseleaf_run}"
mkdir -p "$LOOSELEAF_RUN_DIR"

PACKAGE_POOL_HOST_PATH="${LOOSELEAF_PACKAGE_POOL_HOST_PATH:-$HOME/.cache/looseleaf/package-pool}"
PACKAGE_POOL_PATH="${LOOSELEAF_PACKAGE_POOL_PATH:-$PACKAGE_POOL_HOST_PATH}"
LOOSELEAF_DATA_ROOT="${LOOSELEAF_DATA_ROOT:-$PROJECT_ROOT/data/kaggle_input}"
LOOSELEAF_MOUNT_CONFIG="${LOOSELEAF_MOUNT_CONFIG:-$PROJECT_ROOT/data/kaggle_sessions/mount_config.json}"
ZYGOTE_PRELOAD_EXTRA="${LOOSELEAF_ZYGOTE_PRELOAD_EXTRA:-}"
ZYGOTE_PRELOAD_BASE="${LOOSELEAF_ZYGOTE_PRELOAD_BASE:-}"

# --stop mode. SIGTERM first (docker stop), never rm -f straight away:
# the zygote propagates SIGTERM to its workers, each worker runs its
# orderly shutdown (release device/port + routing keys), and the tree
# waits up to LOOSELEAF_ZYGOTE_SHUTDOWN_GRACE_SECONDS (30) for them.
# -t 45 covers worker grace + uvicorn drain; rm -f here would SIGKILL
# everything and leave the pool to the liveness-lease recovery sweep.
if [ "${1:-}" = "--stop" ]; then
  echo "Stopping zygote container $ZYGOTE_CONTAINER_NAME"
  docker stop -t 45 "$ZYGOTE_CONTAINER_NAME" 2>/dev/null || echo "  not running"
  docker rm "$ZYGOTE_CONTAINER_NAME" 2>/dev/null || true
  exit 0
fi

if [ -z "${LOOSELEAF_HOST_ID:-}" ]; then
  echo "ERROR: LOOSELEAF_HOST_ID is required" >&2
  exit 1
fi

# Wait helper — used to confirm zygote is up after docker run.
wait_for_port() {
  local host="$1"; local port="$2"; local label="${3:-port}"; local timeout="${4:-30}"
  local i=0
  while ! { : </dev/tcp/"$host"/"$port"; } 2>/dev/null; do
    i=$((i + 1))
    if [ "$i" -ge "$timeout" ]; then
      echo "  ERROR: $label on $host:$port did not come up in ${timeout}s" >&2
      return 1
    fi
    sleep 1
  done
}

if docker ps --format '{{.Names}}' | grep -q "^${ZYGOTE_CONTAINER_NAME}$"; then
  echo "Zygote container $ZYGOTE_CONTAINER_NAME already running"
  exit 0
fi

docker rm "$ZYGOTE_CONTAINER_NAME" 2>/dev/null || true
echo "Starting zygote container (host_id=$LOOSELEAF_HOST_ID)..."

mkdir -p "$RAY_TMPDIR"
read -r -a zygote_gpu_args <<< "$ZYGOTE_GPU_ARGS"

docker_cmd=(
  docker run -d
  --name "$ZYGOTE_CONTAINER_NAME"
  "${zygote_gpu_args[@]}"
  # Run as the host user so files the GPU worker (forked from this
  # zygote) writes to bind-mounted dirs (``arena.bin`` /
  # ``oob_arena.bin`` under hugetlbfs, layout JSONs under tmpfs)
  # land owned by the same uid that runs the host-side
  # ArenaOwnerActor. Otherwise container-as-root creates the
  # session subdir ``mode 0755 owner=root``, and the host actor
  # (running as uid $(id -u)) can read but cannot create new
  # files in there — ``pull_oob_ranges`` then fails with
  # ``PermissionError`` and ``prefetch_oob_closure`` reports
  # ``pulled=0`` (Bug G). uid is per-host (1000 on iad1, 1017 on
  # iad0); using ``$(id -u)`` resolves correctly on each host.
  --user "$(id -u):$(id -g)"
  # ``--user`` makes container processes run as the host uid, but the
  # image's ``/etc/passwd`` doesn't have a matching entry (image was
  # built with root + a few system users; the host uid almost never
  # collides). Python libs that introspect "who am I" then raise:
  #   - ``getpass.getuser()`` → ``pwd.getpwuid(uid)`` → KeyError
  #   - ``os.path.expanduser('~')`` → '' → '~/.config' → '/.config'
  #     (root dir, EACCES on write)
  # Concretely: ``import torchvision`` → ``torch._dynamo`` →
  # ``cache_dir()`` → ``getpass.getuser()`` → KeyError, base zygote
  # fails to preload torchvision.
  # Standard fix paired with ``--user``: bind-mount the host's
  # ``/etc/passwd`` (and ``/etc/group``) read-only so name lookups
  # for the host uid succeed inside the container. No image rebuild,
  # no env-fallback hacks, no nss_wrapper.
  -v /etc/passwd:/etc/passwd:ro
  -v /etc/group:/etc/group:ro
  # ``HOME`` still gets pointed at ``/tmp`` because the host user's
  # real home dir isn't bind-mounted into the container; libs that
  # write to ``$HOME`` (matplotlib cache, etc.) need a writable path.
  -e HOME=/tmp
  -e MPLCONFIGDIR=/tmp/.matplotlib
  --cap-add SYS_ADMIN
  --security-opt seccomp=unconfined
  --security-opt apparmor=unconfined
  --ipc=host
  --network=host
  -v "$PROJECT_ROOT:$PROJECT_ROOT"
  -w "$PROJECT_ROOT"
  -e "PYTHONPATH=$PROJECT_ROOT"
  -e "LOOSELEAF_HOST_ID=$LOOSELEAF_HOST_ID"
  -e "LOOSELEAF_STATE_STORE=redis"
  -e "LOOSELEAF_OBJECT_STORE=ray"
  -e "LOOSELEAF_REDIS_URL=redis://${REDIS_HOST}:${REDIS_PORT}/0"
  -e "LOOSELEAF_RAY_ADDRESS=${DOCKER_HOST_IP}:${RAY_PORT}"
  -e "LOOSELEAF_CHECKPOINT_ARENA_DIR=$LOOSELEAF_CHECKPOINT_ARENA_DIR"
  # Verbosity for the new dlog API (see _paths_env.sh). Forked GPU
  # workers inherit this from the zygote process env.
  -e "LOOSELEAF_LOG_DEBUG=${LOOSELEAF_LOG_DEBUG:-0}"
  # GPU worker (forked inside this zygote container) writes its own
  # ``oob_arena_layout.json`` / ``oob_local_layout.json`` to the
  # session base when restoring or migrating, so it needs the same
  # SESSION_DIR the host actor uses. Today the default happens to
  # match (both are ``/dev/shm/looseleaf_ckpt``), but explicit beats
  # implicit — symmetric with ARENA_DIR above and resilient if the
  # default ever drifts. See start_cpu_agent.sh for the CPU-side
  # equivalent that closed Bug E.
  -e "LOOSELEAF_CHECKPOINT_SESSION_DIR=$LOOSELEAF_CHECKPOINT_SESSION_DIR"
  # ARENA_POOL_DESIGN Phase 5: forward host-pool config into the GPU
  # worker container so its attach_pool_for_worker() finds the same
  # hugetlbfs file the host actor opened.
  -e "LOOSELEAF_ARENA_POOL_PATH=${LOOSELEAF_ARENA_POOL_PATH:-/mnt/hugepages/global_pool.bin}"
  -e "LOOSELEAF_ARENA_POOL_SIZE_GIB=${LOOSELEAF_ARENA_POOL_SIZE_GIB:-64}"
  -e "LOOSELEAF_ZYGOTE_PORT=$ZYGOTE_PORT"
  -e "LOOSELEAF_RUN_DIR=$LOOSELEAF_RUN_DIR"
  # Three-plane log routing: zygote root + tree-grow children write to
  # control.log; forked gpu_workers (inheriting this env, then
  # overriding role to data_plane) write to data.log.
  -e "LOOSELEAF_LOG_DIR=$LOGDIR"
  # Silence Ray's C++-side metrics-agent retry noise; not addressable
  # via Python ``logging``. Other Ray Python loggers stay at INFO so
  # the root context router can route them by call-site context.
  -e "RAY_BACKEND_LOG_LEVEL=${RAY_BACKEND_LOG_LEVEL:-warning}"
  -v "$RAY_TMPDIR:$RAY_TMPDIR"
  -v "$LOOSELEAF_RUN_DIR:$LOOSELEAF_RUN_DIR"
  -v "$HUGEPAGE_MOUNT:$HUGEPAGE_MOUNT"
  -v "$LOGDIR:$LOGDIR"
)

if [ -d "$HF_CACHE_DIR" ]; then
  # Mount the host's HF cache at the host user's canonical path inside
  # the container — ``$HOME_ON_HOST/.cache/huggingface`` (e.g.
  # /home/user/.cache/huggingface) — so the location is semantically
  # per-user and matches the host file system layout.
  #
  # Why this target path (and not /root/.cache/huggingface):
  #   The container runs as the host user (``--user $(id -u):$(id -g)``
  #   + /etc/passwd bind), not root. ``/root/`` in the image is mode
  #   0700; a non-root user can't even traverse it, so huggingface_hub's
  #   auth probe ``Path("$HF_HOME/token").read_text()`` returns
  #   PermissionError (not FileNotFoundError, which it could swallow)
  #   and ``hf_hub_download`` then raises OSError. Docker auto-creates
  #   intermediate dirs for the bind mount as root:0755, which IS
  #   traversable for everyone, so /home/<user>/.cache/huggingface
  #   works without permission acrobatics.
  #
  # HF_HOME is set explicitly because the container's ``HOME`` stays
  # at /tmp (for matplotlib / etc. that need a writable HOME, see
  # comments around ``-e HOME=/tmp`` above) — HF's default
  # ``$HOME/.cache/huggingface`` would otherwise land in /tmp where
  # the mount isn't.
  _hf_user_home="$(getent passwd "$(id -u)" | cut -d: -f6)"
  _hf_user_home="${_hf_user_home:-/home/$(id -un)}"
  _hf_mount_target="${_hf_user_home}/.cache/huggingface"
  docker_cmd+=(-v "$HF_CACHE_DIR:${_hf_mount_target}")
  docker_cmd+=(-e "HF_HOME=${_hf_mount_target}")
  # Preload ``$HF_HOME/modules`` into PYTHONPATH so the
  # ``transformers_modules.*`` namespace (HF's runtime-created cache for
  # ``trust_remote_code=True`` models like Falcon / Qwen / DeepSeek) is
  # importable from a fresh forked worker BEFORE HF's
  # ``init_hf_modules()`` lazy setup runs. Without this, cells that save
  # a custom-code model pickle a ``transformers_modules.<repo>.<sha>...``
  # class reference; the next fresh worker's unpickle hits
  # ``ModuleNotFoundError: No module named 'transformers_modules'`` even
  # though the ``.py`` files are physically present in the bind-mounted
  # cache. Adding the path to PYTHONPATH (read by Python at interpreter
  # start) is equivalent to what HF's ``init_hf_modules()`` does
  # internally — preload it instead of relying on lazy creation.
  docker_cmd+=(-e "PYTHONPATH=${_hf_mount_target}/modules${PYTHONPATH:+:${PYTHONPATH}}")
fi
if [ -d "$PACKAGE_POOL_HOST_PATH" ] && {
  [ "$PACKAGE_POOL_HOST_PATH" != "$PACKAGE_POOL_PATH" ] ||
  [[ "$PACKAGE_POOL_HOST_PATH" != "$PROJECT_ROOT"* ]];
}; then
  docker_cmd+=(-v "$PACKAGE_POOL_HOST_PATH:$PACKAGE_POOL_PATH:ro")
fi
if [ -d "$PACKAGE_POOL_HOST_PATH" ]; then
  docker_cmd+=(-e "LOOSELEAF_PACKAGE_POOL_PATH=$PACKAGE_POOL_PATH")
fi
if [ -d "$LOOSELEAF_DATA_ROOT" ]; then
  docker_cmd+=(
    -v "$LOOSELEAF_DATA_ROOT:$LOOSELEAF_DATA_ROOT:ro"
    -e "LOOSELEAF_DATA_ROOT=$LOOSELEAF_DATA_ROOT"
  )
fi
if [ -f "$LOOSELEAF_MOUNT_CONFIG" ]; then
  docker_cmd+=(
    -v "$LOOSELEAF_MOUNT_CONFIG:$LOOSELEAF_MOUNT_CONFIG:ro"
    -e "LOOSELEAF_MOUNT_CONFIG=$LOOSELEAF_MOUNT_CONFIG"
  )
fi
if [ -n "$ZYGOTE_EXTRA_DOCKER_ARGS" ]; then
  read -r -a zygote_extra_args <<< "$ZYGOTE_EXTRA_DOCKER_ARGS"
  docker_cmd+=("${zygote_extra_args[@]}")
fi
if [ -n "$ZYGOTE_PRELOAD_EXTRA" ]; then
  docker_cmd+=(-e "LOOSELEAF_ZYGOTE_PRELOAD_EXTRA=$ZYGOTE_PRELOAD_EXTRA")
fi
if [ -n "$ZYGOTE_PRELOAD_BASE" ]; then
  docker_cmd+=(-e "LOOSELEAF_ZYGOTE_PRELOAD_BASE=$ZYGOTE_PRELOAD_BASE")
fi

# Forward any extra LOOSELEAF_* / LOOSELEAF_CHECKPOINT_* env vars.
_already_forwarded=(
  LOOSELEAF_HOST_ID
  LOOSELEAF_STATE_STORE
  LOOSELEAF_OBJECT_STORE
  LOOSELEAF_REDIS_URL
  LOOSELEAF_RAY_ADDRESS
  LOOSELEAF_ZYGOTE_PORT
  LOOSELEAF_PACKAGE_POOL_PATH
  LOOSELEAF_DATA_ROOT
  LOOSELEAF_MOUNT_CONFIG
  LOOSELEAF_ZYGOTE_PRELOAD_EXTRA
  LOOSELEAF_ZYGOTE_PRELOAD_BASE
  LOOSELEAF_CHECKPOINT_ARENA_DIR
)
while IFS='=' read -r _key _val; do
  case "$_key" in
    LOOSELEAF_*|LOOSELEAF_CHECKPOINT_*)
      _skip=0
      for _f in "${_already_forwarded[@]}"; do
        [ "$_key" = "$_f" ] && _skip=1 && break
      done
      if [ "$_skip" -eq 0 ]; then
        docker_cmd+=(-e "$_key=$_val")
      fi
      ;;
  esac
done < <(env)

docker_cmd+=("$ZYGOTE_IMAGE")
# Explicit command: the image's baked CMD is what the image was built with
# (Stage E rebuilds with ``looseleaf_backend.zygote``); pass ours so a
# pre-rebuild image (its CMD names the marimo module) runs the mounted
# ``looseleaf_backend`` from PROJECT_ROOT instead.
read -r -a _zygote_cmd <<< "${ZYGOTE_CMD:-python3 -m looseleaf_backend.zygote}"
docker_cmd+=("${_zygote_cmd[@]}")
"${docker_cmd[@]}" >/dev/null
docker logs -f "$ZYGOTE_CONTAINER_NAME" >"$LOGDIR/zygote.log" 2>&1 &
wait_for_port 127.0.0.1 "$ZYGOTE_PORT" "Zygote" 30
echo "Zygote up on 127.0.0.1:$ZYGOTE_PORT (host_id=$LOOSELEAF_HOST_ID)"
