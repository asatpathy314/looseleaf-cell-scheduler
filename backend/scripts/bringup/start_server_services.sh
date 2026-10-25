#!/usr/bin/env bash
# Server-only services bundle: Redis + Ray head + looseleaf-server.
#
# Called by start_host.sh when this host carries the ``server`` role.
# Worker-side processes (raylet, zygote, cpu_agent) are started by
# their own role scripts — start_host.sh dispatches each independently.
#
# This script is intentionally a thin "bring up the three glue
# services" wrapper. It does NOT handle:
#   - host-level setup (CPU governor, hugepages mount, sudo) — that
#     lives in start_host.sh and runs once before any role script
#   - tear-down — start_host.sh --stop owns the full lifecycle and
#     stops redis / ray / looseleaf-server inline
#
# Path env (HUGEPAGE_MOUNT, LOOSELEAF_CHECKPOINT_ARENA_DIR,
# LOOSELEAF_CHECKPOINT_SESSION_DIR) MUST be set + exported by the caller
# (``_paths_env.sh``). The Ray head process inherits those exports
# into the raylet, which inherits them into every actor / worker on
# this node, including the host's ArenaOwnerActor — without this the
# server-host actor falls back to defaults and disagrees with worker
# hosts about where ``arena.bin`` / ``oob_arena.bin`` live, breaking
# cross-host OOB pulls.
#
# Standalone usage (debug, single-host dev):
#   . scripts/serverless/bringup/_paths_env.sh
#   bash scripts/serverless/bringup/start_server_services.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
cd "$PROJECT_ROOT"

# Cluster identity (LOOSELEAF_HOST_ID, REDIS_HOST,
# RAY_HEAD_ADDRESS, ...). Idempotent — re-sourced for standalone runs;
# inherited from start_host.sh otherwise.
. "$SCRIPT_DIR/_load_cluster_env.sh"

# Shared path env (HUGEPAGE_MOUNT, LOOSELEAF_CHECKPOINT_ARENA_DIR,
# LOOSELEAF_CHECKPOINT_SESSION_DIR). Must be sourced for standalone runs;
# already in the env when called from start_host.sh.
. "$SCRIPT_DIR/_paths_env.sh"

LOGDIR="${LOGDIR:-$PROJECT_ROOT/logs}"
REDIS_HOST="${REDIS_HOST:-127.0.0.1}"
REDIS_PORT="${REDIS_PORT:-6379}"
DOCKER_HOST_IP="${DOCKER_HOST_IP:-172.17.0.1}"
RAY_PORT="${RAY_PORT:-6380}"
LOOSELEAF_SERVER_PORT="${LOOSELEAF_SERVER_PORT:-2718}"

# Ray creates a unix domain socket at
# $RAY_TMPDIR/ray/session_<ts>/sockets/plasma_store, bounded by the
# AF_UNIX 107-byte path limit. Default to a short user-level path so
# deeply nested PROJECT_ROOTs do not trigger
# "AF_UNIX path length cannot exceed 107 bytes" at ray start.
RAY_TMPDIR="${RAY_TMPDIR:-$HOME/tmp/ray}"

mkdir -p "$LOGDIR" "$RAY_TMPDIR"
mkdir -p "$LOOSELEAF_CHECKPOINT_ARENA_DIR" 2>/dev/null || true
mkdir -p "$LOOSELEAF_CHECKPOINT_SESSION_DIR" 2>/dev/null || true

NO_RAY=0
for arg in "$@"; do
  case "$arg" in
    --no-ray) NO_RAY=1 ;;
  esac
done

wait_for_port() {
  local host=$1 port=$2 name=$3 timeout=${4:-15}
  for _ in $(seq 1 "$timeout"); do
    if nc -z "$host" "$port" 2>/dev/null; then
      echo "  ✓ $name ready ($host:$port)"
      return 0
    fi
    sleep 1
  done
  echo "  ✗ $name failed to start on $host:$port"
  return 1
}

echo "[1/3] Redis"
if nc -z "$REDIS_HOST" "$REDIS_PORT" 2>/dev/null; then
  echo "  Redis already running"
else
  redis-server \
    --port "$REDIS_PORT" \
    --daemonize yes \
    --logfile "$LOGDIR/redis.log" \
    --protected-mode no
  wait_for_port "$REDIS_HOST" "$REDIS_PORT" "Redis"
fi
redis-cli -h "$REDIS_HOST" -p "$REDIS_PORT" \
    CONFIG SET protected-mode no >/dev/null 2>&1 || true

echo "[2/3] Ray head"
if [ "$NO_RAY" -eq 1 ]; then
  echo "  Skipping Ray (--no-ray)"
elif nc -z "$DOCKER_HOST_IP" "$RAY_PORT" 2>/dev/null || \
     nc -z 127.0.0.1 "$RAY_PORT" 2>/dev/null; then
  echo "  Ray head already running"
else
  echo "  Starting Ray head node..."
  # Advertise this host's resource label so its ArenaOwnerActor (lazy-
  # created on first use) can be pinned to the server's own raylet.
  # Without this the actor fails to schedule on a single-host deployment
  # where server == GPU host.
  : "${LOOSELEAF_HOST_ID:=local}"
  ray_resources="{\"host_${LOOSELEAF_HOST_ID}\": 1}"
  # Path env MUST already be exported (via _paths_env.sh) so it lands
  # in the raylet → ArenaOwnerActor environment. See the file header.
  RAY_TMPDIR="$RAY_TMPDIR" ray start \
    --head \
    --port="$RAY_PORT" \
    --node-ip-address="$DOCKER_HOST_IP" \
    --resources="$ray_resources" \
    >"$LOGDIR/ray.log" 2>&1
  wait_for_port "$DOCKER_HOST_IP" "$RAY_PORT" "Ray head" 20
fi

# Eagerly create THIS host's ArenaOwnerActor — same as start_raylet.sh
# does for worker hosts. Without this, the server's ``arena_owner_*``
# is created lazily by whoever calls it first; if the first caller is
# a foreign actor (iad0 actor calling _get_actor_handle('gpu-iad1')
# inside prefetch_oob_closure), the new worker on this host inherits
# the foreign actor's runtime context and Python ImportErrors out on
# ``looseleaf_backend.arena_actor`` — see _warm_arena_actor.sh.
RAY_HEAD_ADDRESS="${RAY_HEAD_ADDRESS:-$DOCKER_HOST_IP:$RAY_PORT}" \
. "$SCRIPT_DIR/_warm_arena_actor.sh"

echo "[3/3] LooseLeaf server"
if nc -z 127.0.0.1 "$LOOSELEAF_SERVER_PORT" 2>/dev/null; then
  echo "  LooseLeaf server already running on port $LOOSELEAF_SERVER_PORT"
else
  echo "  Starting LooseLeaf server..."
  bash "$SCRIPT_DIR/start_looseleaf_server.sh" \
      >"$LOGDIR/looseleaf_server.log" 2>&1 &
  wait_for_port 127.0.0.1 "$LOOSELEAF_SERVER_PORT" "LooseLeaf server" 20
fi

echo ""
echo "========================================="
echo " Server services ready"
echo "========================================="
echo " Redis:     $REDIS_HOST:$REDIS_PORT"
[ "$NO_RAY" -eq 0 ] && echo " Ray head:  $DOCKER_HOST_IP:$RAY_PORT"
echo " LooseLeaf:    127.0.0.1:$LOOSELEAF_SERVER_PORT"
echo " arena:     $LOOSELEAF_CHECKPOINT_ARENA_DIR"
echo " session:   $LOOSELEAF_CHECKPOINT_SESSION_DIR"
echo ""
echo " Logs:      $LOGDIR/"
echo "========================================="
