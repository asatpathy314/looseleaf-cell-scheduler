#!/usr/bin/env bash
# Per-host Ray raylet bringup for **non-server** hosts.
#
# On the server host, the raylet is bundled with ``ray start --head`` in
# start_server_services.sh — do NOT run this there. On every other host (GPU,
# CPU, or both), run this once at boot so the local raylet can schedule
# this host's ArenaOwnerActor, pinned via custom resource
# ``host_${LOOSELEAF_HOST_ID}``.
#
# Why the actor needs to live on this host:
#   - GPU hosts: the actor reads OOB written by the same-host zygote's
#     GPU worker procs; remote readers pull via MSG_ZEROCOPY.
#   - CPU hosts (Phase 3): CPU cells can now produce OOB. The actor
#     reads OOB written by the same-host CPU worker containers; remote
#     readers (GPU on any host, another CPU host) pull via the same
#     MSG_ZEROCOPY path.
#
# --num-gpus is auto-derived from host.json ``gpu.devices`` length. If
# this host has no GPUs, --num-gpus=0 is passed so Ray won't try to
# schedule GPU actors here. Override with RAY_NODE_NUM_GPUS.
#
# Env:
#   LOOSELEAF_HOST_ID        resolved from config/ by _load_cluster_env.sh
#   RAY_HEAD_ADDRESS                 resolved from config/ by _load_cluster_env.sh
#   LOOSELEAF_RAY_NAMESPACE  optional — default "looseleaf"
#   RAY_NODE_NUM_CPUS                optional — override Ray's default
#   RAY_NODE_NUM_GPUS                optional — override host.json autodetect
#   HUGEPAGE_MOUNT                   optional — default /mnt/hugepages
#   LOOSELEAF_CHECKPOINT_ARENA_DIR      optional — exported to the raylet so its
#                                    actor workers see the same path the
#                                    containers write to (default
#                                    ${HUGEPAGE_MOUNT}/looseleaf_ckpt)
#   LOOSELEAF_CHECKPOINT_SESSION_DIR    optional — same (default /dev/shm/looseleaf_ckpt)
#
# Usage:
#   bash scripts/serverless/bringup/start_raylet.sh
#
# Stop:
#   bash scripts/serverless/bringup/start_raylet.sh --stop

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"

# Auto-derive host identity + cluster endpoints from config/.
. "$SCRIPT_DIR/_load_cluster_env.sh"

if [ -z "${LOOSELEAF_HOST_ID:-}" ]; then
    echo "ERROR: LOOSELEAF_HOST_ID is required" >&2
    exit 1
fi

# --stop: shut down local raylet via ray CLI.
if [ "${1:-}" = "--stop" ]; then
    echo "Stopping Ray raylet on host=$LOOSELEAF_HOST_ID..."
    ray stop --force >/dev/null 2>&1 || true
    echo "  done"
    exit 0
fi

if [ -z "${RAY_HEAD_ADDRESS:-}" ]; then
    echo "ERROR: RAY_HEAD_ADDRESS is required (e.g. 10.0.0.1:6380)" >&2
    exit 1
fi

RESOURCE_LABEL="host_${LOOSELEAF_HOST_ID}"
NUM_CPUS="${RAY_NODE_NUM_CPUS:-}"
NUM_GPUS="${RAY_NODE_NUM_GPUS:-}"

# Autodetect --num-gpus from host.json if caller didn't override. Empty
# result → let Ray decide (match default nvidia-smi detection). 0 → this
# host has no GPUs, advertise explicitly so Ray won't schedule GPU
# actors here.
if [ -z "$NUM_GPUS" ] && [ -f "$LOOSELEAF_HOST_CONFIG" ]; then
    NUM_GPUS="$(python3 - "$LOOSELEAF_HOST_CONFIG" <<'PYEOF'
import json, sys
try:
    with open(sys.argv[1]) as f:
        cfg = json.load(f)
except Exception:
    sys.exit(0)
gpu = cfg.get("gpu") or {}
# host.json may legitimately omit "gpu" on CPU-only hosts.
if "gpu" in cfg:
    print(len(gpu.get("devices") or []))
PYEOF
)"
fi

# Make the actor (spawned by the raylet as a worker proc) see the same
# arena / session paths the container workers on this host write to.
# Defaults + exports come from _paths_env.sh (sourced by start_host.sh
# before this script runs; sourced here as well so standalone debug
# usage still gets consistent values). Idempotent.
. "$SCRIPT_DIR/_paths_env.sh"
for d in "$LOOSELEAF_CHECKPOINT_ARENA_DIR" "$LOOSELEAF_CHECKPOINT_SESSION_DIR"; do
    if [ ! -d "$d" ]; then
        mkdir -p "$d" 2>/dev/null || {
            echo "  [warn] cannot create $d (not mounted?); actor may fail to serve OOB" >&2
        }
    fi
done

echo "Starting Ray raylet on host=$LOOSELEAF_HOST_ID"
echo "  head:     $RAY_HEAD_ADDRESS"
echo "  resource: {\"$RESOURCE_LABEL\": 1}"
echo "  arena:    $LOOSELEAF_CHECKPOINT_ARENA_DIR"
echo "  session:  $LOOSELEAF_CHECKPOINT_SESSION_DIR"
if [ -n "$NUM_GPUS" ]; then
    echo "  num_gpus: $NUM_GPUS"
fi

args=(
    "start"
    "--address=$RAY_HEAD_ADDRESS"
    "--resources={\"$RESOURCE_LABEL\": 1}"
)
if [ -n "$NUM_CPUS" ]; then
    args+=("--num-cpus=$NUM_CPUS")
fi
if [ -n "$NUM_GPUS" ]; then
    args+=("--num-gpus=$NUM_GPUS")
fi

ray "${args[@]}"

# Eagerly create this host's ArenaOwnerActor — see _warm_arena_actor.sh
# for the why (foreign-actor lazy create can fail with ImportError).
# Idempotent: if the actor already exists (e.g. raylet restart while
# head survived), get_arena_actor returns the existing handle.
echo ""
. "$SCRIPT_DIR/_warm_arena_actor.sh"

echo ""
echo "Done. Verify with:"
echo "  ray list nodes | grep $(hostname)"
echo "  ray list actors --filter name=arena_owner_$LOOSELEAF_HOST_ID"
