#!/usr/bin/env bash
# Ensure a serverless cluster config JSON exists.
#
# Writes a single-host default config to the target paths if they do
# not already exist. For multi-host deployments, write the files by
# hand; see scripts/bringup/templates/ for examples.
#
# Env overrides:
#   CLUSTER_CONFIG     path to the cluster.json (default: config/cluster.json)
#   HOST_CONFIG        path to the host.json (default: config/host.json)
#   HOST_ID            host identifier for this machine (default: "local")
#   FQDN               routable address of this machine
#                      (default: $(hostname -I | awk '{print $1}') or 127.0.0.1)
#   ZYGOTE_PORT        GPU zygote control plane port (default: 8999)
#   HOST_AGENT_PORT    HostAgent HTTP port (default: 8097)
#   GPU_DEVICES        CSV of GPU device IDs (default: 0)
#   GPU_WORKER_PORTS   CSV of GPU worker ports (default: 9000,9001)
#   CPU_WORKER_PORTS   CSV of CPU worker ports (default: 9100,9101,9102,9103)
#   ARENA_POOL_PATH    hugetlbfs pool file (default: /mnt/hugepages/global_pool.bin)
#   ARENA_POOL_SIZE_GIB  pool size in GiB (default: 64)
#
# Usage:
#   bash scripts/bringup/ensure_cluster_config.sh
#   CLUSTER_CONFIG=/etc/looseleaf/cluster.json HOST_ID=gpu-a \
#       bash scripts/bringup/ensure_cluster_config.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"

CLUSTER_CONFIG="${CLUSTER_CONFIG:-$PROJECT_ROOT/config/cluster.json}"
HOST_ID="${HOST_ID:-local}"

# Detect a routable IP; fall back to 127.0.0.1 for pure-local dev.
if [ -z "${FQDN:-}" ]; then
    FQDN="$(hostname -I 2>/dev/null | awk '{print $1}' || true)"
    FQDN="${FQDN:-127.0.0.1}"
fi

ZYGOTE_PORT="${ZYGOTE_PORT:-8999}"
HOST_AGENT_PORT="${HOST_AGENT_PORT:-8097}"
GPU_DEVICES="${GPU_DEVICES:-0}"
GPU_WORKER_PORTS="${GPU_WORKER_PORTS:-9000,9001}"
CPU_WORKER_PORTS="${CPU_WORKER_PORTS:-9100,9101,9102,9103}"
ARENA_POOL_PATH="${ARENA_POOL_PATH:-/mnt/hugepages/global_pool.bin}"
ARENA_POOL_SIZE_GIB="${ARENA_POOL_SIZE_GIB:-64}"
HOST_CONFIG="${HOST_CONFIG:-$PROJECT_ROOT/config/host.json}"

# Idempotent per file: a deleted host.json is regenerated even when
# cluster.json survived (and vice versa).
if [ -f "$CLUSTER_CONFIG" ] && [ -f "$HOST_CONFIG" ]; then
    echo "Cluster config exists: $CLUSTER_CONFIG (unchanged)"
    echo "Host config exists:    $HOST_CONFIG (unchanged)"
    exit 0
fi

mkdir -p "$(dirname "$CLUSTER_CONFIG")"

# Convert CSV env vars into JSON arrays.
to_str_array() {
    local csv="$1"
    local out="["
    local first=1
    IFS=',' read -ra items <<< "$csv"
    for item in "${items[@]}"; do
        item="${item// /}"
        [ -z "$item" ] && continue
        [ $first -eq 1 ] || out+=", "
        out+="\"$item\""
        first=0
    done
    out+="]"
    echo "$out"
}

to_int_array() {
    local csv="$1"
    local out="["
    local first=1
    IFS=',' read -ra items <<< "$csv"
    for item in "${items[@]}"; do
        item="${item// /}"
        [ -z "$item" ] && continue
        [ $first -eq 1 ] || out+=", "
        out+="$item"
        first=0
    done
    out+="]"
    echo "$out"
}

GPU_DEVICES_JSON="$(to_str_array "$GPU_DEVICES")"
GPU_PORTS_JSON="$(to_int_array "$GPU_WORKER_PORTS")"
CPU_PORTS_JSON="$(to_int_array "$CPU_WORKER_PORTS")"

if [ ! -f "$CLUSTER_CONFIG" ]; then
cat > "$CLUSTER_CONFIG" <<EOF
{
  "hosts": [
    {
      "host_id": "$HOST_ID",
      "fqdn": "$FQDN",
      "zygote_url": "http://$FQDN:$ZYGOTE_PORT",
      "host_agent_url": "http://$FQDN:$HOST_AGENT_PORT",
      "roles": ["server", "gpu", "cpu"]
    }
  ]
}
EOF
echo "Wrote cluster topology:       $CLUSTER_CONFIG"
else
echo "Cluster config exists:        $CLUSTER_CONFIG (unchanged)"
fi

# Per-machine host.json — ports/devices + the arena_pool block that
# start_host.sh translates into LOOSELEAF_ARENA_POOL_* env (the schema
# host_config.ArenaPoolConfig parses; without it the ArenaOwnerActor
# falls back to env/defaults).
if [ ! -f "$HOST_CONFIG" ]; then
mkdir -p "$(dirname "$HOST_CONFIG")"
cat > "$HOST_CONFIG" <<EOF
{
  "host_id": "$HOST_ID",
  "gpu": {
    "devices": $GPU_DEVICES_JSON,
    "container_port": 9000,
    "worker_ports": $GPU_PORTS_JSON
  },
  "cpu": {
    "container_port": 9100,
    "worker_ports": $CPU_PORTS_JSON
  },
  "arena_pool": {
    "path": "$ARENA_POOL_PATH",
    "size_gib": $ARENA_POOL_SIZE_GIB
  }
}
EOF
echo "Wrote per-host local config:  $HOST_CONFIG"
else
echo "Host config exists:           $HOST_CONFIG (unchanged)"
fi

echo "  host_id=$HOST_ID fqdn=$FQDN zygote=$ZYGOTE_PORT agent=$HOST_AGENT_PORT"
echo "  gpu_devices=$GPU_DEVICES gpu_ports=$GPU_WORKER_PORTS"
echo "  cpu_ports=$CPU_WORKER_PORTS"
echo "  arena_pool=$ARENA_POOL_PATH (${ARENA_POOL_SIZE_GIB} GiB)"
