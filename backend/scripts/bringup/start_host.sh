#!/usr/bin/env bash
# One-shot bringup for any host in the cluster.
#
# Reads this host's entry from config/cluster.json (via
# _load_cluster_env.sh) and decides what to start based on its
# ``roles``:
#
#   server role  -> start_server_services.sh  (Redis + Ray head + looseleaf-server)
#   non-server   -> start_raylet.sh           (local raylet joining the cluster)
#   gpu role     -> start_zygote.sh           (GPU worker fork parent)
#   cpu role     -> start_cpu_agent.sh        (HostAgent: heartbeat + on-demand
#                                              CPU worker spawn HTTP RPC)
#
# Combinations:
#   server + gpu + cpu  (single-host dev):  server_services, zygote, cpu_agent
#   server + gpu        (head + GPU):       server_services, zygote
#   server + cpu        (head + CPU):       server_services, cpu_agent
#   gpu                 (worker-only GPU):  raylet, zygote
#   cpu                 (worker-only CPU):  raylet, cpu_agent
#   gpu + cpu           (mixed worker):     raylet, zygote, cpu_agent
#
# Host-level setup (CPU governor, sudo hugepages mount, shared path
# env) is done HERE before any role script runs, so role scripts stay
# focused on their single concern.
#
# Usage:
#   bash scripts/bringup/start_host.sh           # bring up
#   bash scripts/bringup/start_host.sh --stop    # tear down + wipe state
#
# --stop is THIS host only (no ssh fan-out). It stops all services AND
# wipes on-disk state so the next start is clean:
#   - server host: FLUSHDB on Redis, then rm $PROJECT_ROOT/dump.rdb so
#     Redis can't resurrect state from the RDB snapshot on next start
#   - every host: rm contents of $LOOSELEAF_CHECKPOINT_ARENA_DIR,
#     $LOOSELEAF_CHECKPOINT_SESSION_DIR, $RAY_TMPDIR (mount points
#     preserved — hugetlbfs can't be recreated by mkdir)
#   - $LOGDIR is NOT touched (keep logs around for post-mortem debug)
#
# Config files required:
#   config/cluster.json  — topology (same on every host)
#   config/host.json     — optional; supplies host_id + port/device
#                          layout for this machine
#
# Prerequisite: scripts/bringup/ensure_cluster_config.sh has been run
# (or the two JSONs have been hand-placed).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

. "$SCRIPT_DIR/_load_cluster_env.sh"

if [ -z "${LOOSELEAF_HOST_ID:-}" ]; then
    echo "ERROR: could not resolve host_id from config/ — see above." >&2
    exit 1
fi

# Single source of truth for shared host-level path env. Sourced
# BEFORE any role script so its exports propagate via the inherited
# environment into every child process (including raylet → Ray
# actors). See _paths_env.sh for why this is centralised.
. "$SCRIPT_DIR/_paths_env.sh"

# Extract the role list for this host from cluster.json.
MY_ROLES="$(python3 - "$LOOSELEAF_CLUSTER_CONFIG" "$LOOSELEAF_HOST_ID" <<'PYEOF'
import json, sys
cluster_path, my_id = sys.argv[1], sys.argv[2]
with open(cluster_path) as f:
    cluster = json.load(f)
for h in cluster.get("hosts", []):
    if h["host_id"] == my_id:
        print(" ".join(h.get("roles") or []))
        break
else:
    sys.exit(f"host_id {my_id!r} not found in cluster.json")
PYEOF
)"

IS_SERVER=0
HAS_GPU=0
HAS_CPU=0
for role in $MY_ROLES; do
    case "$role" in
        server) IS_SERVER=1 ;;
        gpu)    HAS_GPU=1  ;;
        cpu)    HAS_CPU=1  ;;
        *) echo "  [warn] unknown role '$role' in cluster.json; ignoring" >&2 ;;
    esac
done

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
LOGDIR="${LOGDIR:-$PROJECT_ROOT/logs}"
RAY_TMPDIR="${RAY_TMPDIR:-$HOME/tmp/ray}"
mkdir -p "$LOGDIR"

# Three-plane log routing exports. start_zygote.sh /
# start_cpu_agent.sh / start_looseleaf_server.sh inherit these via the
# shell env. Inside the zygote / CPU containers the values are also
# passed via ``-e`` (those scripts pin them explicitly so they're
# resilient if invoked outside of start_host.sh too).
export LOGDIR
export LOOSELEAF_LOG_DIR="$LOGDIR"
export RAY_BACKEND_LOG_LEVEL="${RAY_BACKEND_LOG_LEVEL:-warning}"

# Truncate the two plane log files at bringup time so each cluster
# start gets a fresh log. Done HERE (top-level orchestrator) and not
# inside _log.py: ``_open_plane_fds()`` runs again in every forked
# child, so ``mode="w"`` there would let a late-forking child clobber
# earlier processes' entries. Truncating once at bringup + opening
# with ``mode="a"`` everywhere is the only race-free split.
: > "$LOGDIR/data.log"
: > "$LOGDIR/control.log"

# --------------------------------------------------------------
# Host-level setup: applied once per host regardless of role.
# --------------------------------------------------------------

# Hugepages: nr_hugepages reservation + hugetlbfs mount. Owned by
# start_host.sh because it's a host-level resource that all role
# scripts depend on but none of them owns.
#
# Auto-sizing: when HUGEPAGES_GB is unset, take it from
# ``host.json::arena_pool.size_gib`` plus a small slack so the host
# pool's ftruncate + a transient per-worker reservation both fit.
# Override via ``HUGEPAGES_GB=...`` for manual sizing.
AUTO_CONFIGURE_MEMORY="${AUTO_CONFIGURE_MEMORY:-0}"
_HOST_CONFIG_PATH="${LOOSELEAF_HOST_CONFIG:-$PROJECT_ROOT/config/host.json}"
if [ -z "${HUGEPAGES_GB:-}" ] && [ -f "$_HOST_CONFIG_PATH" ] && command -v jq >/dev/null 2>&1; then
    _pool_size_gib_for_hp=$(jq -r '.arena_pool.size_gib // 0' "$_HOST_CONFIG_PATH" 2>/dev/null || echo 0)
    if [ -n "$_pool_size_gib_for_hp" ] && [ "$_pool_size_gib_for_hp" -gt 0 ]; then
        # 25% slack covers boot-time prefault transients + small
        # per-worker hugetlbfs allocations (e.g. /dev/shm/looseleaf_ckpt).
        HUGEPAGES_GB=$(( _pool_size_gib_for_hp * 5 / 4 ))
        echo "  Auto-sized HUGEPAGES_GB=$HUGEPAGES_GB (arena_pool.size_gib=${_pool_size_gib_for_hp} × 1.25)"
    fi
fi
HUGEPAGES_GB="${HUGEPAGES_GB:-64}"
# Sanity: cap at 70% of physical RAM to avoid OOM-killing the host.
_phys_ram_gb=$(awk '/MemTotal/{print int($2/1048576)}' /proc/meminfo 2>/dev/null || echo 0)
if [ "$_phys_ram_gb" -gt 0 ] && [ "$HUGEPAGES_GB" -gt $(( _phys_ram_gb * 7 / 10 )) ]; then
    echo "  WARNING: HUGEPAGES_GB=$HUGEPAGES_GB exceeds 70% of physical RAM (${_phys_ram_gb}GB). Capping at 70%." >&2
    HUGEPAGES_GB=$(( _phys_ram_gb * 7 / 10 ))
fi
SHM_SIZE="${SHM_SIZE:-32G}"
HUGEPAGES_NR=$((HUGEPAGES_GB * 1024 / 2))  # 2MB per page

# --------------------------------------------------------------
# Arena pool (ARENA_POOL_DESIGN.md). When ``host.json`` declares an
# ``arena_pool`` block, translate it to env vars + flip the enable
# flag so the ArenaOwnerActor opens + prefaults the host-wide pool
# at startup.
# --------------------------------------------------------------
if [ -f "$_HOST_CONFIG_PATH" ] && command -v jq >/dev/null 2>&1; then
    _pool_path=$(jq -r '.arena_pool.path // empty' "$_HOST_CONFIG_PATH" 2>/dev/null)
    _pool_size_gib=$(jq -r '.arena_pool.size_gib // empty' "$_HOST_CONFIG_PATH" 2>/dev/null)
    if [ -n "$_pool_path" ] && [ -n "$_pool_size_gib" ]; then
        export LOOSELEAF_ARENA_POOL_PATH="$_pool_path"
        export LOOSELEAF_ARENA_POOL_SIZE_GIB="$_pool_size_gib"
        echo "  Arena pool: $LOOSELEAF_ARENA_POOL_PATH (${LOOSELEAF_ARENA_POOL_SIZE_GIB} GiB) — from host.json"
    fi
fi
# If hugepages auto-sizing didn't account for the pool, warn — actor
# boot will fail later (mmap returns ENOMEM) if HUGEPAGES_GB <
# LOOSELEAF_ARENA_POOL_SIZE_GIB.
if [ "$HUGEPAGES_GB" -lt "${LOOSELEAF_ARENA_POOL_SIZE_GIB:-64}" ]; then
    echo "  WARNING: HUGEPAGES_GB=$HUGEPAGES_GB < arena pool ${LOOSELEAF_ARENA_POOL_SIZE_GIB} GiB; pool ftruncate may fail." >&2
fi

configure_hugepages() {
    if [ "$AUTO_CONFIGURE_MEMORY" != "1" ]; then
        echo "  AUTO_CONFIGURE_MEMORY=0; skipping hugepages reservation/mount"
        return 0
    fi
    local current_hp
    current_hp=$(cat /proc/sys/vm/nr_hugepages 2>/dev/null || echo 0)
    if [ "$current_hp" -lt "$HUGEPAGES_NR" ]; then
        echo "  Reserving ${HUGEPAGES_GB}GB huge pages + ${SHM_SIZE} /dev/shm"
        sudo sh -c "echo $HUGEPAGES_NR > /proc/sys/vm/nr_hugepages" 2>/dev/null || true
        sudo mount -o remount,size=$SHM_SIZE /dev/shm 2>/dev/null || true
    fi
    if ! mountpoint -q "$HUGEPAGE_MOUNT" 2>/dev/null; then
        sudo mkdir -p "$HUGEPAGE_MOUNT"
        # mode=0777 + uid/gid=this user so role scripts (and the
        # ArenaOwnerActor running as the host's raylet uid) can create
        # per-session subdirs without sudo. Without this, only root-in-
        # container writers could create subdirs and host-side cross-
        # host pulls would PermissionError on the ftruncate.
        sudo mount -t hugetlbfs \
            -o uid=$(id -u),gid=$(id -g),mode=0777 \
            none "$HUGEPAGE_MOUNT" 2>/dev/null || true
    fi
    # Same problem on /dev/shm/looseleaf_ckpt: docker containers create
    # it as root, then host-side processes can't write. Force it to
    # 1777 so any user can mkdir per-session subdirs.
    if [ -d "$LOOSELEAF_CHECKPOINT_SESSION_DIR" ]; then
        sudo chmod 1777 "$LOOSELEAF_CHECKPOINT_SESSION_DIR" 2>/dev/null || true
    fi
    if [ -d "$LOOSELEAF_CHECKPOINT_ARENA_DIR" ]; then
        sudo chmod 1777 "$LOOSELEAF_CHECKPOINT_ARENA_DIR" 2>/dev/null || true
    fi
}

# CPU frequency governor — performance pins all cores at max
# frequency. schedutil (Linux default) ramps slowly under load and
# adds 200-300 ms tail latency to the first burst of pickle.loads /
# find_class in a freshly-forked GPU worker (see
# CHECKPOINT_OPTIMIZATION_TODO.md F1). performance makes unpickle
# latency deterministic on every host (zygote/CPU workers also run
# on workers).
AUTO_CONFIGURE_CPU_GOVERNOR="${AUTO_CONFIGURE_CPU_GOVERNOR:-1}"
GOVERNOR_STATE_FILE="$LOGDIR/.cpu_governor_backup"

configure_cpu_governor_performance() {
    local sysfs="/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"
    if [ ! -r "$sysfs" ]; then
        echo "  cpufreq unavailable (no $sysfs); skipping governor change"
        return 0
    fi
    local current
    current="$(cat "$sysfs")"
    if [ "$current" = "performance" ]; then
        echo "  CPU governor already 'performance'; nothing to do"
        return 0
    fi
    : > "$GOVERNOR_STATE_FILE"
    for f in /sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_governor; do
        [ -r "$f" ] || continue
        local cpu
        cpu="$(echo "$f" | sed -E 's|.*/(cpu[0-9]+)/.*|\1|')"
        echo "$cpu $(cat "$f")" >> "$GOVERNOR_STATE_FILE"
    done
    echo "  Setting CPU governor: $current -> performance (saved $GOVERNOR_STATE_FILE)"
    if ! echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor >/dev/null 2>&1; then
        echo "  ! sudo failed; leaving governor at '$current' (expect higher unpickle tail latency)"
        rm -f "$GOVERNOR_STATE_FILE"
        return 0
    fi
    local now
    now="$(cat "$sysfs")"
    echo "  ✓ governor now '$now' (cpu0 freq: $(($(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq)/1000))MHz)"
}

restore_cpu_governor() {
    if [ ! -s "$GOVERNOR_STATE_FILE" ]; then
        return 0
    fi
    echo "  Restoring CPU governors from $GOVERNOR_STATE_FILE"
    local restored=0
    while read -r cpu prev; do
        [ -z "$cpu" ] && continue
        local target="/sys/devices/system/cpu/$cpu/cpufreq/scaling_governor"
        if echo "$prev" | sudo tee "$target" >/dev/null 2>&1; then
            restored=$((restored + 1))
        fi
    done < "$GOVERNOR_STATE_FILE"
    echo "  ✓ restored $restored CPUs"
    rm -f "$GOVERNOR_STATE_FILE"
}

# --------------------------------------------------------------
# --stop: stop services in reverse order, then wipe on-disk state.
# --------------------------------------------------------------
if [ "${1:-}" = "--stop" ]; then
    echo "Stopping host $LOOSELEAF_HOST_ID (roles: $MY_ROLES)"

    # FLUSHDB BEFORE Redis shutdown so the in-memory state is gone
    # when shutdown runs. ``shutdown nosave`` alone doesn't clear an
    # existing RDB snapshot, so we also rm dump.rdb after shutdown.
    if [ "$IS_SERVER" -eq 1 ]; then
        redis-cli -h "${REDIS_HOST:-127.0.0.1}" -p "${REDIS_PORT:-6379}" \
            FLUSHDB >/dev/null 2>&1 \
            && echo "  flushed Redis DB" \
            || echo "  (Redis already down; skipped FLUSHDB)"
    fi

    [ "$IS_SERVER" -eq 1 ] && bash "$SCRIPT_DIR/start_frontend.sh" --stop || true
    [ "$HAS_CPU" -eq 1 ] && bash "$SCRIPT_DIR/start_cpu_agent.sh" --stop || true
    [ "$HAS_GPU" -eq 1 ] && bash "$SCRIPT_DIR/start_zygote.sh" --stop || true
    if [ "$IS_SERVER" -eq 1 ]; then
        # Server-side teardown: looseleaf-server + Ray head + Redis. The
        # services are independent processes, so we just stop each.
        # No call out to a per-service stop script — bringup is via
        # start_server_services.sh, teardown stays inline here so the
        # full order of operations lives in one place.
        echo "  Stopping looseleaf-server, Ray head, Redis..."
        pkill -f "uvicorn looseleaf_backend.server:app.*--port ${LOOSELEAF_SERVER_PORT:-2718}" 2>/dev/null || true
        ray stop 2>/dev/null || true
        redis-cli -h "${REDIS_HOST:-127.0.0.1}" -p "${REDIS_PORT:-6379}" \
            shutdown nosave 2>/dev/null || true
    else
        bash "$SCRIPT_DIR/start_raylet.sh" --stop || true
    fi

    # Wipe on-disk state that would otherwise resurrect on next start.
    # Mount points themselves are preserved — hugetlbfs can't be
    # recreated by mkdir, so never ``rm -rf`` the root of $ARENA_DIR.
    for d in "$LOOSELEAF_CHECKPOINT_ARENA_DIR" \
             "$LOOSELEAF_CHECKPOINT_SESSION_DIR" \
             "$RAY_TMPDIR"; do
        if [ -d "$d" ]; then
            find "$d" -mindepth 1 -delete 2>/dev/null || true
            echo "  cleaned $d"
        fi
    done
    if [ "$IS_SERVER" -eq 1 ]; then
        # Redis RDB lives in the shell's cwd at start;
        # start_server_services.sh cd's to $PROJECT_ROOT so dump.rdb
        # lands there.
        if [ -f "$PROJECT_ROOT/dump.rdb" ]; then
            rm -f "$PROJECT_ROOT/dump.rdb" \
                && echo "  removed $PROJECT_ROOT/dump.rdb"
        fi
    fi

    if [ "$AUTO_CONFIGURE_CPU_GOVERNOR" = "1" ]; then
        restore_cpu_governor
    fi

    # $LOGDIR intentionally NOT touched — keep logs around for post-mortem.
    exit 0
fi

# --------------------------------------------------------------
# Bring-up
# --------------------------------------------------------------
echo "Bringing up host $LOOSELEAF_HOST_ID (roles: $MY_ROLES)"
echo "  cluster:  $LOOSELEAF_CLUSTER_CONFIG"
echo "  host:     $LOOSELEAF_HOST_CONFIG"
echo "  ray head: $RAY_HEAD_ADDRESS"
echo "  redis:    $REDIS_HOST"
echo "  arena:    $LOOSELEAF_CHECKPOINT_ARENA_DIR"
echo "  session:  $LOOSELEAF_CHECKPOINT_SESSION_DIR"
echo ""

echo "=== Hugepages + checkpoint dirs (host-level) ==="
configure_hugepages
echo ""

if [ "$AUTO_CONFIGURE_CPU_GOVERNOR" = "1" ]; then
    echo "=== CPU governor (host-level) ==="
    configure_cpu_governor_performance
    echo ""
fi

if [ "$IS_SERVER" -eq 1 ]; then
    echo "=== Server services (Redis + Ray head + looseleaf-server) ==="
    bash "$SCRIPT_DIR/start_server_services.sh"
    echo ""
    echo "=== Frontend (looseleaf-jupyter-server + lite static site) ==="
    bash "$SCRIPT_DIR/start_frontend.sh"
else
    echo "=== Ray raylet ==="
    bash "$SCRIPT_DIR/start_raylet.sh"
fi

if [ "$HAS_GPU" -eq 1 ]; then
    echo ""
    echo "=== Zygote (GPU worker fork parent) ==="
    bash "$SCRIPT_DIR/start_zygote.sh"
fi

if [ "$HAS_CPU" -eq 1 ]; then
    echo ""
    echo "=== CPU agent (heartbeat + on-demand spawn) ==="
    bash "$SCRIPT_DIR/start_cpu_agent.sh"
fi

# Each host RPUSHes its own gpu.devices / cpu.worker_ports into Redis
# so PlacementService.place_*'s capacity filter can see this host.
# Without this, the first GPU/CPU dispatch fails because LLEN of the
# devices/ports list is 0 — placement runs BEFORE acquire's lazy
# init, classic chicken-and-egg.
echo ""
echo "=== Initializing this host's pool capacity in Redis ==="
python3 - <<PYEOF
import os, sys
os.environ["LOOSELEAF_CLUSTER_CONFIG"] = (
    "${LOOSELEAF_CLUSTER_CONFIG}"
)
os.environ["LOOSELEAF_HOST_CONFIG"] = (
    "${LOOSELEAF_HOST_CONFIG}"
)
os.environ["LOOSELEAF_HOST_ID"] = "${LOOSELEAF_HOST_ID}"
from looseleaf_backend import host_registry

my_host_id = "${LOOSELEAF_HOST_ID}"
ok = []
err = []
for kind, reg in (
    ("cpu", host_registry.get_cpu_registry()),
    ("gpu", host_registry.get_gpu_registry()),
):
    if my_host_id not in reg.all_hosts():
        continue
    try:
        pool = reg.for_host(my_host_id)
        pool.initialize_pool()
        # Batch 2 Phase D: bringup is the quiescent moment — repair the
        # free-list accounting (expected from host.json minus in-use)
        # so drift from a previous epoch (crash-leaked entries,
        # double releases, config changes) never compounds.
        res = pool.reconcile_pool()
        if not res.get("skipped"):
            print(f"  reconciled {kind}: {res}")
        ok.append(kind)
    except Exception as exc:
        err.append(f"{kind}: {exc}")
if ok:
    print(f"  initialized: {ok}")
elif err:
    print("  initialized: (none — all attempts errored, see WARN below)")
else:
    print("  initialized: (this host has no cpu/gpu role)")
if err:
    for line in err:
        print(f"  WARN: {line}", file=sys.stderr)
PYEOF

# --------------------------------------------------------------
# Verification gate: bringup must not report success while any
# service is down or the pool is broken. verify_host.sh exits with
# the number of failed checks; propagate that as our exit code.
# --------------------------------------------------------------
echo ""
echo "=== Verifying host (verify_host.sh) ==="
if bash "$SCRIPT_DIR/verify_host.sh"; then
    echo ""
    echo "Host $LOOSELEAF_HOST_ID ready."
else
    rc=$?
    echo ""
    echo "ERROR: host $LOOSELEAF_HOST_ID came up but FAILED verification ($rc check(s))." >&2
    echo "  Services may be partially running — inspect the ✗ lines above," >&2
    echo "  fix, then re-run: bash $SCRIPT_DIR/verify_host.sh" >&2
    exit "$rc"
fi
