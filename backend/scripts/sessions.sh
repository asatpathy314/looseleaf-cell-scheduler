#!/usr/bin/env bash
# LooseLeaf session admin: list / delete backend sessions.
#
#   scripts/sessions.sh list            # show sessions (sid / device / idle)
#   scripts/sessions.sh del <sid>       # tear down one session (worker release + key sweep)
#   scripts/sessions.sh clean-all       # tear down ALL sessions (only when no tab is open!)
#
# Env overrides: SERVER (default http://127.0.0.1:2718), REDIS_CTR (default looseleaf-redis).
set -euo pipefail
SERVER="${SERVER:-http://127.0.0.1:2718}"
REDIS_CTR="${REDIS_CTR:-looseleaf-redis}"
rc() { docker exec "$REDIS_CTR" redis-cli "$@" 2>/dev/null; }

# All known sids = GPU host session set ∪ any sid appearing in a session key.
all_sids() {
  { rc SMEMBERS looseleaf:gpu:host:local:sessions
    rc --scan --pattern '*:session:*' | sed -E 's|.*:session:([^:]+)(:.*)?$|\1|'
  } | grep -vE '^$' | sort -u
}

del_one() {
  local sid="$1"
  curl -s -m30 -X DELETE "$SERVER/sessions/$sid" -H "X-LooseLeaf-Session: $sid" >/dev/null || true
  # sweep any remnant keys the fan-out missed (e.g. stray :reserved)
  rc --scan --pattern "*$sid*" | while read -r k; do [ -n "$k" ] && rc DEL "$k" >/dev/null; done
  echo "  deleted $sid"
}

case "${1:-list}" in
  list)
    now=$(python3 -c 'import time;print(int(time.time()))')
    printf "%-34s %-8s %s\n" "SID" "DEVICE" "IDLE"
    all_sids | while read -r sid; do
      la=$(rc GET "looseleaf:gpu:session:$sid:last_access_at")
      dev=$(rc GET "looseleaf:gpu:session:$sid:device")
      age=$(awk -v n="$now" -v l="${la:-0}" 'BEGIN{printf "%d", n-(l+0)}')
      printf "  %-32s %-8s %ss\n" "$sid" "${dev:-–}" "$age"
    done
    ;;
  del)
    [ -n "${2:-}" ] || { echo "usage: sessions.sh del <sid>" >&2; exit 1; }
    del_one "$2"
    ;;
  clean-all)
    echo "Tearing down ALL sessions..."
    all_sids | while read -r sid; do del_one "$sid"; done
    echo "done."
    ;;
  reset-pool)
    # Recover from "no GPU host available": tear down every session, then
    # force-repopulate the device/port free-lists to the full host config.
    # Safe ONLY when no cell is mid-run (all workers idle). initialize_pool
    # is guarded by pool:initialized, so a drained free-list never self-heals
    # without this explicit reset.
    echo "Tearing down ALL sessions..."
    all_sids | while read -r sid; do del_one "$sid"; done
    echo "Repopulating GPU device/port pool..."
    ROOT="$(cd "$(dirname "$0")/.." && pwd)"
    LOOSELEAF_CLUSTER_CONFIG="$ROOT/config/cluster.json" \
    LOOSELEAF_HOST_CONFIG="$ROOT/config/host.json" \
    LOOSELEAF_HOST_ID=local python3 - <<'PY'
from looseleaf_backend import host_registry
pool = host_registry.get_gpu_registry().for_host("local")
r = pool._redis
r.delete(pool._init_key(), pool._available_device_key(), pool._available_port_key())
for k in r.scan_iter("looseleaf:gpu:host:local:container:*"):
    r.delete(k)
r.delete("looseleaf:gpu:host:local:pool:all")
pool.initialize_pool()
print("  devices=%r ports=%r free_gpu=%d" % (
    r.lrange(pool._available_device_key(),0,-1),
    r.lrange(pool._available_port_key(),0,-1), pool.free_gpu_count()))
PY
    echo "done."
    ;;
  *) echo "usage: sessions.sh {list|del <sid>|clean-all|reset-pool}" >&2; exit 1 ;;
esac
