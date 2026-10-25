#!/usr/bin/env bash
# Post-bringup verification gate for one host.
#
# Called by start_host.sh after all role services are up; also runnable
# standalone at any time:
#
#   conda activate looseleaf31012
#   bash scripts/bringup/verify_host.sh
#
# Checks, role-aware (roles come from cluster.json):
#   all hosts   config files parse (cluster.json + host.json)
#               Redis reachable (PING via $LOOSELEAF_REDIS_URL)
#               Ray up locally (`ray status`)
#   arena_pool  pool file dir is hugetlbfs (unless VERIFY_ALLOW_NO_HUGETLBFS=1)
#   in host.json  ArenaOwnerActor: pool_info enabled + alloc/free round-trip
#   gpu role    zygote /health; GPU pool has available devices/ports in Redis
#   cpu role    host_agent /health; CPU pool has available ports in Redis
#   server role looseleaf-server /health + /metrics
#
# Exit code = number of failed checks. Every failure prints a one-line
# reason; bringup must NOT report success while any of these fail —
# the alternative is a "green" host whose first user cell explodes.
#
# Env:
#   VERIFY_HTTP_TIMEOUT_S    per-request timeout (default 5)
#   VERIFY_ZYGOTE_WAIT_S     retry window for zygote /health (default 90 —
#                            container start + package preload take time)
#   VERIFY_WAIT_S            retry window for the other HTTP checks (default 20)
#   VERIFY_ALLOW_NO_HUGETLBFS=1   downgrade the hugetlbfs check to a warning
#                            (single-host dev without a hugepage mount)

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"

. "$SCRIPT_DIR/_load_cluster_env.sh"
. "$SCRIPT_DIR/_paths_env.sh"

VERIFY_HTTP_TIMEOUT_S="${VERIFY_HTTP_TIMEOUT_S:-5}"
VERIFY_ZYGOTE_WAIT_S="${VERIFY_ZYGOTE_WAIT_S:-90}"
VERIFY_WAIT_S="${VERIFY_WAIT_S:-20}"

FAILURES=0
pass() { echo "  ✓ $1"; }
fail() { echo "  ✗ $1" >&2; FAILURES=$((FAILURES + 1)); }

# ---- this host's roles + service URLs from cluster.json ----------------
_host_meta="$(python3 - "$LOOSELEAF_CLUSTER_CONFIG" "$LOOSELEAF_HOST_ID" <<'PYEOF'
import json, sys
with open(sys.argv[1]) as f:
    cluster = json.load(f)
for h in cluster.get("hosts", []):
    if h["host_id"] == sys.argv[2]:
        print(" ".join(h.get("roles") or []))
        print(h.get("zygote_url") or "")
        print(h.get("host_agent_url") or "")
        break
else:
    sys.exit(f"host_id {sys.argv[2]!r} not found in cluster.json")
PYEOF
)" || { echo "  ✗ cluster.json: host_id $LOOSELEAF_HOST_ID not found" >&2; exit 1; }
MY_ROLES="$(sed -n 1p <<< "$_host_meta")"
ZYGOTE_URL="$(sed -n 2p <<< "$_host_meta")"
HOST_AGENT_URL="$(sed -n 3p <<< "$_host_meta")"

echo "Verifying host $LOOSELEAF_HOST_ID (roles: $MY_ROLES)"

# ---- helpers -----------------------------------------------------------

# http_ok <name> <url> <deadline_s> — GET until 200 or deadline.
http_ok() {
    local name="$1" url="$2" deadline="$3"
    if python3 - "$url" "$deadline" "$VERIFY_HTTP_TIMEOUT_S" <<'PYEOF'
import sys, time, urllib.request
url, deadline, timeout = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
t_end = time.monotonic() + deadline
last = None
while time.monotonic() < t_end:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            if r.status == 200:
                sys.exit(0)
            last = f"HTTP {r.status}"
    except Exception as exc:
        last = str(exc)
    time.sleep(1.0)
print(last or "no attempt", file=sys.stderr)
sys.exit(1)
PYEOF
    then pass "$name ($url)"
    else fail "$name unreachable ($url)"
    fi
}

# ---- 1. config files parse --------------------------------------------
if python3 - <<'PYEOF'
import os
from looseleaf_backend.cluster_config import ClusterConfig
from looseleaf_backend.host_config import HostLocalConfig
ClusterConfig.load()
hc = HostLocalConfig.try_load()
if os.path.isfile(os.environ.get("LOOSELEAF_HOST_CONFIG", "")) and hc is None:
    raise SystemExit("host.json exists but failed to parse")
PYEOF
then pass "config files parse (cluster.json, host.json)"
else fail "config files failed to parse — see error above"
fi

# ---- 2. Redis ----------------------------------------------------------
if python3 - <<'PYEOF'
import os, redis
r = redis.Redis.from_url(
    os.environ["LOOSELEAF_REDIS_URL"], socket_timeout=5, socket_connect_timeout=5,
)
assert r.ping()
PYEOF
then pass "Redis PING ($LOOSELEAF_REDIS_URL)"
else fail "Redis unreachable at $LOOSELEAF_REDIS_URL"
fi

# ---- 3. Ray ------------------------------------------------------------
if timeout 20 ray status >/dev/null 2>&1; then
    pass "Ray up (ray status)"
else
    fail "Ray not reachable locally (ray status failed/timed out)"
fi

# ---- 4. Arena pool: hugetlbfs + actor alloc/free round-trip ------------
_has_arena_pool="$(python3 - <<'PYEOF'
from looseleaf_backend.host_config import HostLocalConfig
hc = HostLocalConfig.try_load()
print("1" if (hc and hc.arena_pool) else "0")
PYEOF
)" || _has_arena_pool="error"
if [ "$_has_arena_pool" = "error" ]; then
    fail "could not read host.json arena_pool block (backend import failed?)"
elif [ "$_has_arena_pool" = "1" ]; then
    _pool_dir="$(dirname "$LOOSELEAF_ARENA_POOL_PATH")"
    _fstype="$(stat -f -c %t "$_pool_dir" 2>/dev/null || echo unknown)"
    if [ "$_fstype" = "958458f6" ]; then
        pass "pool dir is hugetlbfs ($_pool_dir)"
    elif [ "${VERIFY_ALLOW_NO_HUGETLBFS:-0}" = "1" ]; then
        echo "  ! pool dir $_pool_dir is NOT hugetlbfs (fstype=$_fstype) — allowed by VERIFY_ALLOW_NO_HUGETLBFS=1; DMA pinning will degrade"
    else
        fail "pool dir $_pool_dir is not hugetlbfs (fstype=$_fstype); mount it or set VERIFY_ALLOW_NO_HUGETLBFS=1 for dev"
    fi

    if python3 - "$LOOSELEAF_HOST_ID" <<'PYEOF'
import os, sys
import ray
ray.init(address="auto", ignore_reinit_error=True, log_to_driver=False)
from looseleaf_backend.arena_actor import get_arena_actor
host_id = sys.argv[1]
actor = get_arena_actor(host_id)
info = ray.get(actor.pool_info.remote(), timeout=30)
if not info.get("enabled"):
    raise SystemExit(f"pool disabled on actor: {info}")
sid = f"verify-{host_id}-{os.getpid()}"
off, size = ray.get(actor.pool_alloc_region.remote(sid, 0, 1 << 20), timeout=30)
ray.get(actor.pool_free_session.remote(sid), timeout=30)
print(f"pool={info['pool_path']} free={info['free_bytes'] >> 30}GiB "
      f"alloc/free@offset={off}", file=sys.stderr)
PYEOF
    then pass "arena actor pool_info + alloc/free round-trip"
    else fail "arena actor check failed (pool_info / alloc / free) — see error above"
    fi
else
    echo "  - no arena_pool block in host.json — skipping pool checks"
fi

# ---- 4b. package pool (informational — empty is a valid deployment) ----
case " $MY_ROLES " in *" gpu "*|*" cpu "*)
    _pool_dir="${LOOSELEAF_PACKAGE_POOL_HOST_PATH:-$HOME/.cache/looseleaf/package-pool}"
    _n_dists=$(find "$_pool_dir/site-packages" -maxdepth 1 -name '*.dist-info' 2>/dev/null | wc -l)
    if [ "$_n_dists" -gt 0 ]; then
        pass "package pool: $_n_dists dist(s) at $_pool_dir"
    else
        echo "  ! package pool empty/missing at $_pool_dir — workers run with image packages only"
        echo "    (build it: bash scripts/bringup/build_package_pool.sh)"
    fi
    ;;
esac

# ---- 5. per-role services ---------------------------------------------
for role in $MY_ROLES; do
  case "$role" in
    gpu)
        http_ok "zygote /health" "${ZYGOTE_URL:-http://127.0.0.1:8999}/health" "$VERIFY_ZYGOTE_WAIT_S"
        ;;
    cpu)
        http_ok "host_agent /health" "${HOST_AGENT_URL:-http://127.0.0.1:8097}/health" "$VERIFY_WAIT_S"
        ;;
    server)
        _srv="http://127.0.0.1:${LOOSELEAF_SERVER_PORT:-2718}"
        http_ok "looseleaf-server /health" "$_srv/health" "$VERIFY_WAIT_S"
        http_ok "looseleaf-server /metrics" "$_srv/metrics" "$VERIFY_WAIT_S"
        # Frontend (Batch 0.5): health + code freshness. The freshness
        # check catches the exact incident that motivated it — a
        # weeks-old hand-launched 8998 serving code from before the
        # last N commits with a green /health.
        http_ok "jupyter-server /api/health" "http://127.0.0.1:${LOOSELEAF_JUPYTER_PORT:-8998}/api/health" "$VERIFY_WAIT_S"
        http_ok "lite static site /" "http://127.0.0.1:${LOOSELEAF_LITE_PORT:-8997}/" "$VERIFY_WAIT_S"
        _8998_pid="$(pgrep -f "uvicorn looseleaf_jupyter_server[.]app" | head -1 || true)"
        if [ -n "$_8998_pid" ] && [ -d "/proc/$_8998_pid" ]; then
            _stale="$(find "$PROJECT_ROOT/../server/src" -name '*.py' -newer "/proc/$_8998_pid" 2>/dev/null | head -1)"
            if [ -n "$_stale" ]; then
                fail "jupyter-server (pid $_8998_pid) predates code change: $_stale — restart via start_frontend.sh"
            else
                pass "jupyter-server code freshness (pid $_8998_pid)"
            fi
        fi
        ;;
  esac
done

# ---- 6. worker pool capacity in Redis ----------------------------------
# Uses the pools' own key helpers (private but first-party) so the check
# survives key renames. 0 available right after bringup = the classic
# "placement sees no capacity" chicken-and-egg — fail loudly.
if python3 - "$MY_ROLES" <<'PYEOF'
import sys
roles = set(sys.argv[1].split())
from looseleaf_backend import host_registry
import os
host_id = os.environ["LOOSELEAF_HOST_ID"]
problems = []
if "gpu" in roles:
    pool = host_registry.get_gpu_registry().for_host(host_id)
    r = pool._redis
    n_dev = r.llen(pool._available_device_key())
    n_port = r.llen(pool._available_port_key())
    if not n_dev or not n_port:
        problems.append(f"gpu pool: devices={n_dev} ports={n_port} available")
if "cpu" in roles:
    pool = host_registry.get_cpu_registry().for_host(host_id)
    r = pool._redis
    n_port = r.llen(pool._available_port_key())
    if not n_port:
        problems.append(f"cpu pool: ports={n_port} available")
for p in problems:
    print(p, file=sys.stderr)
sys.exit(1 if problems else 0)
PYEOF
then pass "worker pool capacity published in Redis"
else fail "worker pool capacity missing in Redis (initialize_pool failed? host busy?)"
fi

# ---- verdict -----------------------------------------------------------
echo
if [ "$FAILURES" -eq 0 ]; then
    echo "Host $LOOSELEAF_HOST_ID verified: all checks passed."
else
    echo "Host $LOOSELEAF_HOST_ID FAILED verification: $FAILURES check(s) failed." >&2
fi
exit "$FAILURES"
