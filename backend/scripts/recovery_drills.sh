#!/usr/bin/env bash
# Failure-recovery drills: destructive scenarios with automated
# assertions, run against the LIVE stack. Each drill kills something
# the way it dies in the field and asserts the platform reclaims the
# resources (worker liveness leases, SIGTERM cleanup, the idle-session
# reaper).
#
# Prereq: the running stack must include the liveness-lease and
# SIGTERM-cleanup mechanisms these drills assert. The zygote resolves
# looseleaf_backend from the bind-mounted repo (PYTHONPATH), so a
# restart suffices — no image rebuild:
#
#   bash scripts/bringup/start_zygote.sh --stop
#   bash scripts/bringup/start_host.sh          # zygote + server + reconcile
#
# Usage:  bash scripts/recovery_drills.sh <scenario>
#
#   leases         passive: every ready_flag / transitioning marker in
#                  Redis carries a TTL (Phase A/C). Run any time.
#   worker-kill    kill -9 a live GPU worker; assert lease expiry +
#                  recovery reclaims its device/port (Phase A/C).
#                  Needs a session with a spawned worker (run a cell
#                  first). DESTROYS that worker.
#   zygote-stop    docker-stop the zygote; assert workers cleaned their
#                  keys via SIGTERM before exit (Phase B). Stops the
#                  stack — restart with start_host.sh afterwards.
#   zygote-sigkill docker rm -f the zygote (the leak incident); assert
#                  recovery reclaims within lease TTL + sweep (Phase A).
#                  Stops the stack.
#   stale-session  mint a session through 8998, never ping; assert the
#                  reaper closes it after the DDL (Phase F). Fastest
#                  with the server restarted under
#                  LOOSELEAF_SESSION_IDLE_CLOSE_SECONDS=60.
#   busy-watch     live dashboard of BUSY markers + last_seen ages —
#                  use while manually testing "close page mid-cell":
#                  the session must survive while BUSY and be closed on
#                  the sweep after the cell finishes.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}"
. "$SCRIPT_DIR/bringup/_load_cluster_env.sh"

# Needs the `redis` package — prefer the host conda env when present.
_DEFAULT_PY="python3"
if [ -x "$HOME/miniconda3/envs/looseleaf31012/bin/python" ]; then
  _DEFAULT_PY="$HOME/miniconda3/envs/looseleaf31012/bin/python"
fi
PY="${LOOSELEAF_PYTHON:-$_DEFAULT_PY}"
HOST_ID="${LOOSELEAF_HOST_ID:?LOOSELEAF_HOST_ID required (source cluster env)}"
GPU_PREFIX="looseleaf:gpu"
CPU_PREFIX="looseleaf:cpu"
ZYGOTE_PORT="${LOOSELEAF_ZYGOTE_PORT:-8998}"
JUPYTER_API="${LOOSELEAF_JUPYTER_API:-http://localhost:8998}"

py_redis() {
  # Run a python snippet with `r` = connected Redis client.
  "$PY" - <<PYEOF
import os, time
import redis
r = redis.Redis.from_url(os.getenv("LOOSELEAF_REDIS_URL", "redis://localhost:6379/0"))
HOST_ID = "$HOST_ID"
GPU = "$GPU_PREFIX"
CPU = "$CPU_PREFIX"
$1
PYEOF
}

ok()   { echo "  ✓ $1"; }
bad()  { echo "  ✗ $1"; FAIL=1; }
FAIL=0

case "${1:-}" in

leases)
  echo "== Passive lease audit (Phase A/C invariant: no persistent claims) =="
  py_redis '
flags = markers = bad_flags = bad_markers = 0
for k in r.scan_iter(f"{GPU}:host:*:container:*:ready_flag"):
    flags += 1
    if r.ttl(k) < 0: bad_flags += 1; print("  PERSISTENT flag:", k.decode())
for k in r.scan_iter(f"{CPU}:host:*:container:*:ready_flag"):
    flags += 1
    if r.ttl(k) < 0: bad_flags += 1; print("  PERSISTENT flag:", k.decode())
for k in r.scan_iter(f"{GPU}:host:*:container:*:transitioning"):
    markers += 1
    if r.ttl(k) < 0: bad_markers += 1; print("  PERSISTENT marker:", k.decode())
print(f"ready_flags={flags} (persistent={bad_flags})  busy_markers={markers} (persistent={bad_markers})")
exit(1 if (bad_flags or bad_markers) else 0)
' && ok "every flag/marker is a lease" || bad "persistent claims found (stack running pre-Batch-2 code?)"
  ;;

worker-kill)
  echo "== kill -9 a GPU worker; expect lease expiry + recovery reclaim =="
  echo "-- worker inventory (zygote /status):"
  WPID=$(curl -sf "http://localhost:8999/status" | "$PY" -c "import sys,json; ws=json.load(sys.stdin)['workers']; print(next(iter(ws)) if ws else '')")
  if [ -z "$WPID" ]; then echo "no live worker — run a GPU cell first"; exit 1; fi
  BASE_DEV=$(py_redis 'print(r.llen(f"{GPU}:host:{HOST_ID}:pool:devices:available"))')
  echo "-- killing worker pid=$WPID (in-container); available_devices baseline=$BASE_DEV"
  docker exec looseleaf-zygote kill -9 "$WPID" || { echo "kill failed"; exit 1; }
  T0=$(date +%s)
  echo "-- polling for reclaim (lease TTL 90s + sweep 60s ⇒ expect < ~180s)..."
  DEADLINE=$((T0 + 300))
  while [ "$(date +%s)" -lt "$DEADLINE" ]; do
    NOW_DEV=$(py_redis 'print(r.llen(f"{GPU}:host:{HOST_ID}:pool:devices:available"))')
    if [ "$NOW_DEV" -gt "$BASE_DEV" ]; then
      ok "device reclaimed after $(( $(date +%s) - T0 ))s (available: $BASE_DEV → $NOW_DEV)"
      exit 0
    fi
    sleep 5
  done
  bad "device NOT reclaimed within 300s"
  ;;

zygote-stop)
  echo "== docker stop zygote; expect SIGTERM-clean keys (Phase B) =="
  BEFORE=$(py_redis 'print(r.scard(f"{GPU}:host:{HOST_ID}:pool:all"))')
  echo "-- tracked containers before stop: $BEFORE"
  if [ "$BEFORE" -eq 0 ]; then
    echo "  ! VACUOUS: no live workers — this run proves nothing."
    echo "  ! Open a notebook and run a GPU cell first, then re-run."
    exit 1
  fi
  bash "$SCRIPT_DIR/bringup/start_zygote.sh" --stop
  sleep 3
  py_redis '
left = list(r.smembers(f"{GPU}:host:{HOST_ID}:pool:all"))
flags = list(r.scan_iter(f"{GPU}:host:{HOST_ID}:container:*:ready_flag"))
print(f"tracked_after={len(left)} flags_after={len(flags)}")
exit(1 if left or flags else 0)
' && ok "workers released their keys on SIGTERM (no lease-expiry wait)" \
    || bad "keys left behind — check zygote log for shutdown grace timeout"
  echo "-- restart with: bash scripts/bringup/start_host.sh"
  ;;

zygote-sigkill)
  echo "== docker rm -f zygote (the leak incident); expect Phase A reclaim =="
  BASE_DEV=$(py_redis 'print(r.llen(f"{GPU}:host:{HOST_ID}:pool:devices:available"))')
  TRACKED=$(py_redis 'print(r.scard(f"{GPU}:host:{HOST_ID}:pool:all"))')
  echo "-- baseline: available=$BASE_DEV tracked=$TRACKED"
  if [ "$TRACKED" -eq 0 ]; then
    echo "  ! VACUOUS: no live workers — this run proves nothing."
    echo "  ! Open a notebook and run a GPU cell first, then re-run."
    exit 1
  fi
  docker rm -f looseleaf-zygote
  echo "-- NOTE: the recovery thread runs in the looseleaf-server; it must stay up."
  T0=$(date +%s); DEADLINE=$((T0 + 300))
  while [ "$(date +%s)" -lt "$DEADLINE" ]; do
    LEFT=$(py_redis 'print(r.scard(f"{GPU}:host:{HOST_ID}:pool:all"))')
    if [ "$LEFT" -eq 0 ]; then
      ok "all $TRACKED tracked containers reclaimed after $(( $(date +%s) - T0 ))s"
      echo "-- restart with: bash scripts/bringup/start_host.sh (bringup also runs reconcile_pool)"
      exit 0
    fi
    sleep 5
  done
  bad "containers still tracked after 300s"
  ;;

stale-session)
  echo "== mint a session, never ping; expect the reaper to close it (Phase F) =="
  DDL_HINT="${LOOSELEAF_SESSION_IDLE_CLOSE_SECONDS:-300}"
  SID=$(curl -sf -X POST "$JUPYTER_API/api/sessions" | "$PY" -c "import sys,json; print(json.load(sys.stdin)['session_id'])")
  [ -n "$SID" ] || { echo "session create failed via $JUPYTER_API"; exit 1; }
  echo "-- sid=$SID; server DDL is $DDL_HINT s + sweep ≤ 60s"
  sleep 3
  WRITTEN=$(py_redis "print(1 if r.exists(f\"looseleaf:session:$SID:last_seen\") else 0)")
  if [ "$WRITTEN" -ne 1 ]; then
    bad "last_seen was never written — backend _touch failed (check server log for redis import/env errors); aborting, a missing key would fake a pass"
    exit 1
  fi
  ok "last_seen written at connect"
  T0=$(date +%s); DEADLINE=$((T0 + DDL_HINT + 120))
  while [ "$(date +%s)" -lt "$DEADLINE" ]; do
    GONE=$(py_redis "print(0 if r.exists(f\"looseleaf:session:$SID:last_seen\") else 1)")
    if [ "$GONE" -eq 1 ]; then
      ok "session reaped after $(( $(date +%s) - T0 ))s"
      exit 0
    fi
    sleep 10
  done
  bad "session still alive after DDL+120s — is the reaper thread running (server log: 'session reaper started')?"
  ;;

busy-watch)
  echo "== live view: BUSY markers + last_seen ages (ctrl-c to stop) =="
  while true; do
    py_redis '
now = time.time()
busy = [(k.decode().split(":")[-2], r.ttl(k)) for k in r.scan_iter(f"{GPU}:host:{HOST_ID}:container:*:transitioning")]
seen = []
for k in r.scan_iter("looseleaf:session:*:last_seen"):
    sid = k.decode().split(":")[2]
    v = r.get(k)
    seen.append((sid[:8], int(now - float(v)) if v else -1))
stamp = time.strftime("%H:%M:%S")
print(f"[{stamp}] BUSY={busy}  last_seen_age={seen}")
'
    sleep 10
  done
  ;;

*)
  grep -E "^#( |$)" "$0" | sed 's/^# \{0,1\}//'
  exit 1
  ;;
esac

exit "$FAIL"
