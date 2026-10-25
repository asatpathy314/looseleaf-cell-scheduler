#!/usr/bin/env bash
# Start (or stop) the two frontend services on the server host
# (Batch 0.5: the frontend joins bringup/verify — previously both were
# hand-launched nohups, which is how an 8998 from two weeks ago in the
# wrong conda env served stale code with nobody noticing).
#
#   8998  looseleaf-jupyter-server (session/prefetch/run/SSE proxy)
#         — code from $REPO_ROOT/server/src, picks up the working tree
#         on restart (no build step).
#   8997  static file server for the built JupyterLite site
#         ($REPO_ROOT/frontend/lite/_output — refuses to start if the
#         site was never built; see docs/DEPLOY.md "make lite").
#
# Env:
#   LOOSELEAF_BACKEND_URL     default http://127.0.0.1:2718
#   LOOSELEAF_JUPYTER_PORT    default 8998
#   LOOSELEAF_LITE_PORT       default 8997
#   LOOSELEAF_CORS_ORIGINS    forwarded to the 8998 app (default "*")
#   LOGDIR                    default $PROJECT_ROOT/logs
#
# Usage:
#   bash scripts/bringup/start_frontend.sh          # start both
#   bash scripts/bringup/start_frontend.sh --stop   # stop both

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
REPO_ROOT="$(cd "$PROJECT_ROOT/.." && pwd)"
LOGDIR="${LOGDIR:-$PROJECT_ROOT/logs}"
mkdir -p "$LOGDIR"

JUPYTER_PORT="${LOOSELEAF_JUPYTER_PORT:-8998}"
LITE_PORT="${LOOSELEAF_LITE_PORT:-8997}"
BACKEND_URL="${LOOSELEAF_BACKEND_URL:-http://127.0.0.1:2718}"
SERVER_DIR="$REPO_ROOT/server"
LITE_OUTPUT="$REPO_ROOT/frontend/lite/_output"

PIDFILE_8998="$LOGDIR/frontend_8998.pid"
PIDFILE_8997="$LOGDIR/frontend_8997.pid"

stop_one() {
  local pidfile="$1" label="$2"
  if [ -f "$pidfile" ]; then
    local pid
    pid="$(cat "$pidfile")"
    if kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null || true
      echo "  stopped $label (pid=$pid)"
    fi
    rm -f "$pidfile"
  fi
  # Belt-and-braces for hand-launched leftovers on the same port.
  pkill -f "uvicorn looseleaf_jupyter_server[.]app.*--port $JUPYTER_PORT" 2>/dev/null || true
}

if [ "${1:-}" = "--stop" ]; then
  echo "Stopping frontend services"
  stop_one "$PIDFILE_8998" "looseleaf-jupyter-server ($JUPYTER_PORT)"
  stop_one "$PIDFILE_8997" "lite static server ($LITE_PORT)"
  pkill -f "http[.]server $LITE_PORT" 2>/dev/null || true
  exit 0
fi

wait_http() {
  local url="$1" label="$2" timeout="${3:-20}" i=0
  while ! curl -sf --max-time 2 "$url" >/dev/null 2>&1; do
    i=$((i + 1))
    if [ "$i" -ge "$timeout" ]; then
      echo "  ERROR: $label did not answer at $url in ${timeout}s" >&2
      return 1
    fi
    sleep 1
  done
}

# Fail fast if the interpreter on PATH can't serve the app — "whatever
# python happened to be first" silently missing httpx is exactly the
# stale-frontend class of bug this script exists to end.
if ! python -c "import uvicorn, starlette, httpx" 2>/dev/null; then
  echo "  ERROR: 'python' on PATH lacks uvicorn/starlette/httpx." >&2
  echo "         Activate the deployment env first (see docs/DEPLOY.md)." >&2
  exit 1
fi

# ---- 8998 --------------------------------------------------------------
if curl -sf --max-time 2 "http://127.0.0.1:$JUPYTER_PORT/api/health" >/dev/null 2>&1; then
  echo "  looseleaf-jupyter-server already answering on :$JUPYTER_PORT"
  # A healthy but STALE process is exactly the failure mode this script
  # exists to end — restart it so it runs the current working tree.
  stop_one "$PIDFILE_8998" "stale looseleaf-jupyter-server"
  sleep 1
fi
(
  cd "$SERVER_DIR"
  PYTHONPATH=src LOOSELEAF_BACKEND_URL="$BACKEND_URL" \
    setsid python -m uvicorn looseleaf_jupyter_server.app:app \
    --host 0.0.0.0 --port "$JUPYTER_PORT" \
    > "$LOGDIR/frontend_8998.log" 2>&1 < /dev/null &
  echo $! > "$PIDFILE_8998"
)
wait_http "http://127.0.0.1:$JUPYTER_PORT/api/health" "looseleaf-jupyter-server" || exit 1
echo "  looseleaf-jupyter-server up on :$JUPYTER_PORT (backend=$BACKEND_URL, pid=$(cat "$PIDFILE_8998"))"

# ---- 8997 --------------------------------------------------------------
if [ ! -f "$LITE_OUTPUT/index.html" ]; then
  echo "  ERROR: lite site not built ($LITE_OUTPUT/index.html missing)." >&2
  echo "         Build it once: make lite   (see docs/DEPLOY.md)" >&2
  exit 1
fi
if curl -sf --max-time 2 "http://127.0.0.1:$LITE_PORT/" >/dev/null 2>&1; then
  echo "  lite static server already answering on :$LITE_PORT (static files — no restart needed)"
else
  (
    cd "$LITE_OUTPUT"
    setsid python -m http.server "$LITE_PORT" --bind 0.0.0.0 \
      > "$LOGDIR/frontend_8997.log" 2>&1 < /dev/null &
    echo $! > "$PIDFILE_8997"
  )
  wait_http "http://127.0.0.1:$LITE_PORT/" "lite static server" || exit 1
  echo "  lite static server up on :$LITE_PORT (pid=$(cat "$PIDFILE_8997"))"
fi
