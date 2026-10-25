#!/usr/bin/env bash
# Shared bringup helper: derive runtime env vars from two config files
# so the operator doesn't hand-export a dozen MARIMO_* / REDIS_HOST /
# RAY_HEAD_ADDRESS / DOCKER_HOST_IP per machine.
#
# Two config files:
#   config/cluster.json  — topology, identical on every machine.
#     Names which host runs Redis + Ray head + looseleaf-server via
#     ``server_host_id``; lists every host's fqdn + gpu/cpu ports.
#   config/host.json     — identity of THIS machine. Just host_id.
#     Differs per machine. Auto-detection from ``hostname -I`` is the
#     fallback when host.json is missing.
#
# Resolution priority for host_id:
#   1. LOOSELEAF_HOST_ID env (explicit override)
#   2. config/host.json
#   3. hostname -I matched against cluster.json fqdn entries
#
# Usage from another bringup script:
#   SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
#   . "$SCRIPT_DIR/_load_cluster_env.sh"

_self_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_project_root="${PROJECT_ROOT:-$(cd "$_self_dir/../.." && pwd)}"

: "${LOOSELEAF_CLUSTER_CONFIG:=$_project_root/config/cluster.json}"
: "${LOOSELEAF_HOST_CONFIG:=$_project_root/config/host.json}"
export LOOSELEAF_CLUSTER_CONFIG LOOSELEAF_HOST_CONFIG

if [ ! -f "$LOOSELEAF_CLUSTER_CONFIG" ]; then
  echo "ERROR: cluster config not found at $LOOSELEAF_CLUSTER_CONFIG" >&2
  echo "  Generate with scripts/bringup/ensure_cluster_config.sh" >&2
  echo "  or create config/cluster.json by hand." >&2
  return 1 2>/dev/null || exit 1
fi

# Parse both configs + emit shell-safe KEY=VALUE lines.
_derived="$(python3 - "$LOOSELEAF_CLUSTER_CONFIG" "$LOOSELEAF_HOST_CONFIG" <<'PYEOF'
import json, os, shlex, socket, subprocess, sys

cluster_path, host_path = sys.argv[1], sys.argv[2]

with open(cluster_path) as f:
    cluster = json.load(f)
hosts = cluster.get("hosts", [])
if not hosts:
    print("ERROR: cluster.json has empty 'hosts'", file=sys.stderr)
    sys.exit(1)

# Find the host carrying the "server" role. Back-compat: accept the
# pre-refactor ``server_host_id`` top-level field too.
servers = [h for h in hosts if "server" in (h.get("roles") or [])]
legacy_server_id = cluster.get("server_host_id")
if legacy_server_id and not servers:
    for h in hosts:
        if h["host_id"] == legacy_server_id:
            servers = [h]
            break
if not servers:
    # Legacy fallback: first host is server.
    servers = [hosts[0]]
if len(servers) > 1:
    ids = ", ".join(sorted(s["host_id"] for s in servers))
    print(
        f"ERROR: multiple hosts with 'server' role: {ids}", file=sys.stderr,
    )
    sys.exit(1)
server_host_id = servers[0]["host_id"]
server_ip = servers[0]["fqdn"]

# Resolve this machine's host_id:
#   1. $LOOSELEAF_HOST_ID env
#   2. host.json
#   3. auto-detect via hostname -I
my_host_id = os.environ.get("LOOSELEAF_HOST_ID", "").strip()
if not my_host_id and os.path.isfile(host_path):
    try:
        with open(host_path) as f:
            my_host_id = (json.load(f).get("host_id") or "").strip()
    except Exception as exc:
        print(f"WARN: host.json unreadable: {exc}", file=sys.stderr)
if not my_host_id:
    try:
        local_ips = subprocess.check_output(
            ["hostname", "-I"], text=True,
        ).split()
    except Exception:
        try:
            local_ips = [
                ai[4][0] for ai in socket.getaddrinfo(
                    socket.gethostname(), None,
                )
            ]
        except Exception:
            local_ips = []
    local_ips.extend(["127.0.0.1", "localhost"])
    for h in hosts:
        if h["fqdn"] in local_ips:
            my_host_id = h["host_id"]
            break

def emit(key, value):
    print(f"{key}={shlex.quote(str(value))}")

emit("_CLUSTER_SERVER_HOST_ID", server_host_id)
emit("_CLUSTER_SERVER_IP", server_ip)
emit("_CLUSTER_DETECTED_HOST_ID", my_host_id)
PYEOF
)" || {
  echo "ERROR: failed to parse config files" >&2
  return 1 2>/dev/null || exit 1
}
eval "$_derived"

# Fill in only the unset vars — operator overrides always win.
: "${LOOSELEAF_HOST_ID:=$_CLUSTER_DETECTED_HOST_ID}"
: "${DOCKER_HOST_IP:=$_CLUSTER_SERVER_IP}"
: "${RAY_HEAD_ADDRESS:=$_CLUSTER_SERVER_IP:${RAY_PORT:-6380}}"

if [ -z "$LOOSELEAF_HOST_ID" ]; then
  echo "ERROR: could not resolve this machine's host_id." >&2
  echo "  Tried: LOOSELEAF_HOST_ID env, config/host.json, and" >&2
  echo "  matching hostname -I against cluster.json fqdn entries." >&2
  echo "  Set one explicitly: echo '{\"host_id\":\"...\"}' > config/host.json" >&2
  return 1 2>/dev/null || exit 1
fi

export LOOSELEAF_HOST_ID DOCKER_HOST_IP RAY_HEAD_ADDRESS

# Am I the server host?
if [ "$LOOSELEAF_HOST_ID" = "$_CLUSTER_SERVER_HOST_ID" ]; then
  # On the server, prefer localhost Redis so we don't bounce via
  # external NIC to reach our own process.
  : "${REDIS_HOST:=127.0.0.1}"
else
  : "${REDIS_HOST:=$_CLUSTER_SERVER_IP}"
fi
export REDIS_HOST

# Make the Redis endpoint visible to the Python helpers that use
# host_registry / pool code. LOOSELEAF_REDIS_URL is the ONLY form
# (09-config-contract 1.3; the 4-part HOST/PORT/DB/PASSWORD form is
# deleted). Without it, anything Python-level invoked from a bringup
# script (e.g.
# start_host.sh's tail initialize_pool snippet, or any operator-launched
# tool) tries localhost:6379 and gets ECONNREFUSED on workers.
: "${REDIS_PORT:=6379}"
: "${LOOSELEAF_REDIS_URL:=redis://$REDIS_HOST:$REDIS_PORT/0}"
export REDIS_PORT LOOSELEAF_REDIS_URL

unset _self_dir _project_root _derived
unset _CLUSTER_SERVER_HOST_ID _CLUSTER_SERVER_IP _CLUSTER_DETECTED_HOST_ID
