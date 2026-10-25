#!/usr/bin/env bash
# Warm THIS host's ArenaOwnerActor against the live raylet.
#
# Sourced/called by:
#   - start_raylet.sh        (worker hosts; runs after ``ray start --address=...``)
#   - start_server_services.sh (server host; runs after ``ray start --head``)
#
# Why this matters: ``arena_owner_<host_id>`` is created LAZILY by the
# first caller of ``get_arena_actor(host_id)``. If the first caller is
# *another actor* (e.g. iad0's actor calling ``_get_actor_handle('gpu-iad1')``
# inside ``prefetch_oob_closure``), Ray spawns a new worker on iad1 to
# host the actor. That worker inherits the *foreign* actor's runtime
# context — not iad1's — and Python on the new worker can fail to
# import ``looseleaf_backend.arena_actor`` because ``cwd`` /
# ``sys.path`` don't include the project root. Result:
# ``ActorDiedError(ModuleNotFoundError)`` → ``prefetch_oob_closure``
# returns ``pulled=0 cached=0 self=0`` silently → restore explodes
# downstream with ``UnpicklingError: pickle stream refers to out-of-band
# data but no *buffers* argument was given``.
#
# Warming from the bringup shell — which has the project on ``cwd`` /
# ``PYTHONPATH`` — guarantees the actor's first-time import succeeds.
#
# Idempotent: ``get_arena_actor`` returns the existing handle on retry.
#
# Required env (caller must export):
#   LOOSELEAF_HOST_ID    — this machine's host_id
#   RAY_HEAD_ADDRESS             — ip:port of the head node
#   LOOSELEAF_RAY_NAMESPACE  — optional, default "looseleaf"

set -euo pipefail

if [ -z "${LOOSELEAF_HOST_ID:-}" ]; then
    echo "ERROR (_warm_arena_actor.sh): LOOSELEAF_HOST_ID is required" >&2
    exit 1
fi
if [ -z "${RAY_HEAD_ADDRESS:-}" ]; then
    echo "ERROR (_warm_arena_actor.sh): RAY_HEAD_ADDRESS is required" >&2
    exit 1
fi

NAMESPACE="${LOOSELEAF_RAY_NAMESPACE:-looseleaf}"

echo "Warming ArenaOwnerActor for host=$LOOSELEAF_HOST_ID..."
python3 - <<PYEOF
import sys
import ray
try:
    ray.init(
        address="$RAY_HEAD_ADDRESS",
        namespace="$NAMESPACE",
        ignore_reinit_error=True,
        log_to_driver=False,
    )
    from looseleaf_backend.arena_actor import get_arena_actor
    actor = get_arena_actor("$LOOSELEAF_HOST_ID")
    # Ping so the actor's __init__ has definitely finished before we exit.
    hid = ray.get(actor.host_id.remote())
    print(f"  ok — arena_owner_{hid} is up")
except Exception as exc:
    print(f"  WARN: arena actor warmup failed: {exc}", file=sys.stderr)
    print("  (actor will create lazily on first pull instead — likely ImportError)", file=sys.stderr)
    sys.exit(0)  # don't fail the bringup on warmup failure
finally:
    try:
        ray.shutdown()
    except Exception:
        pass
PYEOF
