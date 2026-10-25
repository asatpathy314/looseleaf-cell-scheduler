# Lab integration tests

Tests in this directory require a **live two-host (or more) lab**. They
are **skipped by default** so the normal `pytest tests/_server/serverless/`
run stays single-machine and CI-safe.

## Running

```bash
# On the server host, after start_host.sh has been run on every host
# (it's role-driven: reads cluster.json and starts the right pieces):

export LOOSELEAF_LAB_HOSTS="<server_ip>,<gpu_ip>"          # at least 2
# Optional overrides:
# export LOOSELEAF_LAB_SERVER_PORT=2718
# export LOOSELEAF_LAB_ZYGOTE_PORT=8999
# export LOOSELEAF_LAB_REDIS_URL=redis://<server_ip>:6379/0
# export LOOSELEAF_LAB_RAY_HEAD=<server_ip>:6380

pytest tests/_server/serverless/integration/ -v
```

Without `LOOSELEAF_LAB_HOSTS` set, all tests in this dir auto-skip.

## What's here

### Batch 1 — cluster wiring (this PR)

`test_cluster_wiring.py` — verifies the infrastructure is up correctly
**without running user cells**. Fast (<10s). Each test pins one
specific load-bearing link so a failure points at a broken piece:

| Test | Diagnoses |
|---|---|
| `test_redis_has_heartbeat_for_every_host` | HostAgent not running |
| `test_arena_actor_alive_on_every_host` | Ray raylet missing host resource / actor crashed in `__init__` |
| `test_zygote_score_endpoint_answers_on_every_host` | Zygote container down / wrong port |
| `test_gpu_pool_device_list_populated` | `initialize_pool` never ran |
| `test_placement_picks_a_live_host` | End-to-end placement OK |

### Batch 2 — workload E2E (TODO)

Will run real cells and verify:

- Cross-host CPU→GPU variable handoff
- Cross-host GPU→GPU migration (arena + OOB correct)
- Byte-identical output vs single-host baseline

Added once Batch 1 is proven green in the lab.

## Typical bring-up + smoke workflow

Assumes `config/cluster.json` is on every host and `config/host.json`
identifies each machine (write it once with
`scripts/serverless/bringup/ensure_cluster_config.sh` on the server and
copy / regenerate on the others).

```bash
# === EVERY HOST (role-driven) ===
cd /path/to/looseleaf-serverless
conda activate looseleaf31012
bash scripts/serverless/bringup/start_host.sh
# Reads roles from config/cluster.json and starts the right services:
#   server role  -> Redis + Ray head + looseleaf-server
#   non-server   -> local raylet joining the head
#   gpu role     -> zygote container
#   cpu role     -> CPU worker pool + HostAgent

# === SERVER HOST (once every host is up) ===
export LOOSELEAF_LAB_HOSTS="<server_ip>,<other_ip>"
pytest tests/_server/serverless/integration/ -v
```

If Batch 1 passes, the lab is ready for real workload testing.
```
