# looseleaf-sim

Trace-driven discrete-event simulator for cell-level GPU scheduling in
LooseLeaf, plus the scheduling policies written as a pure module so the
backend's admission queue can import them unchanged.

No dependencies beyond the standard library.

```bash
cd sim
pip install -e ".[dev]"          # or: export PYTHONPATH=src
pytest -q

python -m looseleaf_sim run   --policy fifo --gpus 4 --users 12
python -m looseleaf_sim sweep --policies default,fifo,sjf,fair,priority,aware \
                              --users 4,8,16 --seeds 3 --out sweep.csv
python -m looseleaf_sim ablate --policies fifo,aware --users 12 --reserves 0,1,2
python -m looseleaf_sim run   --trace trace.jsonl --policy sjf --predictor ewma
```

## What is modelled

The engine reproduces the admission path in `backend/looseleaf_backend`
(`server.py` → `dispatcher.route/acquire_gpu_worker` → `gpu_pool`,
`placement`) with a policy layer inserted before worker acquisition.

| Real system | Simulator |
|---|---|
| GPU slots = entries in the per-host device free-list | `HostState.slots` |
| One worker per session; the slot is held while IDLE or RESERVED | sessions keep their slot until evicted |
| Cell completion frees nothing; `/evict` does | `_exec_done` → IDLE; `_evict` frees after `evict_s` |
| GreedyDual: keep-warm victims before RESERVED, min L, LRU tie-break, `clock := L[victim]` | `SchedState.victims`, `HostState.clock` |
| Zygote fork, cold import, restore of the cell's refs (local arena or cross-host pull) | `CostModel.spawn_s`, `Cell.import_s`, `CostModel.restore_s` |
| `/prefetch` on a warm worker = `/warmup`; on a cold session = spawn + mailbox | `_warm_on_worker`, `_spawn` with mailbox overwrite |
| Run during an in-flight transition waits on the transition lock | `SessionState.pending_run` attaches to it |
| Exhaustion today → `DispatchError`, the user re-runs | `default` policy: fail, retry after `retry_delay_s` |
| Reserved TTL (`LOOSELEAF_GPU_RESERVED_TTL_SECONDS`) | `CostModel.reserved_ttl_s` |

Warm hits never reach the policy: the GPU is already held by that
session, so queueing them would help nobody.

## Policies (`policies.py`)

| name | ordering | notes |
|---|---|---|
| `default` | arrival, no queue | LooseLeaf today: admit or fail |
| `fifo` | arrival | strict, no backfill |
| `sjf` | predicted execution time | predictor: `oracle`, `ewma`, `session_mean`, `class`, `constant` |
| `fair` | least attained GPU-seconds per user | `--half-life` decays usage |
| `priority` | static per-user priority, FIFO within class | `make_profiles` alternates 1/0 |
| `aware` | `(pred + cost) · (1 + w_fair·usage_norm) − w_age·wait`, runs before prefetches | cost-aware host choice (a local eviction can beat a remote free slot), victims skip sessions with a queued run, prefetch gated on the user's prefetch-to-run ratio |

All policies honour `--reserve k`: prefetches may not take the last `k`
free slots and may not evict when `k > 0`. Runs always may.

A policy is an object with `key()`, `choose_host()`, `choose_victim()`,
`admit_prefetch()` over a read-only `SchedState`. It never mutates
state, so the same class can drive the backend's queue once the
`SchedState` view is built from Redis instead of from the engine.

## Workloads (`workload.py`)

`SyntheticWorkload` is closed-loop per user: cell done → think → prefetch
→ `lead` seconds later the run → completion → repeat. Users cycle through
`n_cells` distinct cells (so predictors have history), re-running an old
one with probability `p_jump`. `spec_per_min > 0` adds speculative
prefetches that are never followed by a run.

`TraceWorkload` replays a JSONL file, one request per line, for
calibrated traces from the testbed:

```json
{"t": 12.5, "user": "alice", "session": "s1", "kind": "run", "cell_id": "c3",
 "code_hash": "ab12", "cls": "inference", "exec_s": 1.8, "restore_bytes": 2.1e8,
 "import_s": 0, "defs_bytes": 1e7}
```

## Metrics (`metrics.py`)

Per run: queueing delay (`admitted − arrival`), cell-start latency
(`started − arrival`, p50/p95/p99), completion, slowdown. Per
configuration: execution utilization (busy slot-seconds / capacity),
occupancy (slots held, warm or busy), throughput, warm-hit and
prefetch-hit rates, evictions, cross-host restores, restored GB,
failures and retries, and two fairness numbers: Jain's index over
per-user `service / demand` and over per-user inverse mean slowdown.
Cells submitted before `--warmup` are excluded.

## Calibration

`CostModel` defaults are placeholders. Replace them with the testbed's
`eval_stats` numbers: `fork_stats.total_ms` → `spawn_s`,
`warmup_stats.fetch_ms / bytes` → `restore_bw_local`,
`import_stats.total_ms` → `Cell.import_s`, and the server-side evict
round trip → `evict_s`. `warm_resident_frac` is the share of a cell's
refs already resident on a keep-warm worker; measure it from
`fetch_stats.vars` vs `full_fetch_vars`.
