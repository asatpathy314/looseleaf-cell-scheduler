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
python -m looseleaf_sim gates --policy sjf --predictor hybrid --users 16,32,48 --seeds 3
python -m looseleaf_sim run   --trace trace.jsonl --policy sjf --predictor ewma

# the calibrated, corpus-driven setting used in the report
python -m looseleaf_sim run --workload corpus --corpus ../data/cells.jsonl \
    --cost-model ../data/calibration.json --policy aware --predictor hybrid --users 40 \
    --duration 14400 --warmup 600 --monitor-interval 10 --events events.jsonl

# real notebook rhythm (JuNE) with the Paperweight prefetch gate
python -m looseleaf_sim run --workload june --june ../data/june_runs.jsonl --corpus ../data/cells.jsonl \
    --cost-model ../data/calibration.json --policy aware --predictor hybrid --prefetch-mode paperweight \
    --users 16 --duration 14400 --warmup 600
```

The experiments behind the report are scripted in `../eval/run_experiments.py`
(E12, the JuNE experiments: `e12_june_*`, summarised by `../eval/e12_report.py`).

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

Additions beyond the admission path itself:

| Mechanism | Where |
|---|---|
| per-state residency: a cell's `state_key` (corpus: its template) is restored once per warm worker | `Cell.state_key`, `SessionState.resident` |
| several slots time-sharing one GPU, processor sharing at `s(n)/n` with the measured throughput curve | `SimConfig.slots_per_gpu`, `gpu_share_speedup` |
| interactive reserve: runs predicted long may not take the last *k* available slots | `SimConfig.interactive_reserve`, `long_threshold_s` |
| monitor time series (queue, slot states) every *N* s | `SimConfig.monitor_interval_s`, `SimResult.timeseries` |

## Policies (`policies.py`)

| name | ordering | notes |
|---|---|---|
| `default` | arrival, no queue | LooseLeaf today: admit or fail |
| `fifo` | arrival | strict, no backfill |
| `sjf` | predicted execution time | predictor: `oracle`, `ewma`, `session_mean`, `class`, `constant` |
| `fair` | least attained GPU-seconds per user | `--half-life` decays usage |
| `priority` | static per-user priority, FIFO within class | `make_profiles` alternates 1/0 |
| `aware` | v2: runs before prefetches; aged requests first (FIFO); else SJF over log-scale buckets of predicted exec + cold-start cost, fair-share tie-break inside a bucket | cost-aware host choice; selective prefetch gate by default; parameters tuned on held-out seeds (`eval/run_experiments.py tune_aware`) |
| `aware_v1` | `(pred + cost) · (1 + w_fair·usage_norm) − w_age·wait`, runs before prefetches | the October deck's version: cost-aware host choice, victims skip sessions with a queued run, prefetch gated on the user's prefetch-to-run ratio |

All policies honour `--reserve k`: prefetches may not take the last `k`
free slots and may not evict when `k > 0`. Runs always may.

**Prefetch gates** (`prefetch_gate.py`) decide whether a cold prefetch may
take capacity, independent of ordering, so the gate can be varied with
the ordering held fixed (`--prefetch-mode`, or `make_policy(..., gate=...)`):
`off`, `always` (LooseLeaf today), `selective` (no run queued, at most
`--gate-busy-frac` of the slots busy, the user's prefetches usually turn
into runs, and never displacing another session's RESERVED worker), or
`native` (each policy's own: `always`, except `aware` = `selective`), or
`paperweight` (a free slot is always granted; an eviction only of an IDLE worker
whose session has been idle for `--gate-idle-s`, default 30 s, and never
of a RESERVED one). `paperweight` comes from the JuNE traces: a session idle for
under 2 s runs again within 10 s 42-46% of the time, about as often as the
prefetched run itself arrives (49%), so evicting it is an even trade that
costs a cold start; after 30 s idle the chance is 20% (`../results/june_stats.json`).

**Run-ahead hold** (`runahead.py`, `--hold-mode`, `--hold-s`) keeps a
just-finished worker out of the victim list for a short time. It was built
for run-throughs and is kept as a measured negative result: it moves delay
from run-throughs to everyone else without lowering the total
(`../eval/e12_report.py`, section "hold").

**Predictors** (`predictor.py`): `oracle`, `ewma` (cell history),
`session_mean`, `class`, `constant`, and three static-feature predictors
built on `features.py` (an AST pass over the cell's code: loop trip counts,
work counts weighted by trip count, batch size, allocated elements, layer
sizes, static class, referenced bytes):

* `hint` — cell history, plus rescaling by the change in loop iterations
  and batch size when a cell is edited (new code hash, same cell id);
* `learned` — an MLP trained on GPU measurements (`../gpu/train_predictor.py`),
  evaluated in pure Python from `models/runtime_mlp.json`;
* `hybrid` (alias `learned+history`) — `hint`, with `learned` as the
  no-history fallback.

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

Each user draws from its own random stream, and the edit window is drawn
whether or not prefetching is on. Policies and gates compared on one seed
therefore see identical user behaviour. (Before this change, the
prefetch-off arm skipped the edit window and offered ~25% more load.)

`CorpusWorkload` builds each user's notebook from GPU-measured cells
(`load_corpus("../data/cells.jsonl")`). A notebook cell is a corpus
template. Before a run, with probability `p_edit`, the user edits its loop
constants: they switch to another variant of the same template, so the
code hash changes but the cell id does not. Runtimes are the measured
medians times small lognormal noise. Restore/def bytes, static class and
features come from the measurement. `make_corpus_profiles(..., heavy_users=k)`
makes the first *k* users training-heavy.

`JuneWorkload` replays real notebook rhythm: each user is one session of
the JuNE dataset (`../data/june_runs.jsonl`, built by `../eval/june_extract.py`
from JetBrains-Research/JuNE, Apache-2.0), looped from a random start.
JuNE supplies when a cell is run, which cell, whether its code changed, and
the gap since the session's previous cell finished; the measured corpus
supplies what a GPU cell costs. A notebook has `n_cells` GPU states, each
JuNE cell maps to one of them, and an edit switches the corpus variant. The
loop is closed (next run = previous finish + recorded gap). An edit-triggered
prefetch is sent `edit_frac` (0.7) of the gap before runs of edited or new
cells, because JuNE has no keystroke times. `--workload june`.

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
Cells submitted before `--warmup` are excluded. Further fields:
`gpu_util` (useful work, solo-speed seconds per GPU-second — differs from
`exec_util` only under GPU sharing), completion and queueing tails,
per-class p95 start latency, the longest start latency, predictor accuracy
on the runs the scheduler saw (`pred_log_mae`, `pred_within_2x`,
`pred_spearman`), and time averages of the monitor series (`q_runs_mean`,
`busy_frac_mean`, ...).

`monitor.py` writes the same per-request event log for simulated and
testbed runs, and rebuilds a `SimResult` from it
(`result_from_rows`), so `summarize` means the same thing for both.

## Calibration

`../gpu/calibrate.py` measures every `CostModel` input on the local GPU and
writes `../data/calibration.json` (`--cost-model` reads it; its
`gpu_share_speedup` feeds `--slots-per-gpu`). The original guidance on
mapping the backend's `eval_stats` onto the cost model follows.

`CostModel` defaults are placeholders. Replace them with the testbed's
`eval_stats` numbers: `fork_stats.total_ms` → `spawn_s`,
`warmup_stats.fetch_ms / bytes` → `restore_bw_local`,
`import_stats.total_ms` → `Cell.import_s`, and the server-side evict
round trip → `evict_s`. `warm_resident_frac` is the share of a cell's
refs already resident on a keep-warm worker; measure it from
`fetch_stats.vars` vs `full_fetch_vars`.
