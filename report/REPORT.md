# Cell-Level GPU Scheduling for LooseLeaf — Final Report

**Michael Li and Abhishek Satpathy** · November 2026

> Built from `report/REPORT.template.md` by `python eval/build_report.py`. Every
> table is computed from `results/*.csv`. Figures come from `python eval/make_figures.py`.
> Commands to reproduce everything are in Appendix A.

## Abstract

LooseLeaf runs each GPU notebook cell on a serverless worker, but it has no
shared admission queue. When the GPU pool is full, a cell fails and the user
has to run it again. We add a cell-level scheduling layer: a single policy
module that drives a calibrated simulator, a real-GPU testbed, and the
LooseLeaf backend. We evaluate seven policies on a workload built from 419
PyTorch notebook cells measured on a GeForce GTX 1650 SUPER.

**Queueing.** Queueing alone removes failed runs (today's path abandoned up
to 2,600 runs per simulated 4 hours). It roughly halves p95 cell-start
latency.

**Ordering.** Size-based ordering helps further. Below saturation our
LooseLeaf-aware policy (v2) is 12–33% better than FIFO and up to 23% better
than shortest-job-first (paired comparisons, 95% CI). v2 is SJF on
predicted runtime plus cold-start cost, with a fair-share tie-break,
bounded-slowdown aging and selective prefetch admission. Past saturation no
policy keeps everyone fast. SJF holds p95 near 30 s by letting a few cells
wait up to 3.8 hours (Jain fairness 0.90). v2 bounds every wait to about
19 minutes, at a higher p95.

**Runtime prediction from code.** Rescaling a cell's last runtime by the
change in loop steps (measured exponent 1.03) predicts edited cells to
within 2× for 76% of cases. A model trained on the GPU ranks cells from
unseen notebooks with Spearman 0.89. With these predictors, SJF is within
noise of an oracle.

**Prefetching.** The benefit depends on load. Prefetching cuts p95 by
55–63% at light load, but makes it ~11% worse at moderate load. A
selective gate keeps the gain and removes the harm.

**Latency vs utilization.** Reserving two of four slots for short cells
cuts their p95 by 61%, at a 20% cost in utilization. Time-sharing four
warm workers per GPU cuts p95 sixfold at moderate load, despite a measured
26% throughput loss from time-sharing.

**Validation and integration.** The real-GPU testbed runs the same engine
in real time. On it, the simulator ranks the policies identically, and it
predicts throughput, cache-hit rates and GPU utilization within a few
percent. It overestimates tail latency under contention by 24–35%. On the
real GPU, v2 had the lowest p95 (−25% vs SJF, −58% vs today's policy at 8
users). The queue is integrated into the backend behind a flag.

---

## 1. Motivation

LooseLeaf runs each GPU notebook cell on a serverless worker. It restores only
the state the cell references, and it prepares workers while the user is
still editing (prefetch). Workers are cached per host under GreedyDual, and
the eviction policy prefers keep-warm workers over prepared (RESERVED) ones.
What LooseLeaf does not have is a *shared admission queue*. When every GPU
slot is busy, a run fails with `DispatchError("No GPU containers available")`
and the user has to run the cell again. Nothing decides *which* waiting cell
should get the next free GPU, or how the pool should be divided among users.

This project adds that scheduling layer and evaluates it. The assignment
(project 1.2) asks for:

- a centralized cell scheduler over a fixed GPU pool;
- FIFO / SJF / fair-share / priority policies and a policy designed for
  interactive work;
- use of LooseLeaf-specific signals (warm workers, restore cost, expected
  runtime, locality);
- a study of the latency-vs-utilization trade-off;
- a monitoring framework;
- evaluation of utilization, queueing delay, completion time, p95/p99
  interactive latency, throughput, fairness, and cache hit rates.

Our proposal added three things: prefetch ablations, reservation sweeps,
and the instructor's suggestion to predict a cell's runtime from hints in
its code, such as loop steps.

**What this report delivers.**

1. **A shared scheduling module** (`sim/src/looseleaf_sim/policies.py`) that
   is pure over a read-only `SchedState`. The same objects drive the
   simulator, a real-GPU testbed, and the LooseLeaf backend.
2. **Seven policies:**
   - `default` (LooseLeaf today: admit or fail, then retry), FIFO,
     predicted SJF, fair share, and static priority;
   - the October `aware` (v1);
   - a re-designed, tuned **LooseLeaf-aware v2**.

   Mechanisms that can be combined with any of them: three prefetch
   admission gates (off / always / selective), a prefetch reserve, and an
   *interactive reserve* that keeps capacity for short cells.
3. **Runtime prediction from code.** A static-feature extractor (loop trip
   counts, work counts, batch, sizes). A **loop-steps hint** that rescales
   a cell's last runtime when its loop constants are edited. A **learned
   predictor trained on the GPU** from 419 PyTorch notebook cells measured
   on the GTX 1650 SUPER. A hybrid of the two.
4. **A calibrated simulator.** Every cost comes from measurements on this
   GPU. The simulator models per-template state residency and GPU
   time-sharing. Two corrections to the original simulator are explained
   in §5.4: prefetch arms with unequal load, and a double admission.
5. **A real-GPU testbed.** It runs the simulator's engine in real time
   against slot-worker processes on the GPU (real restores, real cells,
   real evictions). It is used to validate the simulator.
6. **A flag-guarded integration into the LooseLeaf backend**
   (`backend/looseleaf_backend/admission.py`), with tests: runs queue
   under the configured policy instead of failing, and cold prefetches pass
   the policy's gate.
7. **A monitoring framework.** The simulator and testbed share one event
   log and time-series format, and the testbed adds NVML GPU sampling and
   dashboards. All metrics are listed in §5.3.

## 2. Background: the admission path today

```
/run     → route(): static tag → placement.place_gpu()  [warm worker? → free slot? → GreedyDual victim]
         → acquire_gpu_worker(): warm hit → reuse; else pool.acquire() → zygote fork → ready
         → DispatchError("No GPU containers available") when exhausted   (user re-runs the cell)
/prefetch → same placement (may evict) → warm worker: /warmup  |  cold: mailbox + spawn → RESERVED
```

GreedyDual gives each idle worker the priority *L(s) = H_s + c(s)*. *c* is
the number of bytes of resident state (what an eviction throws away and a
restore must reload), and *H_s* is the host clock when that state last
changed. Victims are chosen keep-warm first, then RESERVED, each by minimum
*L* with an LRU tie-break (appendix of the LooseLeaf paper). Prefetches
come from the edit window. A run that arrives while its prefetch is still in
flight *attaches* to it. A prefetch that hits a warm worker is a hot-path
`/warmup`.

## 3. Design

### 3.1 The scheduling layer

A policy is an object with four methods over a read-only `SchedState`:

- `key()` (ordering),
- `choose_host()` (placement: a free slot, or an eviction),
- `choose_victim()`,
- `admit_prefetch()` (the gate).

`SchedState` exposes hosts and slots, sessions with their worker state
(BUSY / STARTING / WARMING / IDLE / RESERVED) and GreedyDual *L*, the
runtime predictor, per-user attained GPU time, prefetch statistics, and
the queued runs. Policies never mutate state. The admission loop asks
`policy.next(pending, state)` for one decision at a time and applies it.
Warm hits never reach the policy, because the GPU is already held by that
session.

### 3.2 Policies

| policy | ordering | notes |
|---|---|---|
| `default` | none: admit on arrival or fail | the user retries after 5 s (LooseLeaf today) |
| `fifo` | arrival | |
| `sjf` | predicted execution time | uses any predictor (§3.5) |
| `fair` | least attained GPU-seconds (optionally decayed) | |
| `priority` | static per-user class, FIFO inside | |
| `aware_v1` | `(pred + cost)·(1 + 0.5·usage_norm) − 0.1·wait` | October version; usefulness-gated prefetch |
| **`aware` (v2)** | runs first; requests waiting > 15 min first; else SJF on predicted runtime **+ estimated cold-start cost** in factor-2 size buckets, **fair-share tie-break** inside a bucket | cost/locality-aware host choice; **selective prefetch gate**; parameters chosen on validation seeds (§6.6) |

The estimated cold-start cost is eviction + zygote spawn + import-cache
miss + restore of the cell's referenced bytes, at local or cross-host
bandwidth. It is LooseLeaf's restore model and locality, used as a
scheduling signal. When placing a run, v2 picks the host with the cheapest
estimated start, so a local eviction can beat a remote free slot.

### 3.3 Prefetch admission gates

A *cold* prefetch (the session has no worker) asks for a GPU slot ahead of
a run that has not arrived yet. It holds that slot RESERVED, and it may
evict someone's warm worker to get it. Gates decide whether it may,
independently of the ordering. This makes the October deck's next step
possible: hold the ordering fixed (SJF with cell history) and vary only the
gate.

- `off` — never admit.
- `always` — admit whenever placement finds capacity (LooseLeaf today).
- `selective` — admit only if *demand is low and reuse is likely*:
  - no run is queued;
  - at most 75% of slots are executing, starting or warming;
  - the user's prefetches usually turn into runs (≥ 50%, with the benefit
    of the doubt below 3 prefetches);
  - an eviction may only displace a keep-warm worker, never another
    session's RESERVED one.

### 3.4 Latency vs utilization: reserving idle capacity

There are two knobs. The original *prefetch reserve* stops prefetches from
taking the last *k* free slots. The new **interactive reserve** stops runs
predicted to take longer than 10 s from taking the last *k* *available*
slots (free, or held by an evictable idle worker). Those slots stay for
short, interactive cells. Utilization drops because slots sit idle on
purpose, and long cells wait longer.

### 3.5 Predicting a cell's runtime from its code

`features.py` is a standard-library AST pass over a cell. It can resolve
constants from upstream cells, as the LooseLeaf analyzer can. It extracts
27 features:

- loop trip counts (`range(...)`, `while i < N`, comprehensions, helpers
  called inside loops), giving `iter_total`, the innermost iterations
  summed over loop nests;
- calls, model forwards, `backward`, optimizer steps, matmuls, convolutions
  and host syncs, each weighted by the enclosing trip counts;
- batch size, the largest constant, elements allocated by tensor
  factories, and parameters of layers built in the cell;
- `epochs=` / `steps=` keyword hints;
- the static class (training / inference / other) and API flags;
- the bytes of state the cell references (from the session manifest).

Predictors:

- **`hint`** — cell history (an EWMA keyed by user and code hash). When the
  user *edits* a cell, the code hash changes but the notebook cell id does
  not. `hint` then rescales the cell's last runtime by
  `(iters_new/iters_old)^1.0 · (batch_new/batch_old)^0.5`. These exponents
  match a least-squares fit on the corpus (§6.1).
- **`learned`** — the network trained on the GPU (§4.2). It predicts
  log(runtime) = log(iterations) + f(features): the loop count is a fixed
  offset, and the network learns the per-iteration cost. Inputs are clamped
  to the training range.
- **`hybrid`** — `hint`, falling back to `learned` for cells with no
  history.

## 4. Implementation

### 4.1 Simulator (`sim/`)

The simulator is a discrete-event model of the admission path above,
written in the standard library only. This project added:

- per-template **state residency**: a warm worker that already holds a
  cell's template state restores nothing;
- **processor sharing** when several slots share one GPU, at the measured
  aggregate-throughput curve *s(n)*;
- the interactive reserve;
- a monitor time series;
- predicted runtimes on every run, so prediction error can be scored on the
  runs the scheduler actually saw;
- `CorpusWorkload` (below);
- a JSON-calibrated `CostModel`.

There are 72 tests, including invariant checks after every event (slots
never oversubscribed, every run executed exactly once).

### 4.2 GPU corpus, calibration and the learned predictor (`gpu/`)

`gpu/corpus.py` generates 68 notebook *templates*: a setup cell (data,
model, optimizer) with 3–7 *variants*. Variants are cells that differ only
in loop constants, the way a user edits and re-runs a cell. The templates
cover 12 families. `gpu/measure.py` times every variant on the GTX 1650
SUPER in a worker process:

- `cuda.synchronize()` around each run, 1–3 runs, median taken;
- peak memory, plus the bytes of state the cell references and the bytes it
  defines;
- no failures in the run.

A second pass adds one long variant per training or generation template,
scaled to 15–60 s using its measured runtime. That makes 419 cells:

| family | cells | static class | runtime range (s) | median (s) | peak memory (MB) |
|---|---|---|---|---|---|
| mlp_train | 47 | training | 0.086–36.2 | 1.49 | 335 |
| cnn_train | 42 | training | 0.051–52.8 | 1.24 | 489 |
| transformer_train | 42 | training | 0.075–58.1 | 2.72 | 1009 |
| rnn_train | 41 | training | 0.040–52.6 | 1.35 | 703 |
| helper_train | 28 | training | 0.042–27.2 | 1.46 | 217 |
| inference | 42 | inference | 0.007–57.5 | 0.91 | 538 |
| lm_generate | 28 | inference | 0.033–43.2 | 0.27 | 296 |
| eval_metrics | 36 | inference | 0.019–5.1 | 0.54 | 342 |
| kmeans | 36 | other | 0.012–0.5 | 0.12 | 165 |
| matmul | 23 | other | 0.001–112.4 | 0.44 | 272 |
| linalg | 18 | other | 0.029–2.4 | 0.24 | 128 |
| preprocess | 36 | other | 0.022–4.2 | 0.44 | 1745 |

`gpu/calibrate.py` measures every cost-model input on the same machine
(§6.0). `gpu/train_predictor.py` trains the predictor with PyTorch **on
CUDA**: AdamW, Huber loss on log(runtime), a 3-seed ensemble. It compares
the predictor with gradient boosting, a log-linear model and class/global
priors under three protocols:

- random 5-fold;
- unseen *template* (a new notebook);
- unseen *family* (code unlike anything in training).

It exports the ensemble as JSON. The simulator evaluates it in pure Python,
and the trainer checks that this matches torch to 1e-6.

### 4.3 Real-GPU testbed (`testbed/`)

The testbed *is* the simulator's engine (`RealTimeSimulator`), run in wall
time. Its four costly transitions become real commands to K slot-worker
processes on the GPU, and the workers' replies drive the event loop:

| transition | real command |
|---|---|
| spawn | slot reset + the measured CUDA-init delay |
| restore | `torch.load(map_location="cuda")` of the template's checkpointed state |
| execute | the cell's real code |
| evict | free GPU state |

Everything else is literally the same code: queueing, the policy objects,
GreedyDual, mailbox and attach, reserved TTLs. A comparison with the
simulator therefore tests the cost model, not two implementations. An NVML
thread samples GPU utilization and memory at 4 Hz. Each run produces an
event log, a time series, a summary and a dashboard.

### 4.4 Backend integration (`backend/looseleaf_backend/admission.py`)

`LOOSELEAF_SCHED_POLICY` (default `default`, which means *off*) turns on an
`AdmissionQueue`. `dispatcher.acquire_worker` routes GPU-targeted runs
through it:

- a warm hit bypasses the queue;
- otherwise, if nothing is waiting, the run tries to acquire directly;
- on exhaustion it waits.

A background loop builds a `SchedState` from the Redis pool (`RedisPoolView`
reads free devices, BUSY / RESERVED / IDLE markers and GreedyDual *L*). It
asks the policy for the next decision and grants that ticket; the granted
run then acquires through today's path. Grants in flight count as claimed
slots. A run that loses a race to another server is re-queued with its
original arrival time. After a timeout it raises the old `DispatchError`.

Placement and victim choice stay in `placement.py`. Run completions feed
fair-share usage and the predictor. `/prefetch` asks the policy's gate
before placement can evict anyone. `RunRequest` has an optional `user`.

The integration consists of 14 new tests on Windows (an in-memory pool and
a real `RedisGpuPool` on fakeredis) and E10. The existing backend tests that
run on Windows still pass.

### 4.5 Monitoring framework

`looseleaf_sim/monitor.py` defines one per-request event row:

- arrival, admission, start and finish times;
- placement host;
- warm / prefetch hit, eviction and cross-host flags;
- retries;
- restore seconds and bytes;
- the predicted runtime.

It can rebuild a result from rows, so `metrics.summarize` computes
identical metrics for a simulated and a measured run. The engine samples
queue lengths and slot states. The testbed adds NVML utilization and memory
(`testbed/report.py` draws dashboards).

## 5. Methodology

### 5.1 Workloads

**Corpus workload** (default). Closed-loop users, each with a 6-cell
notebook drawn from the corpus (30% training templates). Each cycle:
think (exp., mean 20 s) → edit window, during which a prefetch is sent →
run after the window (exp., mean 5 s) → wait for completion. 30% of runs
follow an edit that switches the cell to another variant of its template.
10% of notebook cells need packages missing from the import cache (+2.7 s
on a cold start). Runtimes are the measured medians × lognormal noise (CV
5%, the measured run-to-run variation is 1.7%). Speculation-heavy users
fire extra prefetches for cells they never run.

**Synthetic workload.** The October setting (placeholder costs, synthetic
cell sizes), kept for continuity.

**Defaults.** 4 GPUs on one host. 4 h simulated with a 10-minute warm-up
excluded. 5 seeds, mean ± 95% CI (t-distribution).

Users draw from per-user random streams, so every configuration compared
on a seed sees the *same* users thinking, editing and choosing cells at the
same times. Comparisons are paired.

### 5.2 Calibration

All costs come from §6.0. The two inputs that cannot be measured on one
Windows machine are documented constants: the zygote fork and app-init
time (50 ms) and the cross-host pull bandwidth (1 GB/s, roughly 10 GbE).
E7 sweeps both directions.

### 5.3 Metrics

| metric | definition |
|---|---|
| cell-start latency | started − first submission, including queueing, retries, spawn, restore. p50/p95/p99 and maximum, also per static class |
| queueing delay | admitted − first submission |
| completion time | finished − first submission; slowdown = completion / runtime |
| GPU utilization | useful work (solo-speed runtime seconds) per GPU-second. NVML utilization is also reported on the testbed |
| throughput | completed cells per minute |
| fairness | Jain's index over per-user service/demand, and over per-user 1/mean-slowdown |
| cache hit rates | warm-hit (the run found its session's worker) and prefetch-hit (the run found its own cell prepared). Also evictions, restored GB, cross-host restores |
| predictor accuracy | mean \|log(pred/actual)\|, share within 2×, Spearman rank correlation, all at submission time |

### 5.4 Two corrections to the October simulator

1. **Prefetch arms carried different load.** With prefetch off, the
   synthetic workload skipped the edit window, so users submitted runs
   ~25% faster. The "off" arm offered more load than the "on" arm (at 12
   users, 18.0 vs 15.4 cells/min). The edit window is now always drawn,
   and prefetch-off only drops the prefetch request. Using the original
   code at default flags, we could not reproduce the deck's Result 1
   (prefetch-on p95 48.5 vs 29.8 s at 16 users). There, prefetch *helped*
   at both 12 and 16 users, for FIFO and SJF. The deck's exact command
   lines are not in the repository.
2. **Double admission.** A cold prefetch admitted by evicting a worker left
   its session unadmitted until `/evict` finished. A run arriving in that
   window was admitted *again*. In the simulator that evicted a second
   victim for nothing. On the testbed it orphaned a worker process, which
   is how we found it. Sessions waiting on an eviction now behave as
   STARTING: a run attaches and a prefetch goes to the mailbox. There are
   regression tests for both corrections.

### 5.5 Out-of-fold predictions

The learned model is trained on the corpus, and simulations draw their
cells from the same corpus. To avoid scoring the model on its training
data, simulations use each cell's prediction from the model trained
*without that cell's template* (`results/predictor_oof.csv`).
`unseen family` and in-sample variants are reported in E6.

## 6. Results

Unless stated otherwise:
- the setting is the corpus workload, calibrated costs, 4 GPUs, 4 h
  simulated, 5 seeds;
- figures show mean ± 95% CI;
- **p95 means cell-start latency over all runs submitted in the window**.
  A run that never started counts its wait so far, and a run the user
  abandoned counts its wait until they gave up. This matters (§6.2):
  percentiles over completed runs alone hide starvation.

### 6.0 What the GPU measurements say

| measurement | value | cost-model input |
|---|---|---|
| cold `import torch` (fresh interpreter) | 2.72 s | `import_s` (import-cache miss) |
| CUDA context creation | 160 ms, 99 MB | `spawn_s` = 0.05 s fork/app init (assumed) + this |
| restore, pinned host → GPU | 13.4 GB/s | arena-like path (`calibration_pinned.json`) |
| restore, pageable host → GPU | 6.4 GB/s | – |
| restore, `torch.load` from page cache → GPU | 1.66 GB/s | `restore_bw_local` (testbed's store) |
| checkpoint, `torch.save` GPU → page cache | 0.57 GB/s | not modelled (see text) |
| evict (drop state, `empty_cache`) | 42 ms | `evict_s` = this + 10 ms RPC (assumed) |
| slot reset for a new session | 65 ms | testbed `assign` |
| GPU time-sharing throughput s(2), s(3), s(4) | 0.74, 0.74, 0.73 | `gpu_share_speedup` (processor sharing) |

Three measurements shape everything after this section.

1. **Restore path.** Restoring state with `torch.load` from the page cache
   runs at 1.66 GB/s. A pinned host buffer, which is what LooseLeaf's
   arena provides, reaches 13.4 GB/s. The pinned arena is worth 8× on every
   restore.
2. **Import vs CUDA init.** A cold `import torch` costs 2.7 s, which is 17×
   the cost of creating a CUDA context (0.16 s). On this machine,
   import-cache misses, not CUDA initialisation, dominate a cold start.
   LooseLeaf's zygote import cache targets exactly that.
3. **GPU time-sharing.** Two or more processes time-sharing the GPU reach
   only **74%** of one process's aggregate throughput. With one co-runner,
   each runs 2.7× slower. A training loop and large matmuls behave alike.
   Co-located warm workers therefore cost a quarter of the GPU whenever
   they execute at the same time (§6.4, §6.8).

### 6.1 Predicting a cell's runtime from its code

![predictor training](figures/predictor_training.png)

Each cell shows log-MAE / share within 2× / Spearman, over all 419 cells,
with each cell predicted by a model that did not see it:

| model | random 5-fold | unseen template | unseen family |
|---|---|---|---|
| MLP + iteration offset (deployed) | 0.56 / 0.69 / 0.92 | 0.64 / 0.63 / 0.89 | 2.53 / 0.22 / 0.56 |
| MLP, plain | 0.49 / 0.75 / 0.92 | 0.63 / 0.69 / 0.88 | 3.20 / 0.14 / 0.40 |
| gradient boosting (CPU) | 0.47 / 0.77 / 0.94 | 0.71 / 0.61 / 0.87 | 1.17 / 0.41 / 0.72 |
| log-linear (iters, batch, bytes) | 1.18 / 0.37 / 0.65 | 1.20 / 0.36 / 0.63 | 1.42 / 0.30 / 0.51 |
| static-class mean | 1.44 / 0.32 / 0.36 | 1.45 / 0.33 / 0.36 | 1.48 / 0.31 / 0.34 |
| global mean | 1.61 / 0.27 / -0.03 | 1.61 / 0.28 / -0.07 | 1.65 / 0.27 / -0.45 |

**From code alone, cells in an unseen notebook can be ordered well enough
for SJF.** With no history at all, the deployed GPU-trained MLP ranks cells
from a held-out template with Spearman 0.89, and 63% of its predictions are
within 2×. The runtimes span five orders of magnitude (1 ms to 112 s).

Generalising to an entirely new *kind* of code is much harder:
- unseen-family errors are large for every model;
- the iteration offset raises the MLP's rank correlation from 0.40 to 0.56;
- gradient boosting, trained on the CPU, does best (0.72), because trees
  saturate outside the training range where ReLU networks extrapolate.

| rule | iteration exponent | batch exponent | log-MAE | within 2× | Spearman | pairs |
|---|---|---|---|---|---|---|
| default(1,0.5) | 1.00 | 0.50 | 0.49 | 0.76 | 0.92 | 2296 |
| fitted | 1.03 | 0.47 | 0.49 | 0.75 | 0.92 | 2296 |
| no_rescale | 0.00 | 0.00 | 2.03 | 0.16 | 0.23 | 2296 |

**The loop-steps hint, quantified.** When a user edits a cell's loop
constants, the old runtime scaled by the change in loop iterations and
batch size predicts the new one with log-MAE 0.49 (76% within 2×). That is
as good as the best learned model on random splits. Without rescaling, the
old runtime is off by e^2.03 ≈ 7.6× on average. Fitting the exponents gives
iterations^1.03 · batch^0.47: runtime is linear in loop steps on this GPU.
The GBM's most important features agree. They are the work counts weighted
by trip count (calls 0.32, model forwards 0.20) and allocated elements
(0.11). Loop structure carries the signal, not cell length.

**Inside the scheduler (E6).** SJF at 40 users:

![E6](figures/e6_predictors.png)

| predictor | p95, no edits | p95, 30% edited | p95, 60% edited | log-MAE / Spearman (30%) |
|---|---|---|---|---|
| oracle | 29.3 ± 3.84 | 34.6 ± 4.21 | 35.2 ± 2.23 | 0.00 / 1.00 |
| hybrid | 30.0 ± 2.86 | 36.0 ± 4.07 | 35.9 ± 1.50 | 0.08 / 0.99 |
| hint | 29.8 ± 3.16 | 34.8 ± 2.54 | 36.6 ± 2.00 | 0.08 / 0.99 |
| ewma | 29.8 ± 3.16 | 36.5 ± 4.39 | 37.7 ± 1.94 | 0.21 / 0.92 |
| learned | 32.3 ± 4.32 | 36.0 ± 1.47 | 38.4 ± 2.56 | 0.69 / 0.87 |
| class | 95.6 ± 41.0 | 97.6 ± 30.0 | 102 ± 27.7 | 2.38 / 0.33 |
| session_mean | 45.3 ± 12.3 | 67.4 ± 13.8 | 71.5 ± 15.5 | 2.18 / 0.17 |
| constant | 46.5 ± 14.5 | 48.3 ± 10.8 | 52.0 ± 8.75 | 2.64 / – |

SJF is only as good as its predictor.
- With history-based predictors it is within noise of the oracle
  (30–38 s vs 29–35 s).
- With a class prior, session mean or constant it degrades to 46–102 s.
- Edits are where the loop-steps hint pays off. When 30% of runs follow an
  edit, plain cell history's error rises to 0.21 log-MAE, and hint and
  hybrid stay at 0.08 (Spearman 0.99).

| predictor | in-sample model | unseen template (default) | unseen family |
|---|---|---|---|
| learned | 36.9 ± 2.86 (err 0.46) | 36.0 ± 1.47 (err 0.69) | 53.7 ± 6.25 (err 3.06) |
| hybrid | 34.9 ± 3.20 (err 0.08) | 36.0 ± 4.07 (err 0.08) | 35.6 ± 4.38 (err 0.08) |

The out-of-fold variants isolate the learned model's role. If it must
predict code families it never saw, SJF with the learned model alone falls
to 53.7 s. The hybrid is unaffected (35.6 s), because cell history takes
over after a cell's first run. **Hence the design: history first, the
loop-steps rescaling for edited cells, and the learned model only as a
cold-start prior.**

### 6.2 Policies under load (E1, E2)

![E1](figures/e1_load_4gpu.png)

p95 cell-start latency (s), 4 GPUs:

| users | default | FIFO | SJF | fair | priority | aware v1 | aware v2 |
|---|---|---|---|---|---|---|---|
| 8 | 2.35 ± 1.50 | 1.95 ± 1.50 | 1.88 ± 1.40 | 2.01 ± 1.38 | 1.90 ± 1.44 | 1.86 ± 1.45 | 1.71 ± 1.37 |
| 16 | 12.1 ± 5.31 | 8.12 ± 2.99 | 6.31 ± 1.86 | 7.50 ± 2.58 | 8.16 ± 2.93 | 5.96 ± 1.50 | 5.80 ± 1.30 |
| 24 | 33.1 ± 11.2 | 20.4 ± 7.62 | 16.5 ± 6.22 | 22.4 ± 9.05 | 25.1 ± 10.1 | 14.2 ± 5.35 | 15.2 ± 5.93 |
| 32 | 58.4 ± 17.9 | 35.9 ± 10.4 | 32.0 ± 9.08 | 47.3 ± 15.8 | 57.7 ± 21.1 | 28.7 ± 9.55 | 29.3 ± 10.9 |
| 40 | 86.9 ± 18.8 | 48.3 ± 10.8 | 36.0 ± 4.07 | 73.7 ± 27.8 | 109 ± 47.8 | 37.4 ± 7.23 | 42.4 ± 10.7 |
| 48 | 99.1 ± 2.60 | 64.0 ± 10.4 | 33.8 ± 2.80 | 113 ± 35.3 | 182 ± 48.6 | 85.9 ± 58.3 | 83.9 ± 38.4 |
| 56 | 100 | 78.4 ± 7.21 | 31.7 ± 2.91 | 158 ± 55.2 | 275 ± 65.4 | 177 ± 92.6 | 180 ± 59.2 |
| 64 | 100 | 90.4 ± 5.72 | 31.1 ± 1.99 | 196 ± 46.6 | 163 ± 109 | 240 ± 61.4 | 229 ± 29.8 |

Median (s):

| users | default | FIFO | SJF | fair | priority | aware v1 | aware v2 |
|---|---|---|---|---|---|---|---|
| 8 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 16 | 0.28 ± 0.02 | 0.29 ± 0.02 | 0.29 ± 0.02 | 0.29 ± 0.02 | 0.29 ± 0.02 | 0.29 ± 0.02 | 0.28 ± 0.02 |
| 24 | 1.60 ± 2.62 | 2.00 ± 1.57 | 1.17 ± 0.74 | 0.95 ± 0.61 | 1.31 ± 0.99 | 1.15 ± 0.68 | 1.04 ± 0.68 |
| 32 | 7.29 ± 3.37 | 8.29 ± 3.84 | 2.57 ± 0.77 | 2.51 ± 1.04 | 4.18 ± 1.77 | 2.60 ± 0.89 | 2.50 ± 0.87 |
| 40 | 11.8 ± 3.35 | 17.5 ± 6.05 | 2.69 ± 0.40 | 3.10 ± 0.74 | 6.30 ± 1.84 | 2.85 ± 0.38 | 2.97 ± 0.56 |
| 48 | 15.1 ± 0.67 | 27.9 ± 6.83 | 2.65 ± 0.50 | 3.29 ± 0.69 | 7.78 ± 1.42 | 2.80 ± 0.31 | 3.15 ± 0.54 |
| 56 | 20.1 ± 0.62 | 39.1 ± 6.35 | 2.53 ± 0.42 | 3.36 ± 0.67 | 9.38 ± 1.71 | 2.82 ± 0.32 | 3.66 ± 0.62 |
| 64 | 22.1 ± 3.01 | 48.1 ± 3.35 | 2.43 ± 0.26 | 3.28 ± 0.45 | 11.4 ± 0.83 | 2.85 ± 0.24 | 4.10 ± 0.45 |

Aware v2 against each baseline, as a paired per-seed change in p95
(bold = the 95% CI excludes 0):

| pool | users | vs default | vs FIFO | vs SJF | vs aware v1 |
|---|---|---|---|---|---|
| 4 GPUs | 8 | **-32% ± 18** | -13% ± 20 | **-12% ± 9** | -8% ± 10 |
| 4 GPUs | 16 | **-48% ± 20** | **-25% ± 17** | -7% ± 11 | -2% ± 7 |
| 4 GPUs | 24 | **-55% ± 4** | **-26% ± 5** | **-8% ± 4** | **+7% ± 5** |
| 4 GPUs | 32 | **-51% ± 5** | **-20% ± 11** | -10% ± 16 | +1% ± 5 |
| 4 GPUs | 40 | **-51% ± 8** | **-12% ± 12** | **+17% ± 16** | **+13% ± 10** |
| 4 GPUs | 48 | -16% ± 38 | +29% ± 45 | **+145% ± 101** | +11% ± 41 |
| 8 GPUs | 16 | -11% ± 15 | -14% ± 21 | -13% ± 21 | -7% ± 12 |
| 8 GPUs | 32 | **-36% ± 23** | -6% ± 11 | +3% ± 6 | +4% ± 6 |
| 8 GPUs | 48 | **-63% ± 6** | **-33% ± 8** | **-23% ± 3** | -1% ± 4 |
| 8 GPUs | 64 | **-56% ± 1** | **-13% ± 7** | +3% ± 6 | **+7% ± 3** |
| 8 GPUs | 80 | **-60% ± 6** | **-14% ± 12** | **+56% ± 18** | **+17% ± 7** |

**Three regimes.**

1. **Light load** (8 users on 4 GPUs). Every policy is fast: p95 ≤ 2.4 s,
   and most runs start instantly because their cell was prefetched. v2 is
   12% better than SJF, mostly through selective prefetching.
2. **Moderate load** (16–32 users; GPU utilization 0.5–0.8). Ordering
   matters.
   - Today's fail-and-retry is worst. At 32 users users abandon ~100 runs
     per seed, and p95 is 58 s.
   - Queueing in arrival order (FIFO) brings that to 36 s, and size-based
     ordering to 29–32 s.
   - v2 is 20–26% better than FIFO and 8–10% better than SJF (significant
     at 24 users). The gains come from adding each cell's cold-start cost
     to its size, and from prefetching selectively.
   - On 8 GPUs at 48 users, v2 is 23% better than SJF and 33% better than
     FIFO.
3. **Overload** (≥ 40 users on 4 GPUs, ≥ 80 on 8). Demand exceeds capacity,
   and the policies differ in *who* waits:

| users | policy | p95, completed runs (s) | p95, all runs (s) | longest wait (s) | never started | abandoned | Jain | cells/min |
|---|---|---|---|---|---|---|---|---|
| 32 | default | 55.3 ± 15.2 | 58.4 ± 17.9 | 103 | 12.6 | 102 | 1.000 | 43.3 |
| 32 | FIFO | 35.9 ± 10.4 | 35.9 ± 10.4 | 82.5 | 6.8 | 0 | 1.000 | 47.1 |
| 32 | SJF | 31.9 ± 9.06 | 32.0 ± 9.08 | 3,046 | 7.2 | 0 | 1.000 | 50.2 |
| 32 | fair | 47.4 ± 15.8 | 47.3 ± 15.8 | 436 | 5.0 | 0 | 1.000 | 49.5 |
| 32 | priority | 57.7 ± 21.1 | 57.7 ± 21.1 | 198 | 10.6 | 0 | 1.000 | 46.1 |
| 32 | aware v1 | 28.6 ± 9.55 | 28.7 ± 9.55 | 769 | 7.2 | 0 | 1.000 | 51.6 |
| 32 | aware v2 | 29.2 ± 10.8 | 29.3 ± 10.9 | 847 | 5.2 | 0 | 1.000 | 51.9 |
| 48 | default | 80.8 ± 5.40 | 99.1 ± 2.60 | 104 | 27.6 | 828 | 0.996 | 44.9 |
| 48 | FIFO | 64.0 ± 10.4 | 64.0 ± 10.4 | 113 | 25.2 | 0 | 1.000 | 48.0 |
| 48 | SJF | 33.4 ± 2.72 | 33.8 ± 2.80 | 13,576 | 19.0 | 0 | 0.943 | 55.8 |
| 48 | fair | 111 ± 35.0 | 113 ± 35.3 | 1,863 | 20.6 | 0 | 1.000 | 54.3 |
| 48 | priority | 182 ± 47.3 | 182 ± 48.6 | 660 | 24.8 | 0 | 0.999 | 46.7 |
| 48 | aware v1 | 81.9 ± 56.0 | 85.9 ± 58.3 | 1,690 | 21.4 | 0 | 0.999 | 56.0 |
| 48 | aware v2 | 80.4 ± 34.4 | 83.9 ± 38.4 | 1,137 | 22.8 | 0 | 0.999 | 55.2 |
| 64 | default | 88.1 ± 3.15 | 100 | 104 | 34.0 | 2,010 | 0.992 | 45.5 |
| 64 | FIFO | 90.3 ± 5.53 | 90.4 ± 5.72 | 139 | 41.8 | 0 | 1.000 | 47.6 |
| 64 | SJF | 30.3 ± 1.89 | 31.1 ± 1.99 | 13,734 | 33.4 | 0 | 0.896 | 58.5 |
| 64 | fair | 189 ± 45.9 | 196 ± 46.6 | 2,378 | 33.2 | 0 | 1.000 | 56.2 |
| 64 | priority | 126 ± 102 | 163 ± 109 | 2,283 | 41.6 | 0 | 0.995 | 46.5 |
| 64 | aware v1 | 233 ± 59.7 | 240 ± 61.4 | 1,910 | 36.6 | 0 | 0.999 | 57.4 |
| 64 | aware v2 | 228 ± 29.4 | 229 ± 29.8 | 1,135 | 39.8 | 0 | 0.999 | 54.6 |

- **SJF** keeps p95 near 31 s, even counting never-started runs, because
  only ~0.2% of runs starve. Those runs wait up to **3.8 hours**, and
  per-user service collapses (Jain 0.94 at 48 users, 0.90 at 64).
- **Aware v2**'s aging bounds every wait to ~19 minutes and keeps Jain at
  0.999. Its p95 grows past SJF's (84 vs 34 s at 48 users); it ties SJF
  around 40 users.
- **FIFO** has the smallest worst case (≤ 139 s) but the worst median (48 s
  at 64 users).
- **Fail-and-retry** abandons 830–2,600 runs per seed, and its 100 s p95 is
  the retry limit, not service.
- **Static priority and plain fair share** are the worst policies under
  load. Ordering by user rather than by cell size lets long cells block
  short ones (fair share: 113 s at 48 users).

Aware v1, the October policy, behaves like v2 below saturation (its
cost-aware size is the same idea). Above saturation its linear aging lets
waits reach 1,700–1,900 s.

8 GPUs on 2 hosts (cross-host restores at 1 GB/s):

| users | default | FIFO | SJF | fair | priority | aware v1 | aware v2 |
|---|---|---|---|---|---|---|---|
| 16 | 1.20 ± 1.31 | 1.23 ± 1.31 | 1.21 ± 1.28 | 1.24 ± 1.31 | 1.29 ± 1.27 | 1.13 ± 1.23 | 1.08 ± 1.25 |
| 32 | 6.89 ± 3.34 | 4.31 ± 0.95 | 3.90 ± 0.66 | 4.05 ± 0.73 | 4.31 ± 0.83 | 3.88 ± 0.65 | 4.00 ± 0.54 |
| 48 | 27.3 ± 7.06 | 15.4 ± 4.28 | 13.6 ± 5.35 | 18.6 ± 8.12 | 22.0 ± 8.02 | 10.5 ± 3.71 | 10.4 ± 4.04 |
| 64 | 56.3 ± 5.13 | 28.5 ± 2.22 | 23.9 ± 1.04 | 44.9 ± 4.86 | 62.4 ± 9.09 | 23.1 ± 1.71 | 24.7 ± 1.69 |
| 80 | 89.3 ± 2.75 | 41.5 ± 1.85 | 22.9 ± 1.65 | 73.5 ± 15.9 | 134 ± 18.4 | 30.5 ± 4.15 | 35.8 ± 6.02 |
| 96 | 100 | 53.4 ± 3.47 | 22.3 ± 1.55 | 112 ± 32.9 | 235 ± 32.2 | 99.1 ± 51.9 | 109 ± 52.1 |
| 112 | 100 | 64.1 ± 2.31 | 22.1 ± 1.94 | 155 ± 51.3 | 134 ± 118 | 181 ± 57.8 | 194 ± 28.7 |

| users | policy | p95, completed runs (s) | p95, all runs (s) | longest wait (s) | never started | abandoned | Jain | cells/min |
|---|---|---|---|---|---|---|---|---|
| 48 | default | 27.3 ± 7.06 | 27.3 ± 7.06 | 98.3 | 7.6 | 7 | 1.000 | 81.2 |
| 48 | FIFO | 15.4 ± 4.28 | 15.4 ± 4.28 | 39.5 | 7.6 | 0 | 1.000 | 85.8 |
| 48 | SJF | 13.6 ± 5.30 | 13.6 ± 5.35 | 313 | 3.6 | 0 | 1.000 | 88.5 |
| 48 | fair | 18.6 ± 8.10 | 18.6 ± 8.12 | 188 | 6.0 | 0 | 1.000 | 87.4 |
| 48 | priority | 22.0 ± 7.92 | 22.0 ± 8.02 | 94.6 | 6.8 | 0 | 1.000 | 85.2 |
| 48 | aware v1 | 10.5 ± 3.70 | 10.5 ± 3.71 | 186 | 3.0 | 0 | 1.000 | 90.5 |
| 48 | aware v2 | 10.4 ± 4.04 | 10.4 ± 4.04 | 187 | 3.2 | 0 | 1.000 | 90.6 |
| 80 | default | 70.3 ± 0.05 | 89.3 ± 2.75 | 104 | 38.8 | 726 | 0.999 | 89.2 |
| 80 | FIFO | 41.5 ± 1.85 | 41.5 ± 1.85 | 74.4 | 26.0 | 0 | 1.000 | 94.5 |
| 80 | SJF | 22.6 ± 1.64 | 22.9 ± 1.65 | 13,605 | 26.8 | 0 | 0.959 | 107.8 |
| 80 | fair | 72.6 ± 14.9 | 73.5 ± 15.9 | 1,468 | 27.2 | 0 | 1.000 | 104.7 |
| 80 | priority | 134 ± 18.5 | 134 ± 18.4 | 346 | 34.6 | 0 | 0.999 | 91.3 |
| 80 | aware v1 | 30.0 ± 3.97 | 30.5 ± 4.15 | 1,650 | 30.2 | 0 | 0.999 | 109.6 |
| 80 | aware v2 | 35.2 ± 5.68 | 35.8 ± 6.02 | 1,115 | 28.6 | 0 | 0.999 | 108.9 |
| 112 | default | 84.1 ± 2.63 | 100 | 104 | 59.2 | 2,579 | 0.995 | 93.8 |
| 112 | FIFO | 64.1 ± 2.36 | 64.1 ± 2.31 | 96.9 | 63.0 | 0 | 1.000 | 96.9 |
| 112 | SJF | 21.6 ± 1.86 | 22.1 ± 1.94 | 13,749 | 48.2 | 0 | 0.915 | 115.4 |
| 112 | fair | 149 ± 47.2 | 155 ± 51.3 | 2,075 | 55.4 | 0 | 1.000 | 111.5 |
| 112 | priority | 124 ± 106 | 134 ± 118 | 2,095 | 71.4 | 0 | 0.996 | 94.2 |
| 112 | aware v1 | 173 ± 56.4 | 181 ± 57.8 | 1,815 | 58.0 | 0 | 0.999 | 116.2 |
| 112 | aware v2 | 190 ± 28.5 | 194 ± 28.7 | 1,170 | 61.8 | 0 | 0.999 | 112.5 |

The 8-GPU pool shows the same three regimes at twice the load. The October
deck's synthetic setting does too:

![E1s](figures/e1s_load_synthetic.png)

| users | default | FIFO | SJF | fair | priority | aware v1 | aware v2 |
|---|---|---|---|---|---|---|---|
| 4 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 8 | 14.8 ± 5.11 | 10.7 ± 5.61 | 10.4 ± 5.38 | 9.08 ± 4.73 | 10.3 ± 5.44 | 9.46 ± 4.58 | 8.93 ± 6.09 |
| 12 | 44.9 ± 6.67 | 33.1 ± 7.14 | 28.9 ± 6.00 | 33.2 ± 6.27 | 35.7 ± 5.23 | 27.2 ± 5.52 | 28.6 ± 4.95 |
| 16 | 80.4 ± 9.05 | 52.7 ± 8.01 | 53.9 ± 8.47 | 65.8 ± 12.2 | 77.2 ± 12.5 | 48.6 ± 8.33 | 50.4 ± 6.94 |
| 20 | 98.2 ± 5.13 | 73.8 ± 15.9 | 65.0 ± 4.97 | 105 ± 34.9 | 141 ± 32.2 | 72.0 ± 16.4 | 68.4 ± 12.4 |
| 24 | 100 | 89.3 ± 23.9 | 61.8 ± 7.78 | 139 ± 50.4 | 209 ± 64.3 | 87.3 ± 46.7 | 79.2 ± 30.2 |

**Workload mix (E2, 40 users).** Adding training cells moves the 40-user
point from near saturation into overload:
- with no training templates, v2 is best (30.3 s vs SJF's 34.5);
- at 30%, it trails SJF (42.4 vs 36.0);
- at 70%, its starvation guard dominates (183 s), while SJF stays at 38 s
  by starving long cells.

![E2](figures/e2_mix.png)

| training share | FIFO | SJF | fair | aware v2 |
|---|---|---|---|---|
| 0.0 | 38.7 ± 4.15 | 34.5 ± 2.18 | 46.4 ± 2.94 | 30.3 ± 3.41 |
| 0.15 | 45.7 ± 11.1 | 35.5 ± 1.39 | 65.0 ± 18.1 | 38.0 ± 5.26 |
| 0.3 | 48.3 ± 10.8 | 36.0 ± 4.07 | 73.7 ± 27.8 | 42.4 ± 10.7 |
| 0.5 | 54.8 ± 6.49 | 35.5 ± 2.42 | 103 ± 19.9 | 60.0 ± 10.7 |
| 0.7 | 63.4 ± 6.07 | 37.6 ± 2.01 | 178 ± 13.0 | 183 ± 52.9 |

### 6.3 Prefetch admission with the ordering held fixed (E4)

This is the October deck's "next step". The ordering is held fixed at SJF
with the hybrid predictor, and only the prefetch gate varies.

![E4](figures/e4_gates.png)

Each cell is p95 cell-start latency in seconds over all runs, mean of 5
seeds:

| workload | users | off | always | selective | prefetch-hit always → selective |
|---|---|---|---|---|---|
| corpus | 8 | 4.20 ± 0.04 | 1.88 ± 1.40 | 1.56 ± 1.46 | 0.86 → 0.91 |
| corpus | 16 | 6.21 ± 1.59 | 6.31 ± 1.86 | 5.94 ± 1.52 | 0.39 → 0.46 |
| corpus | 24 | 14.9 ± 5.76 | 16.5 ± 6.22 | 14.4 ± 5.37 | 0.16 → 0.16 |
| corpus | 32 | 28.9 ± 9.02 | 32.0 ± 9.08 | 30.4 ± 10.3 | 0.07 → 0.02 |
| corpus | 40 | 34.7 ± 2.94 | 36.0 ± 4.07 | 34.6 ± 4.36 | 0.07 → 0.00 |
| corpus | 48 | 33.4 ± 3.33 | 33.8 ± 2.80 | 33.6 ± 3.15 | 0.06 → 0.00 |
| corpus | 56 | 33.7 ± 3.18 | 31.7 ± 2.91 | 32.1 ± 2.91 | 0.07 → 0.00 |
| corpus | 64 | 31.5 ± 1.71 | 31.1 ± 1.99 | 32.2 ± 3.18 | 0.07 → 0.00 |
| corpus+spec | 16 | 6.98 ± 2.65 | 7.02 ± 2.50 | 6.93 ± 2.62 | 0.31 → 0.39 |
| corpus+spec | 32 | 31.8 ± 7.85 | 34.6 ± 6.65 | 31.5 ± 8.51 | 0.07 → 0.01 |
| corpus+spec | 48 | 34.7 ± 2.94 | 34.1 ± 3.30 | 33.0 ± 3.70 | 0.07 → 0.00 |
| synthetic | 4 | 0.27 ± 0.02 | 0.00 | 0.00 | 1.00 → 1.00 |
| synthetic | 8 | 9.69 ± 5.01 | 10.4 ± 5.38 | 8.82 ± 4.63 | 0.62 → 0.67 |
| synthetic | 12 | 28.2 ± 6.27 | 28.9 ± 6.00 | 28.1 ± 5.54 | 0.25 → 0.25 |
| synthetic | 16 | 51.2 ± 6.07 | 53.9 ± 8.47 | 50.8 ± 6.14 | 0.10 → 0.03 |
| synthetic | 20 | 67.6 ± 11.0 | 65.0 ± 4.97 | 65.8 ± 6.59 | 0.09 → 0.00 |
| synthetic | 24 | 63.7 ± 7.11 | 61.8 ± 7.78 | 64.5 ± 8.85 | 0.10 → 0.00 |

- **Light load.** At 8 users prefetching is worth more than half the tail
  latency. The p95 is 4.2 s with prefetch off, 1.9 s always on, and 1.6 s
  selective. 86–91% of runs find their cell already prepared.
- **Moderate load.** "Always" turns harmful: it is ~11% *worse* than off at
  24 and 32 users (16.5 vs 14.9 s and 32.0 vs 28.9 s). Prefetches take
  slots ahead of queued runs and evict warm workers that their owners are
  about to need. Only 7–16% of them turn into hits.
- **Selective is best or tied at every load.** It keeps the light-load
  benefit (−63% vs off at 8 users). Past saturation it stops admitting cold
  prefetches altogether, and converges with off.
- **With a speculation-heavy user** (15 never-run prefetches per minute),
  selective beats always by 9% at 32 users.

The same shape appears in the synthetic deck setting. So the deck's
qualitative claim (prefetch helps at low load and hurts at higher load)
survives the load correction, but the effect is ~10%, not +63%. The
selective gate removes it.

| users | gate | p95 start (s) | p50 start (s) | evictions | prefetch-hit |
|---|---|---|---|---|---|
| 32 | always | 34.6 ± 6.65 | 2.66 ± 0.52 | 19,142 | 0.07 |
| 32 | selective (all rules) | 31.5 ± 8.51 | 3.13 ± 0.96 | 12,823 | 0.01 |
| 32 | − empty-queue rule | 33.5 ± 7.33 | 2.84 ± 0.62 | 17,165 | 0.05 |
| 32 | − busy-share rule | 31.5 ± 8.51 | 3.13 ± 0.96 | 12,823 | 0.01 |
| 32 | − usefulness rule | 31.2 ± 7.58 | 3.13 ± 0.93 | 12,855 | 0.01 |
| 32 | − protect-reserved rule | 31.3 ± 8.23 | 3.19 ± 0.87 | 13,115 | 0.01 |
| 32 | off | 31.8 ± 7.85 | 3.20 ± 0.93 | 12,463 | 0.00 |
| 48 | always | 34.1 ± 3.30 | 2.58 ± 0.43 | 21,462 | 0.07 |
| 48 | selective (all rules) | 33.0 ± 3.70 | 3.17 ± 0.53 | 14,327 | 0.00 |
| 48 | − empty-queue rule | 32.4 ± 3.53 | 2.75 ± 0.51 | 19,449 | 0.05 |
| 48 | − busy-share rule | 33.0 ± 3.70 | 3.17 ± 0.53 | 14,327 | 0.00 |
| 48 | − usefulness rule | 32.3 ± 3.07 | 3.18 ± 0.56 | 14,308 | 0.00 |
| 48 | − protect-reserved rule | 34.2 ± 4.01 | 3.12 ± 0.58 | 14,292 | 0.00 |
| 48 | off | 34.7 ± 2.94 | 3.27 ± 0.52 | 14,203 | 0.00 |

Of the gate's four rules, the **empty-queue rule does the work**: removing
it gives back most of the damage (+6% p95 and +34% evictions at 32 users).
At these loads the busy-share and usefulness rules are subsumed by it. The
usefulness rule matters only when queues are short and a speculative user
is present.

**Speculation (E3, 40 users).** Speculative prefetches don't move SJF's
p95 (34–36 s). They do inflate its evictions from 19.8k to 22.4k, as
never-run prefetches displace warm workers. With the selective gate,
evictions stay at 13.6–13.8k with equal or better p95. The values below are
p95 in seconds, with evictions per run in parentheses:

![E3](figures/e3_speculation.png)

| speculation | FIFO | SJF | aware v1 | aware v2 | SJF + selective |
|---|---|---|---|---|---|
| none | 48.3 (13,458) | 36.0 (19,808) | 37.4 (13,465) | 42.4 (13,400) | 34.6 (13,574) |
| 1 × 6/min | 52.0 (13,347) | 34.8 (20,113) | 39.5 (13,428) | 46.5 (13,339) | 33.6 (13,610) |
| 1 × 15/min | 50.3 (13,498) | 35.7 (20,335) | 39.9 (13,498) | 46.6 (13,385) | 36.0 (13,601) |
| 1 × 30/min | 51.5 (13,541) | 34.4 (20,872) | 39.7 (13,456) | 47.1 (13,367) | 35.6 (13,583) |
| 2 × 15/min | 52.0 (13,632) | 34.1 (21,497) | 39.6 (13,656) | 47.5 (13,549) | 34.9 (13,818) |
| 2 × 30/min | 51.5 (13,678) | 33.6 (22,404) | 39.7 (13,623) | 47.5 (13,542) | 34.0 (13,835) |

### 6.4 Latency vs utilization: reserving capacity, and consolidating (E5, E11)

![E5](figures/e5_reserve.png)

| policy | reserve k | p95 inference (s) | p95 training (s) | p95 all (s) | GPU util | cells/min |
|---|---|---|---|---|---|---|
| FIFO | 0 | 48.4 ± 11.1 | 48.5 ± 10.8 | 48.3 ± 10.8 | 0.832 | 48.7 |
| FIFO | 1 | 185 ± 68.7 | 243 ± 58.1 | 197 ± 68.4 | 0.765 | 48.9 |
| FIFO | 2 | 310 ± 110 | 465 ± 114 | 340 ± 117 | 0.630 | 41.9 |
| SJF | 0 | 35.5 ± 5.54 | 56.2 ± 4.74 | 35.7 ± 3.98 | 0.773 | 54.1 |
| SJF | 1 | 24.9 ± 5.07 | 49.1 ± 5.17 | 25.0 ± 3.12 | 0.731 | 53.4 |
| SJF | 2 | 13.8 ± 3.91 | 50.0 ± 9.07 | 14.6 ± 3.38 | 0.617 | 47.8 |
| aware v2 | 0 | 42.2 ± 12.2 | 84.8 ± 34.8 | 42.1 ± 10.6 | 0.833 | 55.4 |
| aware v2 | 1 | 45.5 ± 23.4 | 184 ± 101 | 45.0 ± 22.1 | 0.796 | 53.9 |
| aware v2 | 2 | 122 ± 118 | 331 ± 35.0 | 103 ± 84.6 | 0.709 | 48.4 |

**The interactive reserve, with SJF.** Reserving one or two of the four
slots against long runs, at 40 users:
- cuts the p95 of inference cells from 35.5 s to 24.9 s and 13.8 s (−61%);
- leaves long training cells almost unaffected (56 → 49–50 s);
- costs 5% and 20% of useful GPU utilization (0.77 → 0.73 → 0.62), and 12%
  of throughput at k = 2.

This is the latency-for-utilization curve the assignment asks about. The
reserve does not combine with every ordering:
- under FIFO, held-back long cells starve behind a steady stream of short
  ones (185–310 s; "inference" here includes long generation cells);
- with aware v2, the held-back cells age and then arrive all at once (103 s
  at k = 2).

**The reserve belongs with SJF.** The prefetch reserve (keeping prefetches
off the last free slots) helps modestly at 24 users:

| policy (24 users) | no reserve | prefetch reserve 1 | prefetch reserve 2 |
|---|---|---|---|
| FIFO | 20.4 ± 7.62 | 20.0 ± 7.06 | 20.0 ± 7.06 |
| SJF | 16.5 ± 6.22 | 14.8 ± 5.68 | 14.8 ± 5.68 |
| aware v2 | 15.2 ± 5.93 | 14.8 ± 5.95 | 14.8 ± 5.95 |

![E11](figures/e11_consolidation.png)

| users | policy | slots / GPU | p95 start (s) | p50 start (s) | warm-hit | GPU util | evictions |
|---|---|---|---|---|---|---|---|
| 32 | FIFO | 1 | 35.9 ± 10.4 | 8.29 ± 3.84 | 0.06 | 0.79 | 14,866 |
| 32 | FIFO | 2 | 30.1 ± 13.0 | 3.17 ± 3.03 | 0.22 | 0.78 | 15,696 |
| 32 | FIFO | 3 | 18.3 ± 11.1 | 0.81 ± 1.19 | 0.41 | 0.76 | 14,816 |
| 32 | FIFO | 4 | 7.71 ± 6.55 | 0.11 ± 0.18 | 0.66 | 0.75 | 12,799 |
| 32 | SJF | 1 | 32.0 ± 9.08 | 2.57 ± 0.77 | 0.07 | 0.78 | 18,444 |
| 32 | SJF | 2 | 22.9 ± 12.2 | 1.57 ± 1.07 | 0.18 | 0.79 | 18,182 |
| 32 | SJF | 3 | 13.8 ± 8.38 | 0.70 ± 0.75 | 0.35 | 0.75 | 16,130 |
| 32 | SJF | 4 | 5.46 ± 4.53 | 0.11 ± 0.19 | 0.63 | 0.75 | 13,261 |
| 32 | aware v2 | 1 | 29.3 ± 10.9 | 2.50 ± 0.87 | 0.02 | 0.82 | 13,085 |
| 32 | aware v2 | 2 | 25.7 ± 14.8 | 1.73 ± 1.26 | 0.15 | 0.78 | 12,980 |
| 32 | aware v2 | 3 | 13.9 ± 8.69 | 0.67 ± 0.78 | 0.34 | 0.75 | 12,047 |
| 32 | aware v2 | 4 | 5.32 ± 4.37 | 0.11 ± 0.19 | 0.62 | 0.75 | 10,645 |
| 48 | FIFO | 1 | 64.0 ± 10.4 | 27.9 ± 6.83 | 0.01 | 0.85 | 12,173 |
| 48 | FIFO | 2 | 68.6 ± 12.5 | 24.8 ± 8.60 | 0.02 | 0.78 | 12,146 |
| 48 | FIFO | 3 | 60.9 ± 12.4 | 21.2 ± 7.14 | 0.03 | 0.74 | 11,981 |
| 48 | FIFO | 4 | 51.0 ± 11.9 | 15.3 ± 6.30 | 0.04 | 0.73 | 12,778 |
| 48 | SJF | 1 | 33.8 ± 2.80 | 2.65 ± 0.50 | 0.06 | 0.77 | 20,554 |
| 48 | SJF | 2 | 39.1 ± 4.66 | 2.56 ± 0.37 | 0.06 | 0.80 | 20,832 |
| 48 | SJF | 3 | 39.5 ± 6.46 | 2.67 ± 0.45 | 0.06 | 0.74 | 18,922 |
| 48 | SJF | 4 | 42.2 ± 6.90 | 2.69 ± 0.51 | 0.07 | 0.73 | 17,909 |
| 48 | aware v2 | 1 | 83.9 ± 38.4 | 3.15 ± 0.54 | 0.00 | 0.84 | 13,381 |
| 48 | aware v2 | 2 | 82.5 ± 31.0 | 3.35 ± 0.66 | 0.00 | 0.78 | 12,524 |
| 48 | aware v2 | 3 | 69.8 ± 23.1 | 3.36 ± 0.57 | 0.00 | 0.74 | 11,971 |
| 48 | aware v2 | 4 | 57.1 ± 17.1 | 3.20 ± 0.65 | 0.01 | 0.73 | 11,797 |

**Consolidation.** Here several warm workers time-share each GPU, at the
measured cost s(n) = 0.74.
- **Moderate load (32 users).** Packing 4 workers per GPU keeps ten times
  as many sessions warm (warm-hit 0.06 → 0.62–0.66) and cuts p95 sixfold:
  SJF 32.0 → 5.5 s, aware v2 29.3 → 5.3 s, FIFO 35.9 → 7.7 s. It gives up
  4–7% of useful GPU utilization to time-sharing overhead.
- **Overload (48 users).** The overhead eats capacity. SJF's p95 worsens
  (33.8 → 42.2 s), and utilization falls from 0.77–0.85 to 0.73. Only the
  policies whose latency is dominated by queueing (FIFO, aware v2) still
  gain.

Consolidation is the right lever below saturation and the wrong one above
it. Memory limits on co-resident workers are not modelled; on a 4 GB card
they would cap the number of workers per GPU.

### 6.5 Fairness (E8)

![E8](figures/e8_fairness.png)

| users | policy | Jain (service/demand) | Jain (1/slowdown) | p95 start (s) | p95 training (s) |
|---|---|---|---|---|---|
| 32 | aware v2 | 1.000 | 0.720 | 33.0 ± 10.4 | 44.4 ± 14.1 |
| 32 | fair | 1.000 | 0.623 | 52.7 ± 18.0 | 67.7 ± 21.4 |
| 32 | FIFO | 1.000 | 0.687 | 38.3 ± 10.2 | 38.4 ± 10.6 |
| 32 | priority | 1.000 | 0.506 | 67.8 ± 25.3 | 67.3 ± 25.3 |
| 32 | SJF | 0.998 | 0.765 | 33.5 ± 6.67 | 45.6 ± 5.70 |
| 32 | fair, half-life 3600 s | 1.000 | 0.635 | 52.3 ± 17.9 | 64.7 ± 17.0 |
| 32 | fair, half-life 60 s | 1.000 | 0.760 | 65.3 ± 25.3 | 70.7 ± 25.3 |
| 32 | fair, half-life 600 s | 1.000 | 0.702 | 57.9 ± 24.0 | 67.6 ± 25.4 |
| 48 | aware v2 | 0.999 | 0.665 | 126 ± 84.2 | 291 ± 52.4 |
| 48 | fair | 1.000 | 0.446 | 129 ± 43.5 | 179 ± 47.3 |
| 48 | FIFO | 1.000 | 0.627 | 68.3 ± 11.9 | 68.7 ± 11.8 |
| 48 | priority | 0.999 | 0.369 | 219 ± 51.0 | 215 ± 62.1 |
| 48 | SJF | 0.946 | 0.726 | 33.0 ± 3.99 | 45.6 ± 4.33 |
| 48 | fair, half-life 3600 s | 1.000 | 0.475 | 142 ± 45.3 | 194 ± 45.9 |
| 48 | fair, half-life 60 s | 1.000 | 0.729 | 174 ± 31.5 | 184 ± 23.5 |
| 48 | fair, half-life 600 s | 1.000 | 0.582 | 168 ± 57.9 | 205 ± 45.7 |

A quarter of the users are training-heavy here.
- **At 32 users**, service-to-demand fairness is near-perfect for every
  policy (Jain ≥ 0.998).
- **Slowdown fairness** (Jain over 1/mean slowdown) separates them.
  Size-based policies are best (SJF 0.77, aware v2 0.72, FIFO 0.69). Fair
  share (0.62) and priority (0.51) are worst: ordering by user rather than
  by cell size leaves short cells behind long ones.
- **In overload (48 users)**, SJF is the only policy whose service fairness
  breaks (Jain 0.946).
- Decaying fair-share usage (half-lives 60–3,600 s) does not rescue fair
  share's tail (142–174 s p95).

### 6.6 Revisiting the October aware policy, and choosing v2

| setting | variant | p95 start (s) | p99 (s) | longest wait (s) | evictions |
|---|---|---|---|---|---|
| synthetic+spec | v1 w_cost=0 | 55.1 ± 9.73 | 157 | 557 | 4,774 |
| synthetic+spec | v1 | 56.4 ± 10.3 | 154 | 532 | 4,779 |
| synthetic+spec | v1 cost=0,fair=0 | 56.9 ± 11.1 | 152 | 569 | 4,703 |
| synthetic+spec | v2 | 57.1 ± 9.25 | 154 | 777 | 4,724 |
| synthetic+spec | v1 w_age=0 | 57.4 ± 10.2 | 157 | 952 | 4,771 |
| synthetic+spec | v1 w_fair=0 | 58.7 ± 14.0 | 159 | 581 | 4,715 |
| synthetic+spec | sjf | 60.3 ± 8.94 | 184 | 1,415 | 6,268 |
| corpus+spec | v1 w_age=0 | 32.2 ± 5.11 | 104 | 6,628 | 13,810 |
| corpus+spec | sjf | 35.7 ± 3.98 | 109 | 7,303 | 20,335 |
| corpus+spec | v1 w_cost=0 | 39.6 ± 10.5 | 264 | 1,497 | 13,402 |
| corpus+spec | v1 | 39.9 ± 11.7 | 283 | 1,530 | 13,498 |
| corpus+spec | v2 | 46.6 ± 14.6 | 302 | 1,049 | 13,385 |
| corpus+spec | v1 cost=0,fair=0 | 50.8 ± 30.9 | 270 | 1,034 | 13,239 |
| corpus+spec | v1 w_fair=0 | 54.0 ± 32.4 | 290 | 1,049 | 13,310 |

![diag](figures/diag_aware_v1.png)

**The October +37% does not reproduce.**
- In the deck's own setting, with the load correction, aware v1 is within
  noise of SJF and of v2 (55–60 s p95). Its term ablation changes nothing
  significant there.
- In the corpus setting, v1 is +12% over SJF (within the CI). The term
  that costs tail latency is the **linear aging** `−0.1·wait`: without it
  v1 has the best p95 of all (32.2 s). But then its longest wait grows to
  6,600 s, like SJF's 7,300 s.
- v1's multiplicative fairness term destabilises it. Removing it gives
  54 ± 32 s, with large seed-to-seed swings.
- v2 in the same near-saturated test scores 46.6 s (+31% vs SJF,
  overlapping v1's CI). That is the price of bounding the longest wait to
  1,049 s, against SJF's 7,303 s. Below saturation, the ordering of v1, v2
  and SJF reverses (§6.2).

v2 was redesigned from these observations: size-based ordering with
bounded adjustments. Its parameters were chosen on **validation seeds
100–102** (never used for reported results), at 24, 32 and 40 users with
one speculative user, over 32 configurations × 2 gates. The table shows
the configurations on the trade-off front between p95 and the longest wait:

| policy | gate | configuration | p95, all runs (s) | p99 (s) | longest wait (s) | p95 inference (s) |
|---|---|---|---|---|---|---|
| aware v2 | always | no aging; exact SJF; cost on; fair off | 26.5 | 79.3 | 5,033 | 29.4 |
| aware v2 | selective | no aging; exact SJF; cost on; fair off | 26.7 | 86.2 | 5,014 | 30.2 |
| aware v2 | selective | no aging; x2 buckets; cost on; fair on | 26.9 | 87.3 | 3,297 | 28.5 |
| aware v2 | selective | aging x8; exact SJF; cost on; fair off | 27.4 | 114 | 1,275 | 31.5 |
| aware v2 | always | aging x8; exact SJF; cost on; fair off | 27.5 | 108 | 1,246 | 30.4 |
| aware v2 | always | aging x2; exact SJF; cost on; fair on | 28.0 | 174 | 875 | 30.5 |
| aware v2 | always | aging x2; exact SJF; cost on; fair off | 28.4 | 171 | 839 | 31.0 |
| aware v2 | selective | aging x2; x2 buckets; cost on; fair on | 28.4 | 162 | 792 | 30.3 |
| aware v2 | always | aging x2; x2 buckets; cost on; fair on | 28.9 | 165 | 785 | 31.5 |
| aware v2 | selective | aging x2; x2 buckets; cost on; fair off | 30.1 | 142 | 747 | 58.9 |
| FIFO | always | – | 38.9 | 53.0 | 80.0 | 39.6 |
| aware v2 **(default)** | selective | aging x8; x2 buckets; cost on; fair on | 28.2 | 125 | 1,192 | 30.7 |
| SJF | always | – | 30.6 | 90.8 | 5,657 | 34.2 |

Two follow-ups compared an absolute starvation cap with proportional
aging, and exact SJF with factor-2 buckets plus the fair-share tie-break
when a quarter of the users are training-heavy:

| starvation guard | gate | p95, all runs (s) | p99 (s) | longest wait (s) | p95 inference (s) |
|---|---|---|---|---|---|
| cap 300 s | always | 48.1 | 168 | 279 | 84.1 |
| cap 300 s | selective | 43.8 | 169 | 282 | 85.1 |
| cap 600 s | always | 30.9 | 236 | 513 | 34.7 |
| cap 600 s | selective | 31.0 | 245 | 511 | 35.7 |
| cap 900 s | always | 28.8 | 207 | 721 | 32.0 |
| cap 900 s | selective | 28.6 | 207 | 717 | 32.3 |
| no aging | always | 26.7 | 81.2 | 5,191 | 29.2 |
| no aging | selective | 27.2 | 85.7 | 5,034 | 30.4 |

| configuration (a quarter of users training-heavy) | p95, all runs (s) | p99 (s) | p95 inference (s) | Jain |
|---|---|---|---|---|
| cap 900 s; exact SJF; cost on; fair on | 47.2 | 520 | 58.5 | 0.999 |
| cap 900 s; x2 buckets; cost on; fair on | 42.0 | 513 | 43.7 | 0.999 |

**Starvation guards trade p99 for the worst case.**
- With no aging, p95 is best, but cells wait up to 84 minutes.
- An absolute 15-minute cap bounds the worst case to 12 minutes, but
  doubles p99 (207 s vs 86 s). Long cells that hit the cap together
  occupy the GPUs at once (a convoy).
- HRRN bounds the worst case best (~5 minutes), but costs 80% in p95 (48 vs 27 s), because every waiting
  cell's ratio grows.
- Proportional aging (aged once the wait exceeds 8× the cell's estimated
  size + 30 s) bounds *each cell's slowdown*: it protects short cells as
  well as long ones. It keeps p95 within 6% of the best and p99 at 125 s,
  with a 20-minute worst case.

Factor-2 buckets with the fair tie-break cost at most ~2% p95 with identical users,
but help by 11% when users differ (42.0 vs 47.2 s). **v2's defaults are
therefore: cost-aware size in factor-2 buckets, fair-share tie-break,
proportional aging ×8, and selective prefetch admission.** The cap remains a
documented knob for deployments that need a hard bound.

### 6.7 Sensitivity to the cost model (E7)

![E7](figures/e7_sensitivity.png)

| setting (40 users) | FIFO | SJF | aware v2 |
|---|---|---|---|
| cost=placeholder | 52.7 ± 10.6 | 36.9 ± 3.42 | 53.7 ± 16.7 |
| cost=calibrated | 48.3 ± 10.8 | 36.0 ± 4.07 | 42.4 ± 10.7 |
| cost=pinned | 48.8 ± 12.1 | 33.9 ± 2.88 | 41.7 ± 10.2 |
| bw=0.25 | 51.3 ± 11.4 | 36.6 ± 3.27 | 49.2 ± 17.2 |
| bw=1.0 | 49.8 ± 11.9 | 35.1 ± 3.30 | 43.1 ± 12.9 |
| bw=4.0 | 48.8 ± 11.6 | 35.3 ± 3.37 | 41.4 ± 9.49 |
| bw=8.0 | 49.5 ± 12.3 | 35.6 ± 4.62 | 41.5 ± 10.8 |
| spawn=0.1 | 47.7 ± 10.7 | 33.9 ± 5.36 | 40.0 ± 11.5 |
| spawn=1.0 | 57.2 ± 11.5 | 38.9 ± 2.56 | 69.4 ± 27.7 |
| spawn=3.0 | 76.6 ± 11.1 | 45.5 ± 2.31 | 219 ± 55.4 |

All at 40 users:
- **Restore bandwidth** matters little between 1 and 8 GB/s (SJF
  35.1–35.6 s). The pinned path (13.4 GB/s) is worth 6% for SJF.
- **Cold-start cost** matters most. At 1 s and 3 s per spawn, every policy
  degrades (SJF 38.9 and 45.5 s, FIFO 57 and 77 s). Aware v2 degrades the
  most (69 and 219 s): slower cold starts push 40 users past saturation,
  where its aging takes over.
- **Placeholder costs.** The October simulator's placeholder costs (0.4 s
  spawn, 2 GB/s restore) would make v2 look as slow as FIFO at this load
  (53.7 s). Calibration changes conclusions near the knee.

### 6.8 Real GPU: the testbed, and how well the simulator predicts it (E9)

The testbed ran each policy for 15 minutes (2-minute warm-up) on 3 slot
workers time-sharing the GTX 1650 SUPER. The users were closed-loop corpus
users (think 8 s, edit window 2 s, 2 cells per notebook), at 4 users
(slots mostly suffice) and 8 users (more sessions than slots). The
simulator replays each configuration with the same seed, the calibrated
costs, and processor sharing at the measured s(n). Dashboards are in
`report/figures/testbed_*.png`.

| policy | users | cells | p50 (s) | p95 (s) | p99 (s) | warm-hit | evictions | NVML util | useful util | exec stretch | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|
| aware | 4 | 242 | 0.01 | 0.22 | 0.31 | 0.97 | 119 | 59% | 0.61 | 1.17 | 0 |
| aware | 8 | 327 | 0.69 | 10.5 | 19.1 | 0.31 | 415 | 96% | 0.74 | 3.08 | 0 |
| default | 4 | 241 | 0.01 | 0.28 | 5.29 | 0.95 | 120 | 59% | 0.61 | 1.17 | 0 |
| default | 8 | 281 | 0.29 | 25.3 | 50.4 | 0.37 | 375 | 95% | 0.74 | 2.72 | 0 |
| fifo | 8 | 295 | 0.54 | 16.8 | 48.6 | 0.37 | 431 | 94% | 0.73 | 3.02 | 0 |
| sjf | 4 | 242 | 0.01 | 0.28 | 0.35 | 0.95 | 124 | 59% | 0.61 | 1.18 | 0 |
| sjf | 8 | 303 | 0.59 | 14.0 | 47.5 | 0.34 | 450 | 94% | 0.74 | 3.04 | 0 |

![testbed, aware v2, 8 users](figures/testbed_aware_native_u8_k3_s0.png)

**On real hardware the policies rank as in simulation.**

- **8 users on 3 slots** (more sessions than slots). Aware v2 had the
  lowest p95: 10.5 s, against SJF's 14.0 s (−25%), FIFO's 16.8 s (−37%)
  and today's fail-and-retry at 25.3 s (−58%). Its p99 is 2.5× lower than
  every alternative (19 s vs 48–50 s).
- **4 users** (slots mostly suffice). All policies start cells in under
  0.3 s at p95, since 95–97% of runs find their cell prefetched. Only
  fail-and-retry shows a 5.3 s p99, from occasional retries.
- **Errors.** No cell failed or ran out of memory in any run.
- **Caveat.** Each run is one 15-minute seed, so these testbed differences
  carry no confidence intervals of their own. The simulator's 5-seed runs
  of the same configurations are noisy at this length (below).

**GPU time-sharing is as expensive as calibrated.** At 8 users NVML reports
the GPU 94–96% busy, yet only 0.73–0.74 of solo-speed work gets done per
second. That is the time-sharing efficiency measured in §6.0
(s(n) = 0.74), observed independently under a real workload. Co-running
cells take 2.7–3.1× their isolated runtime (1.17× at 4 users).

![E9](figures/e9_validation.png)

The simulator and testbed were compared metric by metric, with the
testbed's seed (identical user behaviour) and with 5 other seeds:

| metric | run | testbed | sim (same seed) | sim (5 seeds) | sim vs testbed |
|---|---|---|---|---|---|
| start_p50 | aware_u4 | 0.01 | 0.00 | 0.00 | -100% |
| start_p50 | aware_u8 | 0.69 | 0.88 | 2.62 ± 3.90 | +28% |
| start_p50 | default_u4 | 0.01 | 0.00 | 0.00 | -100% |
| start_p50 | default_u8 | 0.29 | 0.30 | 3.98 ± 7.95 | +3% |
| start_p50 | fifo_u8 | 0.54 | 0.94 | 4.70 ± 9.42 | +74% |
| start_p50 | sjf_u4 | 0.01 | 0.00 | 0.00 | -100% |
| start_p50 | sjf_u8 | 0.59 | 0.81 | 2.62 ± 4.14 | +38% |
| start_p95 | aware_u4 | 0.22 | 0.18 | 3.85 ± 8.01 | -19% |
| start_p95 | aware_u8 | 10.5 | 14.2 | 20.4 ± 22.1 | +35% |
| start_p95 | default_u4 | 0.28 | 0.26 | 2.80 ± 2.93 | -9% |
| start_p95 | default_u8 | 25.3 | 25.3 | 32.4 ± 29.2 | -0% |
| start_p95 | fifo_u8 | 16.8 | 20.8 | 33.9 ± 39.3 | +24% |
| start_p95 | sjf_u4 | 0.28 | 0.26 | 4.52 ± 7.96 | -6% |
| start_p95 | sjf_u8 | 14.0 | 18.2 | 23.6 ± 28.6 | +30% |
| queue_delay_mean | aware_u4 | 0.01 | 0.01 | 0.54 ± 0.99 | -40% |
| queue_delay_mean | aware_u8 | 2.36 | 2.90 | 5.28 ± 6.64 | +23% |
| queue_delay_mean | default_u4 | 0.07 | 0.04 | 0.67 ± 0.97 | -39% |
| queue_delay_mean | default_u8 | 4.80 | 5.35 | 8.28 ± 9.21 | +11% |
| queue_delay_mean | fifo_u8 | 3.82 | 3.96 | 8.17 ± 11.8 | +4% |
| queue_delay_mean | sjf_u4 | 0.01 | 0.01 | 0.57 ± 1.01 | -41% |
| queue_delay_mean | sjf_u8 | 3.41 | 3.26 | 5.34 ± 7.04 | -4% |
| throughput_per_min | aware_u4 | 18.6 | 17.8 | 15.2 ± 5.73 | -4% |
| throughput_per_min | aware_u8 | 25.2 | 24.2 | 22.5 ± 9.48 | -4% |
| throughput_per_min | default_u4 | 18.5 | 17.8 | 15.2 ± 5.45 | -4% |
| throughput_per_min | default_u8 | 21.6 | 20.8 | 20.3 ± 10.6 | -4% |
| throughput_per_min | fifo_u8 | 22.7 | 21.6 | 21.0 ± 10.9 | -5% |
| throughput_per_min | sjf_u4 | 18.6 | 17.8 | 15.2 ± 5.77 | -5% |
| throughput_per_min | sjf_u8 | 23.3 | 23.7 | 22.6 ± 9.56 | +2% |
| work_util | aware_u4 | 0.61 | 0.60 | 0.59 ± 0.18 | -1% |
| work_util | aware_u8 | 0.74 | 0.77 | 0.74 ± 0.03 | +4% |
| work_util | default_u4 | 0.61 | 0.60 | 0.59 ± 0.18 | -1% |
| work_util | default_u8 | 0.74 | 0.77 | 0.73 ± 0.03 | +4% |
| work_util | fifo_u8 | 0.73 | 0.75 | 0.74 ± 0.04 | +4% |
| work_util | sjf_u4 | 0.61 | 0.60 | 0.59 ± 0.18 | -1% |
| work_util | sjf_u8 | 0.74 | 0.77 | 0.74 ± 0.04 | +5% |
| warm_hit_rate | aware_u4 | 0.97 | 0.96 | 0.90 ± 0.11 | -1% |
| warm_hit_rate | aware_u8 | 0.31 | 0.33 | 0.25 ± 0.24 | +6% |
| warm_hit_rate | default_u4 | 0.95 | 0.95 | 0.87 ± 0.13 | +0% |
| warm_hit_rate | default_u8 | 0.37 | 0.35 | 0.34 ± 0.18 | -5% |
| warm_hit_rate | fifo_u8 | 0.37 | 0.31 | 0.26 ± 0.18 | -16% |
| warm_hit_rate | sjf_u4 | 0.95 | 0.94 | 0.86 ± 0.15 | -0% |
| warm_hit_rate | sjf_u8 | 0.34 | 0.34 | 0.26 ± 0.16 | +1% |
| prefetch_hit_rate | aware_u4 | 0.97 | 0.96 | 0.90 ± 0.11 | -1% |
| prefetch_hit_rate | aware_u8 | 0.31 | 0.33 | 0.25 ± 0.24 | +6% |
| prefetch_hit_rate | default_u4 | 0.95 | 0.95 | 0.87 ± 0.13 | +0% |
| prefetch_hit_rate | default_u8 | 0.37 | 0.35 | 0.34 ± 0.18 | -5% |
| prefetch_hit_rate | fifo_u8 | 0.37 | 0.31 | 0.26 ± 0.18 | -16% |
| prefetch_hit_rate | sjf_u4 | 0.95 | 0.94 | 0.86 ± 0.15 | -0% |
| prefetch_hit_rate | sjf_u8 | 0.34 | 0.34 | 0.26 ± 0.16 | +1% |
| evictions_per_h | aware_u4 | 476 | 436 | 406 ± 75.6 | -8% |
| evictions_per_h | aware_u8 | 1,660 | 1,560 | 1,457 ± 597 | -6% |
| evictions_per_h | default_u4 | 480 | 472 | 427 ± 63.4 | -2% |
| evictions_per_h | default_u8 | 1,500 | 1,528 | 1,421 ± 713 | +2% |
| evictions_per_h | fifo_u8 | 1,724 | 1,684 | 1,614 ± 851 | -2% |
| evictions_per_h | sjf_u4 | 496 | 472 | 437 ± 79.9 | -5% |
| evictions_per_h | sjf_u8 | 1,800 | 1,872 | 1,797 ± 790 | +4% |

**How well the simulator predicts the testbed.**

| metric | simulator vs testbed (same seed) |
|---|---|
| throughput | −5% to +2% |
| useful GPU utilization | within 1–5% |
| warm-hit and prefetch-hit rates | within ±6% (FIFO −16%) |
| evictions per hour | within ±8% |
| mean queueing delay | within ±23% at 8 users |
| p95 at 8 users, fail-and-retry | exact (25.3 s vs 25.3 s) |
| p95 at 8 users, queueing policies | 24–35% pessimistic |

Every testbed value lies inside the simulator's 5-seed CI.

**Where it diverges.**
- The pessimism at 8 users suggests that real time-sharing of these mixed,
  sync-heavy cells is somewhat kinder than the curve measured on
  compute-bound loops.
- At light load the testbed adds ~10 ms per start (process IPC and command
  dispatch) that the simulator does not model. This is why p50 reads
  "−100%": 0.01 s vs 0.00 s.

**Conclusion:** the simulator ranks policies correctly, predicts throughput
and cache behaviour within a few percent, and overestimates tail latency
under contention. Its absolute p95 numbers in §6.2–6.7 are therefore, if
anything, conservative.

### 6.9 The backend admission queue, end to end (E10)

![E10](figures/e10_backend.png)

| policy | DispatchErrors per burst | runs abandoned (3 bursts) | mean wait (s) | p95 wait (s) | short-cell wait (s) | max devices held (cap 2) |
|---|---|---|---|---|---|---|
| default | 129 | 6 | 20.3 | 70.7 | 19.4 | 2 |
| FIFO | 0 | 0 | 28.4 | 74.5 | 27.0 | 2 |
| SJF | 0 | 0 | 14.5 | 43.5 | 7.01 | 2 |

The real `AdmissionQueue` and policies ran in asyncio against a 2-device
pool that enforces capacity, with 24 runs per burst from 6 users and
durations scaled 1:20. Today's path showed users 59–205 `DispatchError`s
per burst, and in one burst 6 runs were abandoned after 20 retries. With
the queue there were no errors in any burst, and at most 2 devices were
ever held. SJF cut the mean wait of short cells from about 27 s (FIFO) to
about 7 s (unscaled). Default's mean wait is not comparable: it leaves out
the abandoned runs.

## 7. Discussion: what to deploy

1. **Turn on the queue.** Any queueing policy removes the
   `DispatchError`-and-retry loop. Under load, fail-and-retry completes
   6–19% fewer cells than the queueing policies, users abandon hundreds of
   runs, and p95 roughly doubles. In the backend this is one environment
   variable.
2. **Order by predicted size, including the cold-start cost.** Use the
   hybrid predictor: cell history, loop-steps rescaling for edited cells,
   and the GPU-trained model only as a cold-start prior. Below saturation,
   aware v2 is the best policy measured.
3. **Prefetch selectively.** Admit a cold prefetch only when no run is
   waiting. This keeps the light-load gain (−63% p95) and removes the
   moderate-load harm.
4. **Below saturation, spend capacity on warmth.** Either consolidate more
   warm workers per GPU (6× lower p95 at 32 users, if memory allows), or
   reserve slots for interactive cells with SJF ordering (−61% interactive
   p95 for −20% utilization).
5. **Above saturation, choose explicitly.** SJF gives the best p95 but lets
   a few cells wait for hours. Aware v2's aging bounds every wait (~19 min).
   The right fix is more GPUs. A **load-adaptive starvation guard** (age
   requests only while the queue stays non-empty) is the natural next step,
   to get SJF's tail and v2's bound together.

## 8. Limitations

- **One machine.** The testbed has one GTX 1650 SUPER (4 GB) under Windows
  (WDDM). Slots time-share a single GPU, and two or more co-running
  processes reach only ~74% of one process's throughput (§6.0). A real pool
  would give each slot a GPU. The simulator models both cases.
  Multi-host effects (cross-host restore, a remote arena pull) are
  simulated with an assumed 1 GB/s network. They were never measured.
- **Testbed runs are single seeds.** Each configuration ran once for 15
  minutes. The simulator's 5-seed CIs for the same configurations show how
  noisy a 15-minute window is.
- **Emulated pieces.** The zygote fork and CUDA re-initialisation, and
  import-cache misses, are emulated on the testbed with measured delays.
  Windows has no `fork`, and slot workers are long-lived.
- **The backend integration is tested, not deployed.** The LooseLeaf
  backend needs Linux, Redis, Docker and the zygote. `admission.py` is
  exercised by unit tests (an in-memory pool and a real `RedisGpuPool` on
  fakeredis) and by E10's end-to-end asyncio run, not on a live cluster.
  With several server processes, each one schedules its own queue: the
  queue and the per-user usage live in-process.
- **The workload is synthetic, built from measured cells.** The user
  behaviour (think and edit times, notebook size, edit rate) is modelled,
  not taken from a trace. The cells are real PyTorch code measured on the
  GPU, but generated from templates. They are not users' notebooks.
- **Pre-existing backend tests on Windows.** `backend/tests/conftest.py`
  imports a module that needs `fcntl`, so we ran the backend tests with
  `--noconftest`. Three existing files cannot run on Windows at all:
  `test_placement` needs a live Redis, and `test_migration_policy` and
  `test_dispatcher_arena_kickoff` load `libc.so.6`. They fail the same way
  on the unmodified code.

## 9. Related work

- **Cluster schedulers for deep learning:** Gandiva (OSDI '18; time-slicing
  and migration), Tiresias (NSDI '19; least-attained-service without
  runtime knowledge), Themis (NSDI '20; finish-time fairness), Gavel
  (OSDI '20; heterogeneity-aware policies), AntMan (OSDI '20; GPU sharing),
  Salus (MLSys '20; fine-grained GPU sharing), Pollux (OSDI '21;
  goodput-adaptive). These schedule long *jobs*. Notebook cells are short,
  bursty and interactive, and LooseLeaf makes the cell the scheduling unit.
- **Size-based scheduling:** SRPT/SJF minimises mean response time, at the
  price of starving large jobs. HRRN and aging are the classic remedies.
  Our tuning (§6.6) found that an absolute starvation cap gives up much
  less tail latency than proportional aging or HRRN.
- **Caching:** GreedyDual-Size (Cao and Irani, USENIX ITS '97) underlies
  LooseLeaf's worker cache. Jain's index (Jain, Chiu and Hawe, 1984)
  measures fairness.
- **Runtime prediction:** schedulers in this space usually learn from
  history (Tiresias deliberately avoids needing it). We combine history
  with static, code-derived features, as the instructor suggested.

## 10. Conclusion

A shared admission queue with size-based, cost-aware ordering makes
LooseLeaf's GPU pool behave like a scheduler instead of a lottery. Failed
runs disappear, and p95 cell-start latency halves under load. A cell's
runtime can be predicted from its code well enough for scheduling: loop
steps explain an edited cell's runtime almost exactly, and a small model
trained on 419 GPU-measured cells orders unseen notebooks with Spearman
0.89. The same policy module runs in the simulator, on a real GPU, and in
the backend. The measurements that drove it are in this repository, along
with the calibration and the corrections to the October simulator.

## Appendix A. Reproducing everything

Environment: Windows 10, conda env `looseleaf` (Python 3.11.18), PyTorch
2.4.1+cu118, GeForce GTX 1650 SUPER (driver 457.51). `make sched-env`
creates the env.

```bash
make sim-test backend-sched-test        # 72 simulator tests; 14 admission + 100 existing backend tests
python -m pytest -q testbed/test_realtime.py
make corpus measure measure-long        # ~45 min of GPU time -> data/cells.jsonl (419 cells)
make calibrate                          # -> data/calibration.json, data/calibration_pinned.json
make train-predictor                    # trains on CUDA -> sim/src/looseleaf_sim/models/runtime_mlp.json
make tune experiments                   # ~3,100 simulations, ~40 min on 15 processes -> results/*.csv
make testbed testbed-report validate    # ~2 h of real GPU time -> results/testbed_runs.csv, results/e9_validation.csv
make backend-smoke figures              # results/e10_backend.csv, report/figures/*.png
python eval/build_report.py             # this file
```

| artifact | produced by |
|---|---|
| `data/corpus.jsonl`, `data/corpus_long.jsonl` | `gpu/corpus.py` (templates and variants) |
| `data/cells.jsonl` | `gpu/measure.py` (419 measured cells, with features) |
| `data/calibration.json` | `gpu/calibrate.py` |
| `sim/src/looseleaf_sim/models/runtime_mlp.json` | `gpu/train_predictor.py` |
| `results/predictor_*.csv` | `gpu/train_predictor.py` |
| `results/<experiment>.csv` (mean, 95% CI) | `eval/run_experiments.py` |
| `results/raw/` (per seed, testbed logs; git-ignored) | `eval/run_experiments.py` |
| `results/testbed_runs.csv` | `testbed/report.py` |
| `results/e9_validation.csv` | `eval/e9_validate.py` |
| `results/e10_backend.csv` | `eval/e10_backend_smoke.py` |
| `report/figures/` | `eval/make_figures.py` |
