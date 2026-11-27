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

{{TABLE:corpus}}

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

{{TABLE:calibration}}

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

{{TABLE:predictor}}

**From code alone, cells in an unseen notebook can be ordered well enough
for SJF.** With no history at all, the deployed GPU-trained MLP ranks cells
from a held-out template with Spearman 0.89, and 63% of its predictions are
within 2×. The runtimes span five orders of magnitude (1 ms to 112 s).

Generalising to an entirely new *kind* of code is much harder:
- unseen-family errors are large for every model;
- the iteration offset raises the MLP's rank correlation from 0.40 to 0.56;
- gradient boosting, trained on the CPU, does best (0.72), because trees
  saturate outside the training range where ReLU networks extrapolate.

{{TABLE:hint}}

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

{{TABLE:pred_sim}}

SJF is only as good as its predictor.
- With history-based predictors it is within noise of the oracle
  (30–38 s vs 29–35 s).
- With a class prior, session mean or constant it degrades to 46–102 s.
- Edits are where the loop-steps hint pays off. When 30% of runs follow an
  edit, plain cell history's error rises to 0.21 log-MAE, and hint and
  hybrid stay at 0.08 (Spearman 0.99).

{{TABLE:pred_oof}}

The out-of-fold variants isolate the learned model's role. If it must
predict code families it never saw, SJF with the learned model alone falls
to 53.7 s. The hybrid is unaffected (35.6 s), because cell history takes
over after a cell's first run. **Hence the design: history first, the
loop-steps rescaling for edited cells, and the learned model only as a
cold-start prior.**

### 6.2 Policies under load (E1, E2)

![E1](figures/e1_load_4gpu.png)

p95 cell-start latency (s), 4 GPUs:

{{TABLE:e1_4gpu_p95}}

Median (s):

{{TABLE:e1_4gpu_p50}}

Aware v2 against each baseline, as a paired per-seed change in p95
(bold = the 95% CI excludes 0):

{{TABLE:paired}}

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

{{TABLE:e1_starve}}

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

{{TABLE:e1_8gpu_p95}}

{{TABLE:e1_8gpu_starve}}

The 8-GPU pool shows the same three regimes at twice the load. The October
deck's synthetic setting does too:

![E1s](figures/e1s_load_synthetic.png)

{{TABLE:e1s_p95}}

**Workload mix (E2, 40 users).** Adding training cells moves the 40-user
point from near saturation into overload:
- with no training templates, v2 is best (30.3 s vs SJF's 34.5);
- at 30%, it trails SJF (42.4 vs 36.0);
- at 70%, its starvation guard dominates (183 s), while SJF stays at 38 s
  by starving long cells.

![E2](figures/e2_mix.png)

{{TABLE:mix}}

### 6.3 Prefetch admission with the ordering held fixed (E4)

This is the October deck's "next step". The ordering is held fixed at SJF
with the hybrid predictor, and only the prefetch gate varies.

![E4](figures/e4_gates.png)

Each cell is p95 cell-start latency in seconds over all runs, mean of 5
seeds:

{{TABLE:gates}}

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

{{TABLE:gate_ablation}}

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

{{TABLE:spec}}

### 6.4 Latency vs utilization: reserving capacity, and consolidating (E5, E11)

![E5](figures/e5_reserve.png)

{{TABLE:reserve}}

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

{{TABLE:prefetch_reserve}}

![E11](figures/e11_consolidation.png)

{{TABLE:consol}}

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

{{TABLE:fair}}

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

{{TABLE:diag}}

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

{{TABLE:tune}}

Two follow-ups compared an absolute starvation cap with proportional
aging, and exact SJF with factor-2 buckets plus the fair-share tie-break
when a quarter of the users are training-heavy:

{{TABLE:cap}}

{{TABLE:fairtune}}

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

{{TABLE:sens}}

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

{{TABLE:testbed}}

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

{{TABLE:e9}}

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

{{TABLE:e10}}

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
