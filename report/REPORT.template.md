# Cell-Level GPU Scheduling for LooseLeaf — Final Report

**Michael Li and Abhishek Satpathy** · December 2026

> Every table in this report is generated directly from the experiment
> results. Appendix A explains how to reproduce them; tables too long for the
> body are in Appendix B.

## Abstract

LooseLeaf runs each GPU notebook cell on a serverless worker, but it has no
shared admission queue: when the GPU pool is full, a cell fails and the user
runs it again. We add a cell-level scheduling layer, one policy module that
drives a calibrated simulator, a real-GPU testbed and the LooseLeaf backend.
We evaluate seven policies on 419 PyTorch cells measured on a GeForce GTX 1650
SUPER, with user behaviour either modelled or replayed from real notebook
traces (JuNE).

In simulation, queueing removes failed runs and cuts p95 cell-start latency
by 31–44% at moderate to high load on 4 GPUs. Our cost-aware policy (v2: shortest
predicted runtime plus cold-start cost first, with a fair-share tie-break and
bounded aging) is a further 13–33% better than FIFO (where the difference is
significant) and up to 23% better than shortest-job-first (SJF) below
saturation (under 40 users on 4 GPUs, under 80 on 8). Past saturation, SJF keeps a lower
p95 only by letting a few cells wait for hours, while v2's longest wait in
any run was 22 minutes. A cell's runtime can be predicted from its code well enough
for SJF. Under real notebook rhythm, a new prefetch rule, **Paperweight** (a
prefetch may evict only a worker whose session has been idle for at least
30 s), cuts evictions by 16–46%. Together, v2 and Paperweight cut mean
cell-start latency by 41–49% against today's dispatcher at 16–32 sessions on
4 GPUs; SJF with Paperweight does about as well, so under real rhythm the
gate matters more than the ordering.

On real GPUs, v2 had the lowest p95 on our testbed (−25% vs SJF, −58% vs
today at 8 users; one seed). On a rented A100, Paperweight cut evictions by
37–50% and mean cell-start latency by 12–31% in all four pairs we ran (two
seeds). The simulator predicts throughput within 5% and evictions within
±8% in most runs. Its p95 and mean cell-start latencies, however, are off
by up to ~39%, in a direction that depends on how GPU sharing is modelled
(medians and queueing delays near zero are off by more, in relative terms). We therefore use it to
compare policies, not to predict exact latency. The queue is integrated into
the backend behind a flag, but it has not run end to end on a GPU cluster.

**Results at a glance.** "Simulator" means the calibrated simulator; the
testbed and the A100 run the same engine against real GPU work (§4.3).

| question | answer | measured in | § |
|---|---|---|---|
| Does a queue help? | Yes: no failed runs, p95 −31 to −44% (FIFO vs today, 16–40 users, paired per seed) | simulator; backend queue without a GPU (E10) | 6.2, 6.9 |
| Which ordering? | Size-based with cold-start cost: v2 below saturation (−13 to −33% p95 vs FIFO where significant, under 40 users on 4 GPUs; v1 within a few %); in overload, SJF has the lower p95 but starves cells for hours. Under real rhythm, v2 ≈ SJF given the same gate | simulator; local GPU testbed (one seed) | 6.2, 6.8, 6.10 |
| Can runtime be predicted from code? | Well enough for SJF (Spearman 0.89 on unseen notebooks) | GPU measurements; simulator | 6.1 |
| When should a prefetch take a GPU? | Corpus workload: only when no run is waiting (Paperweight not tested there). Real notebook rhythm: Paperweight, never significantly worse than always | simulator; A100 (Paperweight only) | 6.3, 6.10, 6.11 |
| Latency vs utilization? | With SJF, reserving 2 of 4 slots cuts interactive p95 61% for −20% utilization (the reserve hurts under FIFO and v2) | simulator | 6.4 |
| Real notebook rhythm? | v2 + Paperweight: mean start −41 to −49% vs today (16–32 sessions) | simulator (JuNE timing) | 6.10 |
| Does the simulator match real GPUs? | Throughput and evictions yes; p95 / mean start latency within ~40%, either direction | local GPU testbed; A100 | 6.8, 6.11 |

---

## 1. Motivation

LooseLeaf runs each GPU notebook cell on a serverless worker. It restores only
the state the cell references, and it prepares workers while the user is
still editing (prefetch). Workers are cached per host under GreedyDual, and
the eviction policy prefers keep-warm workers over prepared (RESERVED) ones.
What LooseLeaf does not have is a *shared admission queue*. When every GPU
slot is busy, a run fails with the error "No GPU containers available",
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
its code, such as loop steps. We also revisit the results of our October
progress presentation (the "October deck"), which used an earlier version
of the simulator with placeholder costs.

**What this report delivers.**

1. **A shared scheduling module.** Policies are pure functions of a
   read-only view of the pool, so the same policy code drives the
   simulator, a real-GPU testbed, and the LooseLeaf backend.
2. **Seven policies:**
   - LooseLeaf today (admit or fail, then retry), FIFO, predicted SJF,
     fair share, and static priority;
   - the October LooseLeaf-aware policy (v1);
   - a re-designed, tuned **LooseLeaf-aware v2**.

   Mechanisms that can be combined with any of them (except v1, which
   keeps its own prefetch rule): four prefetch
   admission gates (off / always / selective / **Paperweight**), a prefetch
   reserve, and an *interactive reserve* that keeps capacity for short
   cells.
3. **Runtime prediction from code.** A static-feature extractor (loop trip
   counts, work counts, batch, sizes). A **loop-steps hint** that rescales
   a cell's last runtime when its loop constants are edited. A **learned
   predictor trained on the GPU** from 419 PyTorch notebook cells measured
   on the GTX 1650 SUPER. A hybrid of the two.
4. **A calibrated simulator.** Its costs come from measurements on this
   GPU, apart from three documented constants and one input that departs
   from the calibration (§5.2). The simulator models per-template state residency and GPU
   time-sharing. Two corrections to the original simulator are explained
   in §5.4: prefetch arms with unequal load, and a double admission.
5. **Two workloads.** A modelled workload built from the measured cells, and
   one that replays the timing of real notebook sessions from the JuNE
   traces (§5.1, §6.10).
6. **A real-GPU testbed.** It runs the simulator's engine in real time
   against slot-worker processes on the GPU (real restores, real cells,
   real evictions). It is used to validate the simulator, on the local GPU
   and on a rented A100.
7. **An integration into the LooseLeaf backend**, off by default and
   tested: runs queue under the configured policy instead of failing, and
   cold prefetches pass the policy's gate.
8. **A monitoring framework.** The simulator and testbed share one event
   log and time-series format, and the testbed adds NVML GPU sampling and
   dashboards. All metrics are listed in §5.3.

## 2. Background: the admission path today

A **run** is placed on the first of: the session's warm worker, a free GPU
slot, or a slot freed by evicting an idle worker chosen by GreedyDual. A
cold placement forks a worker from a pre-initialised zygote and restores
the state the cell references. If none of the three is available, the run
fails and the user must re-run the cell.

A **prefetch**, sent while the user edits a cell, goes through the same
placement and may also evict. On a warm worker it just loads the cell's
state; otherwise it spawns a worker that is held RESERVED for the coming
run.

GreedyDual gives each idle worker the priority *L(s) = H_s + c(s)*. *c* is
the number of bytes of resident state (what an eviction throws away and a
restore must reload), and *H_s* is the host clock when that state last
changed. Victims are chosen keep-warm (idle) workers first, then RESERVED
ones, each by minimum
*L* with an LRU tie-break (appendix of the LooseLeaf paper). Prefetches
come from the edit window. A run that arrives while its prefetch is still in
flight *attaches* to it.

## 3. Design

### 3.1 The scheduling layer

A policy makes four decisions over a read-only view of the pool:

- **ordering:** which waiting request goes next;
- **placement:** a free slot, or an eviction, and on which host;
- **victim choice:** which idle worker to evict;
- **prefetch admission (the gate):** whether a prefetch may take capacity.

The view exposes hosts and slots, sessions with their worker state (BUSY /
STARTING / WARMING / IDLE / RESERVED / EVICTING) and GreedyDual priority, the runtime
predictor, per-user attained GPU time, prefetch statistics, and the queued
runs. Policies never change state themselves: the admission loop asks for
one decision at a time and applies it.
Warm hits never reach the policy, because the GPU is already held by that
session.

### 3.2 Policies

| policy | ordering | notes |
|---|---|---|
| today | none: admit on arrival or fail | LooseLeaf's current dispatcher, also called fail-and-retry: the user retries after 5 s |
| FIFO | arrival | |
| SJF | predicted execution time | uses any predictor (§3.5) |
| fair share | least attained GPU-seconds (optionally decayed) | |
| priority | static per-user class, FIFO inside | |
| aware v1 | (*pred* + *cost*) · (1 + 0.5 · *usage*) − 0.1 · *wait*, with *usage* normalised by the mean across users | October version; usefulness-gated prefetch |
| **aware v2** | runs before prefetches; a request that has waited longer than 8× its estimated size + 30 s goes first (FIFO among such requests); otherwise SJF on predicted runtime **+ estimated cold-start cost** in factor-2 size buckets, with a **fair-share tie-break** inside a bucket | cost/locality-aware host choice; **selective prefetch gate** by default; parameters chosen on validation seeds (§6.6) |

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

- **Off** — never admit.
- **Always** — admit whenever placement finds capacity (LooseLeaf today).
- **Selective** — admit only if *demand is low and reuse is likely*:
  - no run is queued;
  - at most 75% of slots are executing, starting, warming, or claimed by
    an admitted request whose eviction is in progress;
  - the user's prefetches usually turn into runs (≥ 50%, with the benefit
    of the doubt below 3 prefetches);
  - an eviction may only displace a keep-warm worker, never another
    session's RESERVED one.
- **Paperweight** — a free slot is always granted. An eviction may only
  displace a keep-warm worker whose session has been idle for at least 30 s,
  and never a RESERVED one. The 30 s comes from the JuNE traces (§6.10):
  a session that has just gone idle runs again within 10 s about as often
  as a prefetched cell's run arrives, so evicting it to make room for a
  prefetch is an even trade that costs a cold start.

### 3.4 Latency vs utilization: reserving idle capacity

There are two knobs. The original *prefetch reserve* stops prefetches from
taking the last *k* free slots. The new **interactive reserve** stops runs
predicted to take longer than 10 s from taking the last *k* *available*
slots (free, or held by an evictable keep-warm or RESERVED worker). Those slots stay for
short, interactive cells. Utilization drops because slots sit idle on
purpose, and long cells wait longer.

### 3.5 Predicting a cell's runtime from its code

A static pass over each cell's syntax tree extracts 27 features. Like the
LooseLeaf analyzer, it can resolve constants defined in earlier cells. The
features are:

- loop trip counts (counted loops, loops with a constant bound,
  comprehensions, helpers called inside loops), giving the total number of
  innermost iterations summed over loop nests;
- calls, model forwards, backward passes, optimizer steps, matrix
  multiplications, convolutions and host synchronisations, each weighted by
  the enclosing trip counts;
- batch size, the largest constant, elements allocated by tensor
  factories, and parameters of layers built in the cell;
- epoch and step keyword hints;
- the static class (training / inference / other) and API flags;
- the bytes of state the cell references (from the session manifest).

Predictors:

- **Hint** — cell history (an exponentially weighted average keyed by user
  and code). When the user *edits* a cell, its code changes but its place
  in the notebook does not. The hint then rescales the cell's last runtime
  by (*iterations*_new / *iterations*_old)^1.0 · (*batch*_new /
  *batch*_old)^0.5. These exponents match a least-squares fit on the
  corpus (§6.1).
- **Learned** — the network trained on the GPU (§4.2). It predicts
  log(runtime) = log(iterations) + f(features): the loop count is a fixed
  offset, and the network learns the per-iteration cost. Inputs are clamped
  to the training range.
- **Hybrid** — the hint, falling back to the learned model for cells with
  no history.

## 4. Implementation

### 4.1 Simulator

The simulator is a discrete-event model of the admission path above. This
project added:

- per-template **state residency**: a warm worker that already holds a
  cell's template state restores nothing;
- **processor sharing** when several slots share one GPU, at the measured
  aggregate-throughput curve *s(n)*;
- the interactive reserve and the prefetch gates, including Paperweight;
- the two workloads of §5.1;
- predicted runtimes on every run, so prediction error can be scored on the
  runs the scheduler actually saw;
- a monitor time series and a cost model calibrated from measurements.

Its test suite has 92 tests. Invariants on slot occupancy are checked after
every event (slots are never oversubscribed, and only live workers hold
slots), and regression tests check that every run executes exactly once.

### 4.2 GPU corpus, calibration and the learned predictor

We generate 68 notebook *templates*: a setup cell (data, model, optimizer)
with 3–7 *variants*. Variants are cells that differ only in loop constants,
the way a user edits and re-runs a cell. The templates cover 12 families.
Every variant is timed on the GTX 1650 SUPER in a worker process, with a
CUDA synchronisation around each run (1–3 runs, median taken), along with
its peak memory and the bytes of state it references and defines. No run
failed.

A second pass adds one long variant per training, inference or generation
template (38 cells), scaled to 15–60 s using its measured runtime. That
makes 419 cells:

{{TABLE:corpus}}

The cost-model inputs are measured on the same machine (§6.0), apart from
the documented constants and the exception described in §5.2. The learned
predictor is trained with PyTorch on the GPU (AdamW, Huber loss on
log(runtime), a 3-seed ensemble) and compared with gradient boosting, a
log-linear model and class/global priors under three protocols:

- random 5-fold;
- unseen *template* (a new notebook);
- unseen *family* (code unlike anything in training).

The simulator evaluates the exported ensemble without PyTorch; training
checks that the two agree to within 10⁻³ in log-seconds.

### 4.3 Real-GPU testbed

The testbed *is* the simulator's engine, run in wall-clock time. Its four
costly transitions become real commands to K slot-worker processes on the
GPU, and the workers' replies drive the event loop:

| transition | real command |
|---|---|
| spawn | slot reset + the measured CUDA-init delay |
| restore | load the template's checkpointed state onto the GPU |
| execute | the cell's real code |
| evict | free the session's GPU state |

Everything else is the same code: queueing, the policies, GreedyDual,
prefetch attachment and reserved-worker expiry. A comparison with the
simulator therefore tests the cost model, not two implementations. It also
means that the testbed does **not** exercise the LooseLeaf backend: the
backend's queue is tested separately (§4.4, §6.9). GPU utilization and
memory are sampled at 4 Hz through NVML, and each run produces an event
log, a time series, a summary and a dashboard.

### 4.4 Backend integration

In the LooseLeaf backend, a configuration switch (off by default) puts an
admission queue in front of GPU worker acquisition:

- a warm hit bypasses the queue;
- otherwise, if nothing is waiting, the run tries to acquire a worker
  directly;
- if the pool is exhausted, the run waits.

A background loop builds the policy's view of the pool from Redis (free
devices, worker states, GreedyDual priorities and each session's last
access), asks the policy for the next decision, and grants that request,
which then acquires a worker through today's path. Grants in flight count
as claimed slots. A run that loses a race to another server is re-queued
with its original arrival time, and after a timeout it fails as it does
today.

Placement and victim choice are unchanged. Run completions feed fair-share
usage and the predictor, and a prefetch asks the policy's gate before
placement can evict anyone. Any gate can be configured, including
Paperweight, but Paperweight has not been tested in the backend. The
integration has 14 new tests and the end-to-end check in §6.9; the existing
backend tests that run on Windows still pass.

### 4.5 Monitoring framework

The simulator and the testbed write the same per-request event record:
arrival, admission, start and finish times; placement host; warm-hit,
prefetch-hit, eviction and cross-host flags; retries; restore time and
bytes; and the predicted runtime. Results are rebuilt from these records,
so a simulated and a measured run are summarised by identical metric code.
The engine also samples queue lengths and slot states, and the testbed adds
NVML utilization and memory, drawn as per-run dashboards.

## 5. Methodology

### 5.1 Workloads

**Corpus workload** (default for E1–E11). Closed-loop users, each with a
6-cell notebook drawn from the corpus (30% training templates). Each cycle:
think (exp., mean 20 s) → edit window, during which a prefetch is sent →
run after the window (exp., mean 5 s) → wait for completion. 30% of runs
follow an edit that switches the cell to another variant of its template.
10% of notebook cells need packages missing from the import cache (+3.9 s
on a cold start; see §5.2). Runtimes are the measured medians × lognormal noise (CV
5%, the measured run-to-run variation is 1.7%). Speculation-heavy users
fire extra prefetches for cells they never run.

**JuNE-timed workload** (E12 and the A100 runs). JuNE
(JetBrains-Research/JuNE, Apache-2.0) logs people solving data-science tasks
in Jupyter for a working day each. After extraction it has 9,055 code-cell runs in 31 sessions from 19 users. Each simulated
user replays one session's rhythm, looped from a random start: *when* a
cell runs, *which* cell (the same one, the one below, another), and whether
its code changed since its last run. *What* the cell costs comes from the
GPU-measured corpus, and an edit switches the cell to another variant. A
run of an edited or new cell is preceded by a prefetch, sent so that the
last 70% of the gap before the run is the edit window (JuNE has no
keystroke events). For edited cells this puts the median edit window near
9 s (0.7 × the 13 s median gap), the LooseLeaf paper's figure. Re-runs of
unchanged code get no prefetch.
Every JuNE cell is treated as a GPU cell. The seed decides which sessions
the users replay and where each replay starts.

**Synthetic workload.** The October setting (placeholder costs, synthetic
cell sizes), kept for continuity.

**Defaults.** 4 GPUs on one host. 4 h simulated with a 10-minute warm-up
excluded. 5 seeds, mean ± 95% CI (t-distribution).

Users draw from per-user random streams, so every configuration compared
on a seed sees the *same* users thinking, editing and choosing cells at the
same times. Comparisons are paired.

### 5.2 Calibration

The cost model's inputs come from §6.0. Three inputs cannot be measured on
one Windows machine and are documented constants: the zygote fork and
app-init time (50 ms), the RPC part of an eviction (10 ms), and the
cross-host pull bandwidth (1 GB/s, roughly 10 GbE). E7 sweeps the spawn cost (which contains the 50 ms) and the
local restore bandwidth; the cross-host bandwidth is not swept.

One input does not follow the calibration. The import-cache miss is
measured at 2.72 s (§6.0), and the testbed and its simulator replays use
that value, but the corpus and JuNE workloads in the simulation
experiments charge the workload code's default of 3.9 s, because the experiment scripts never pass
the calibrated value to the workload. Only the 10% of cells marked as
missing packages pay it, and only on a cold start, so the simulated cold
starts of those cells are about 1.2 s too expensive. We did not re-run the
experiments with the measured value. E7 shows that a costlier cold start
hurts every policy and v2 the most, so this choice is, if anything,
unfavourable to v2.

### 5.3 Metrics

| metric | definition |
|---|---|
| cell-start latency | started − first submission, including queueing, retries, spawn, restore. p50/p95/p99, mean and maximum, also per static class |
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
   its session unadmitted until the eviction finished. A run arriving in that
   window was admitted *again*. In the simulator that evicted a second
   victim for nothing. On the testbed it orphaned a worker process, which
   is how we found it. Sessions waiting on an eviction now behave as
   STARTING: a run attaches and a prefetch goes to the mailbox. There are
   regression tests for both corrections.

### 5.5 Out-of-fold predictions

The learned model is trained on the corpus, and simulations draw their
cells from the same corpus. To avoid scoring the model on its training
data, simulations use each cell's prediction from the model trained
*without that cell's template*. Unseen-family and in-sample variants are
reported in E6.

### 5.6 Statistics

Each simulated configuration runs on the same 5 seeds, so comparisons are
paired per seed. Tables of paired changes give the mean change and its 95%
CI half-width over the seeds, and mark it **bold** when the CI excludes 0.
With five seeds and many comparisons, a few bold entries are expected by
chance, so we rely on consistent patterns across loads rather than on any
single cell. The testbed runs on the local GPU are single seeds and the
A100 runs two seeds, so their differences carry no confidence intervals.

## 6. Results

Unless stated otherwise:
- the setting is the corpus workload, calibrated costs, 4 GPUs, 4 h
  simulated, 5 seeds;
- figures show mean ± 95% CI;
- **p95 means cell-start latency over all runs submitted in the window**.
  A run that never started counts its wait so far, and a run the user
  abandoned counts its wait until they gave up. This matters (§6.2):
  percentiles over completed runs alone hide starvation.

All results in §6.0–6.7 and §6.10 are from the simulator (§6.0's inputs
and §6.1's predictor accuracy are GPU measurements). §6.8 and §6.11 are
real GPU runs, and §6.9 is the real backend queue without a GPU.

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

**Caveat: the corpus favours this rule.** Corpus variants differ *only* in
loop constants (§4.2), so the hint is scored on exactly the kind of edit it
models. Real edits also add layers, change data or rewrite code, and the
hint's accuracy on those is untested. History-only prediction is the
fallback that does not depend on this.

**Inside the scheduler (E6).** SJF at 40 users:

![E6](figures/e6_predictors.png)

{{TABLE:pred_sim}}

SJF is only as good as its predictor.
- With history-based predictors it is within noise of the oracle
  (30–38 s vs 29–35 s).
- With a class prior, session mean or constant it degrades to 45–102 s.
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
   12% better than SJF. That is consistent with its selective prefetch
   gate: in E4 (§6.3), the selective gate alone makes SJF 17% faster at
   8 users.
2. **Moderate load** (16–32 users; GPU utilization 0.5–0.8). Ordering
   matters.
   - Today's fail-and-retry is worst. At 32 users, users abandon ~100 runs
     per seed, and p95 is 58 s.
   - Queueing in arrival order (FIFO) brings that to 36 s, and size-based
     ordering to 29–32 s.
   - v2 is 20–26% better than FIFO and 7–10% better than SJF (significant
     at 24 users). These gains likely come from adding each cell's
     cold-start cost to its size and from prefetching selectively; we did
     not separate the two, and SJF with the selective gate alone (E4: 5.9,
     14.4 and 30.4 s at 16, 24 and 32 users) comes close to v2.
   - On 8 GPUs at 48 users, v2 is 23% better than SJF and 33% better than
     FIFO.
3. **Overload** (≥ 40 users on 4 GPUs, ≥ 80 on 8). Demand exceeds capacity,
   and the policies differ in *who* waits:

{{TABLE:e1_starve}}

- **SJF** keeps p95 near 31 s, even counting never-started runs, because
  only ~0.2% of runs starve. Those runs wait up to **3.8 hours**, and
  per-user service collapses (Jain 0.94 at 48 users, 0.90 at 64).
- **Aware v2**'s aging bounds every wait: the longest wait in any run was
  22 minutes (the table's "longest wait" is the mean over seeds of each
  run's longest wait, about 19 minutes in overload). It keeps Jain at
  0.999. The price is p95: v2 is already 17% behind SJF at 40 users, and
  at 48 users its p95 is 84 s against SJF's 34 s.
- **FIFO** has the smallest worst case of the queueing policies (at most
  155 s in any run) but the worst median (48 s at 64 users).
- **Fail-and-retry** abandons 830–2,010 runs per seed on 4 GPUs at 48–64
  users (up to 2,580 on 8), and its 100 s p95 is the retry limit, not service.
- **Static priority and plain fair share** are the worst queueing policies
  at 32–48 users. Ordering by user rather than by cell size lets long cells
  block short ones (fair share: 113 s at 48 users). In deeper overload
  (64 users on 4 GPUs) both versions of aware have a higher p95 than
  either, as their aging takes over.

Aware v1, the October policy, behaves like v2 below saturation (its
cost-aware size is the same idea). Above saturation its linear aging lets
waits reach 1,700–1,900 s.

8 GPUs on 2 hosts (cross-host restores at 1 GB/s); the overload breakdown
for this pool is in Appendix B:

{{TABLE:e1_8gpu_p95}}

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
with the hybrid predictor, and only the prefetch gate varies. These results
use the corpus workload; under real notebook rhythm (§6.10) the selective
gate does *not* help, and Paperweight does.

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
- **With a speculation-heavy user** (15 never-run prefetches per minute;
  the "+spec" rows), selective beats always by 9% at 32 users.

The same shape appears in the synthetic deck setting. So the deck's
qualitative claim (prefetch helps at low load and hurts at higher load)
survives the load correction, but the effect is ~10%, not +63%. The
selective gate removes it.

{{TABLE:gate_ablation}}

This ablation was run with one speculation-heavy user ("corpus+spec").
Of the gate's four rules, the **empty-queue rule does the work**: removing
it gives back most of the damage (+6% p95 and +34% evictions at 32 users).
At 48 users only the eviction effect holds (+36%); p95 is slightly lower
without the rule (32.4 vs 33.0 s, within noise).
At these loads the busy-share and usefulness rules are subsumed by it. The
usefulness rule matters only when queues are short and a speculative user
is present.

**Speculation (E3, 40 users).** Speculative prefetches don't move SJF's
p95 (34–36 s). They do inflate its evictions from 19.8k to 22.4k, as
never-run prefetches displace warm workers. With the selective gate,
evictions stay at 13.6–13.8k with a similar p95 (within the CIs). The values below are
p95 in seconds, with the number of evictions per 4-hour run (mean over
seeds) in parentheses:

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

**The interactive reserve belongs with SJF.**

The prefetch reserve (keeping prefetches off the last free slots) helps
modestly at 24 users:

{{TABLE:prefetch_reserve}}

![E11](figures/e11_consolidation.png)

Consolidation at 32 users (the 48-user rows are in Appendix B):

{{TABLE:consol_32}}

**Consolidation.** Here several warm workers time-share each GPU, at the
measured cost s(n) = 0.74.
- **Moderate load (32 users).** Packing 4 workers per GPU raises the
  warm-hit rate from 0.02–0.07 to 0.62–0.66. It cuts p95 4.7–5.9×: SJF 32.0 → 5.5 s, aware v2 29.3 →
  5.3 s, FIFO 35.9 → 7.7 s. It gives up 4–9% of useful GPU utilization to
  time-sharing overhead.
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

Each setting has one speculation-heavy user: "synthetic" is the October
deck's setting, "corpus" the default workload, at 16 and 40 users.

{{TABLE:diag}}

![diag](figures/diag_aware_v1.png)

**The October +37% does not reproduce.**
- In the deck's own setting, with the load correction, aware v1 is within
  noise of SJF and of v2 (55–60 s p95). Its term ablation changes nothing
  significant there.
- In the corpus setting, v1 is +12% over SJF (within the CI). The term
  that costs tail latency is the **linear aging** term (−0.1 · *wait*):
without it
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
one speculative user, over 36 configurations (32 threshold variants and
4 HRRN variants) × 2 gates. "Longest wait" in these tables is each run's
longest wait, averaged over seeds and over the three loads; at the highest
load (40 users) it is larger. The table shows the configurations on the
trade-off front between p95 and the longest wait:

{{TABLE:tune}}

Two follow-ups compared an absolute starvation cap with proportional aging
and HRRN (the HRRN rows come from the same tuning runs), and exact SJF with
factor-2 buckets plus the fair-share tie-break when a quarter of the users
are training-heavy. The cap and no-aging arms in the first table use exact
SJF with the cost term; HRRN orders by response ratio, with the cost term in
each cell's size. Both arms in the second table use the 900 s cap:

{{TABLE:cap}}

{{TABLE:fairtune}}

**Starvation guards trade p99 for the worst case.**
- With no aging, p95 is best, but the longest wait averages 84–87 minutes
  over the three loads, and about 3.4 hours at 40 users.
- An absolute 15-minute cap keeps the longest wait at 12 minutes averaged
  over loads (15 minutes at 40 users), but doubles p99 (207 s vs 86 s).
  Long cells that hit the cap together occupy the GPUs at once (a convoy).
- HRRN and the 300 s cap give the shortest longest waits (about 5 minutes
  averaged over loads, 8 minutes for HRRN at 40 users), but HRRN costs 80%
  in p95 (48 vs 27 s), because every waiting cell's ratio grows.
- Proportional aging (aged once the wait exceeds 8× the cell's estimated
  size + 30 s) bounds *each cell's slowdown*: it protects short cells as
  well as long ones. It keeps p95 within 6% of the best and p99 at 125 s.
  Its longest wait averages about 20 minutes (1,192 s) over loads, and
  32 minutes at 40 users.

Factor-2 buckets with the fair tie-break cost at most ~4% p95 with identical
users (3% at the default configuration), but help by 11% when users differ (42.0 vs 47.2 s, measured with the
900 s cap). **v2's defaults are therefore: cost-aware size in factor-2
buckets, fair-share tie-break, proportional aging ×8, and selective
prefetch admission.** The cap remains a documented knob for deployments that
need a hard bound.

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
costs, and processor sharing at the measured s(n).

{{TABLE:testbed}}

![testbed, aware v2, 8 users](figures/testbed_aware_native_u8_k3_s0.png)

**On real hardware the policies rank as in simulation.**

- **8 users on 3 slots** (more sessions than slots). Aware v2 had the
  lowest p95: 10.5 s, against SJF's 14.0 s (−25%), FIFO's 16.8 s (−37%)
  and today's fail-and-retry at 25.3 s (−58%). Its p99 is 2.5× lower than
  every alternative (19 s vs 47–50 s).
- **4 users** (slots mostly suffice). All policies start cells in under
  0.3 s at p95, since 95–97% of runs find their cell prefetched. Only
  fail-and-retry shows a 5.3 s p99, from occasional retries.
- **Errors.** No cell failed or ran out of memory in any run.
- **Caveat.** Each run is one 15-minute seed, so these testbed differences
  carry no confidence intervals of their own. The simulator's 5-seed runs
  of the same configurations are noisy at this length (Appendix B).

**GPU time-sharing is as expensive as calibrated.** At 8 users NVML reports
the GPU 94–96% busy, yet only 0.73–0.74 of solo-speed work gets done per
second. That is the time-sharing efficiency measured in §6.0
(s(n) = 0.74), observed independently under a real workload. Co-running
cells take 2.7–3.1× their isolated runtime (1.17× at 4 users).

![E9](figures/e9_validation.png)

The simulator was compared with the testbed metric by metric, replaying
the testbed's seed (identical user behaviour) and 5 other seeds. The full
comparison is in Appendix B; in summary:

| metric | simulator vs testbed (same seed) |
|---|---|
| throughput | −5% to +2% |
| useful GPU utilization | within 1–5% |
| warm-hit rate | within ±6% (FIFO −16%) |
| evictions per hour | within ±8% |
| mean queueing delay | within ±23% at 8 users |
| p95 at 8 users, fail-and-retry | exact (25.3 s vs 25.3 s) |
| p95 at 8 users, queueing policies | 24–35% pessimistic |

Apart from p50 at 4 users (0.01 s measured against 0.00 ± 0 simulated, the
IPC overhead noted below), every testbed value also lies inside the
simulator's 5-seed CI, but those intervals are wide (for example 32.4 ± 29.2 s for one p95), so that check
says little; the same-seed comparison above is the informative one. The
prefetch-hit rate equalled the warm-hit rate in every run, testbed and
simulator alike, so only the warm-hit rate is listed.

**Where it diverges.**
- The pessimism at 8 users suggests that real time-sharing of these mixed,
  sync-heavy cells is somewhat kinder than the curve measured on
  compute-bound loops.
- At light load the testbed adds ~10 ms per start (process IPC and command
  dispatch) that the simulator does not model. This is why p50 reads
  "−100%": 0.01 s vs 0.00 s.

**Conclusion:** on this GPU, with the measured sharing curve, the simulator
ranks policies correctly, predicts throughput and cache behaviour within a
few percent, and overestimates tail latency under contention. The A100
check (§6.11) found the opposite error when GPU sharing was modelled
differently, so the simulator's absolute latencies should not be read as
conservative bounds.

### 6.9 The backend admission queue, end to end (E10)

![E10](figures/e10_backend.png)

{{TABLE:e10}}

The backend's real admission queue and policies ran against a 2-device
pool that enforces capacity, with 24 runs per burst from 6 users and
durations scaled down 1:20 (the table reports waits converted back to
unscaled seconds). Today's path showed users 59–205 dispatch errors per
burst, and in one burst 6 runs were abandoned after 20 retries. With the
queue there were no errors in any burst, and at most 2 devices were ever
held. SJF cut the mean wait of short cells from about 27 s (FIFO) to about
7 s. Default's mean wait is not comparable: it leaves out the abandoned
runs. No GPU work ran in this experiment.

### 6.10 Real notebook rhythm and the Paperweight gate (E12)

E1–E11 model *when* users run cells. E12 replays it from the JuNE traces
(§5.1) and asks whether the earlier conclusions hold, in particular for
prefetching. Settings are otherwise the defaults: 4 GPUs, 4 h, 5 seeds.
Waits under this workload are short at light load, so we report the mean
cell-start latency as well as p95.

**Why 30 seconds.** How likely is a session to run again soon, given how
long it has already been idle?

{{TABLE:june_stats}}

A session that has just gone idle runs again within 10 s 46% of the time,
about as often as a prefetched cell's run arrives within 10 s (49%).
Evicting a just-idle worker to make room for a prefetch therefore trades
one likely run for another, and costs a cold start. Once a session has been
idle for more than 30 s the chance falls to 20%, and only 22% of idle gaps
last that long. (21% of gaps are zero: the next run was queued while the
previous one was still running.) Paperweight
lets a prefetch evict only such workers (§3.3).

![E12 gates](figures/e12_gates.png)

**Prefetch gates under real rhythm.** Each cell is the paired change
against prefetching always (today), for mean cell-start latency and for
evictions:

{{TABLE:e12_gates}}

- **In this table, Paperweight's estimate is never worse than always, at
  any load or for any queue.** It cuts evictions by 16–46% and mean start latency by
  2–18%, significant at most loads.
- **Turning prefetch off** also cuts evictions (15–41%, less than
  Paperweight at light load) and roughly matches Paperweight's latency at
  16 sessions and above (except v2 at 16 sessions: −7%, not significant,
  against −12%). At light load (6–8 sessions),
  however, it is 5–13% *slower* than always (not significant), while
  Paperweight is 6–18% faster.
- **The selective gate, the corpus workload's best (§6.3), does not
  carry over.** With FIFO and v2 it is up to 10% slower than always at
  6–12 sessions (significantly so in 3 cases) and raises evictions
  slightly. We did not isolate why.

The idle threshold matters little once it is above zero:

{{TABLE:e12_threshold}}

A threshold of 0 s (any keep-warm worker may be evicted, but never a
prepared one) gains little (at most 6%, for today's dispatcher), and it is
worse than always for FIFO and v2 at 12 sessions. Thresholds from 10 s to 120 s perform within noise of each
other. The 30 s default was chosen from the trace statistic above, not
tuned on these seeds.

![E12 load](figures/e12_load.png)

**Policies under real rhythm.** Mean cell-start latency, as the paired
change against today's dispatcher (prefetch always). PW =
Paperweight:

{{TABLE:e12_load_mean}}

p95 cell-start latency, same comparison:

{{TABLE:e12_load_p95}}

- **v2 with Paperweight cuts mean start latency by 41–49% at 16–32
  sessions**, and p95 by 35–59%. At 8 sessions the gain is 20%.
- **Most of it is the queue.** Queueing and ordering alone (v2 with its
  default selective gate) give −34 to −42% at 16–32 sessions. Paperweight
  alone, on today's dispatcher, gives −6 to −15% across 8–32 sessions
  (−6 to −10% at 16–32, not significant at 16 and 20).
- **With the same gate, v2 and SJF are nearly equal.** v2 + Paperweight
  and SJF + Paperweight are within 3 points of each other at every load
  (each compared with today; they were not compared with each other
  directly), and with their own gates v2 is no better than SJF at 8–16
  sessions. This suggests that under real rhythm, v2's edge over SJF in the
  next table comes from the gate rather than from the ordering.
- **Today's dispatcher abandons runs** from 20 sessions upward (on average
  0.8 to 44 runs per seed); none of the queueing policies does.

v2 with Paperweight against the queueing policies with their own gates:

{{TABLE:e12_vs}}

It beats FIFO by 11–31% and SJF (prefetch always) by 8–16% in mean start
latency at every load, all significant. Its edge over v2 with the selective gate, which is the effect of the
gate alone, shrinks with load: 13–17% at 8–20 sessions, within noise at 32.

**Robustness.** Appendix B repeats the gate comparison with 5× and 17×
larger session state (emulated by a 5× and 17× slower restore), 35% of cells on the GPU, a halved or full-gap edit
window, 8 GPUs, and 2 hosts × 4 GPUs. Across those 42 setting × queue ×
load combinations, Paperweight is never significantly slower than always
and is significantly faster in 28. Prefetch off is significantly slower in
5, and selective in 11. The weakest case is a halved edit window at
8 sessions, where Paperweight is 21–24% slower than always, within wide
CIs.

![E12 hold](figures/e12_hold.png)

**A negative result: holding a worker after a run.** JuNE users often run
several cells in quick succession (41% of runs are part of such a
run-through). Keeping a session's worker out of the victim list for a short
time after its cell ends should help them. It does, but at everyone else's
expense (v2, paired change against no hold):

{{TABLE:e12_hold}}

Fixed holds cut the run-through delay by 18–43% but raise everyone else's
mean start by 11–222%. The overall mean is flat or worse. Even an oracle
that holds only when the next run is known to come within 2 s nets −5% to
−10%, within noise. We keep the hold as a measured negative result; it is
off by default.

### 6.11 The A100 check: Paperweight on a real GPU

To check E12 on real hardware, we ran the testbed (§4.3) on a rented
NVIDIA A100-SXM4-40GB under Linux. **This was a smaller version of E12, not
the same experiment:**

- 4 slot workers time-sharing **one** GPU (E12's simulations have 4 separate
  GPUs);
- 24 JuNE-timed sessions; cells limited to what four slots can hold
  (≤ 350 MB peak memory, ≤ 150 MB restored state, ≤ 30 s runtime: 275 of the
  419 cells);
- today's dispatcher and v2, each with prefetch always and with
  Paperweight, on seeds 0 and 1, for 11 minutes each (1-minute warm-up):
  8 runs in all.

{{TABLE:a100}}

The two seeds replay different JuNE sessions, and seed 1 is much busier:
83–85 cells per minute against 54, and the GPU 56–60% busy against 19–20%.
"Speed factor" is the measured cell time over the corpus time on the GTX
1650 SUPER: cells ran 2–3× faster on the A100, and
slower on seed 1, where more of them overlapped. The retries are today's
fail-and-retry; no cell failed in any run.

**Paperweight on the A100.** Real changes, and the simulator's same-seed
predictions for them:

{{TABLE:a100_effect}}

- **Paperweight cut evictions by 37–50% and mean start latency by 12–31%**
  in all four pairs (two queues × two seeds).
- **v2 with Paperweight vs today:** mean start −14% on seed 0 and −41% on
  seed 1. On seed 1 the queue alone raised evictions by 59%; with
  Paperweight they returned to today's level.
- These are single runs, so the differences carry no CIs, and the setup
  differs from E12's (above). The 41% on seed 1 should not be read as
  confirming E12's 41–49%.

**How well the simulator predicts the A100.** Each A100 run was replayed in
the simulator with the same seed. The simulator's cell times come from the
GTX 1650 SUPER, so for each run they were multiplied by that run's speed
factor. That factor already includes the slowdown from time-sharing, so the
4 slots were simulated as independent GPUs. The factor is fitted from each run's own measurements; the
simulator then predicts everything else.

{{TABLE:a100_val}}

- **Throughput:** within 1.3% in all 8 runs. This is weak evidence: with
  the GPU 19–60% busy, throughput is set mostly by the replayed users, not
  by the GPU.
- **Evictions:** within 8% in 6 of 8 runs. The two misses are Paperweight
  runs on seed 1, where the simulator predicted 16% too many. It therefore
  understated Paperweight's eviction cut there (−30% and −35% predicted,
  against −37% and −39% measured).
- **Mean start latency:** 4–17% too low on seed 0, and 26–39% too low in
  three of the four seed-1 runs (the fourth is 8% too high). Queueing
  delays on seed 0 are near zero (0.02–0.07 s), so their large relative
  errors mean little.
- **Direction of effects:** the simulator agreed with the A100 on the
  direction of every eviction change but one, where the A100 showed no
  change (+0%) and the simulator +8%. For mean start latency on the busy
  seed it did **not** agree: it predicted no gain from Paperweight (0% and
  +4%) where the A100 measured −17% and −31%, no gain from v2's queue alone
  (+1% against −14%), and none from v2 + Paperweight over today (+5%
  against −41%). On the quiet seed it got every direction right.

**What this says about the simulator.** It counts work and evictions well,
but it underestimates waits under load in this setup, and with them the
benefit of better scheduling. A likely cause, not yet confirmed: one
average speed factor per run blurs the busy moments when cells overlap and
slow each other down, which are the moments that build queues. On the local
GPU, where the simulator modelled sharing with the measured curve, it erred
the other way (§6.8). The next step needs no new GPU time: estimate the
A100's slowdown at 1–4 overlapping cells from the runs' event logs, replay
with that curve, and check whether the seed-1 gap closes.

## 7. Discussion: what to deploy

1. **Turn on the queue.** Any queueing policy removes the
   fail-and-retry loop. At 32–64 users, fail-and-retry completes
   2–22% fewer cells than the queueing policies, and users abandon hundreds
   of runs. At 24–32 users its p95 is about 60% above FIFO's and twice
   v2's. In the backend this is one configuration setting (a second one
   selects the hybrid predictor; the default predictor uses history only).
2. **Order by predicted size, including the cold-start cost.** Use the
   hybrid predictor: cell history, loop-steps rescaling for edited cells,
   and the GPU-trained model only as a cold-start prior. On the corpus
   workload below saturation, aware v2 and its predecessor v1 have the
   lowest p95 (within a few percent of each other, and 7–10% ahead of SJF);
   we prefer v2 because its aging bounds every wait in overload (§6.2,
   §6.6). Under real notebook rhythm, v2 and SJF are within 3 points of
   each other when given the same prefetch gate (§6.10), which suggests the
   ordering matters less there than the gate.
3. **Gate cold prefetches with Paperweight.** Under real notebook rhythm
   it is never significantly slower than always in any of 60 load × queue ×
   setting combinations (its estimate is worse in 3 of them, all at
   8 sessions with a changed edit window, and within noise), and its
   eviction and latency gains were seen again on an A100. Prefetch off and the selective gate are
   each significantly slower than always in some combinations. Two caveats:
   Paperweight was never run on the corpus workload, where E4 compared only
   off, always and selective (and found selective best, §6.3); and v2's
   default gate in the code is still selective. Combining Paperweight with
   the selective gate's empty-queue rule was not tested. The backend can be
   configured to use Paperweight, but it has not been tested there.
4. **Below saturation, spend capacity on warmth.** Either consolidate more
   warm workers per GPU (about 5× lower p95 at 32 users, if memory allows),
   or reserve slots for interactive cells with SJF ordering (−61%
   interactive p95 for −20% utilization).
5. **Above saturation, choose explicitly.** SJF gives the best p95 but lets
   a few cells wait for hours. Aware v2's aging bounds every wait (at most
   22 minutes in any run).
   The right fix is more GPUs. A **load-adaptive starvation guard** (age
   requests only while the queue stays non-empty) is the natural next step,
   to get SJF's tail and v2's bound together.
6. **Validate end to end before deploying.** No experiment has yet run the
   real LooseLeaf backend, with the queue and Paperweight on, on real GPUs
   under realistic load. That, on a multi-GPU Linux host, is the most
   important missing measurement.

## 8. Limitations

- **What ran where.** Most results are simulated. Real-GPU runs used the
  testbed, which runs the simulator's scheduling code against real GPU
  work; the backend's queue was tested without a GPU (E10). Nothing has run
  end to end.
- **Two GPUs, both time-shared.** The local testbed has one GTX 1650 SUPER
  (4 GB) under Windows (WDDM), where two or more co-running processes reach
  only ~74% of one process's throughput (§6.0). The A100 runs used one GPU
  under Linux. In both, the slots time-share a single GPU, whereas a real
  pool would give each slot its own. The simulator models both cases.
  Multi-host effects (cross-host restore, a remote arena pull) are
  simulated with an assumed 1 GB/s network. They were never measured.
- **Few real-GPU seeds.** Each local testbed configuration ran once for 15
  minutes, and the A100 runs used two seeds of 11 minutes. The simulator's
  5-seed CIs for the same configurations show how noisy such short windows
  are.
- **Simulator latency accuracy.** The simulator's absolute latencies were
  24–35% too high at p95 on the local GPU and up to 39% too low (mean) on
  the A100, depending on how GPU sharing was modelled (§6.8, §6.11). We
  rely on it for comparisons between policies.
- **Emulated pieces.** The zygote fork and CUDA re-initialisation, and
  import-cache misses, are emulated on the testbed with measured delays.
  Windows has no fork, and slot workers are long-lived.
- **The backend integration is tested, not deployed.** The LooseLeaf
  backend needs Linux, Redis, Docker and the zygote. The admission queue
  is exercised by unit tests (against an in-memory pool and the real
  Redis-backed pool on an in-memory Redis) and by E10's end-to-end run, not
  on a live cluster.
  With several server processes, each one schedules its own queue: the
  queue and the per-user usage live in-process.
- **Workloads.** The corpus workload's user behaviour (think and edit
  times, notebook size, edit rate) is modelled. The JuNE workload takes
  *when* and *which* cell from real sessions, but those sessions are CPU
  data science: which cells would use a GPU, how long edit windows last
  (JuNE has no keystroke events), and what each cell costs are modelled.
  The cells themselves are real PyTorch code measured on the GPU, but
  generated from templates whose variants differ only in loop constants;
  they are not users' notebooks.
- **Some existing backend tests cannot run on Windows**, where our
  measurements were made (Appendix A). They fail the same way on the
  unmodified code.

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
  Our tuning (§6.6) found that aging in proportion to each cell's estimated
  size keeps p95 within 6% of no aging, while an absolute cap doubles p99
  and HRRN costs 80% in p95.
- **Caching and keep-alive:** GreedyDual-Size (Cao and Irani, USITS '97) underlies LooseLeaf's worker cache. FaasCache (Fuerst and Sharma,
  ASPLOS '21) applies Greedy-Dual caching to keeping serverless functions
  warm. *Serverless in the Wild* (Shahrad et al., USENIX ATC '20) sets
  keep-alive windows from each function's observed idle times. Paperweight
  is a related idea for a different decision: idle time decides not how
  long to keep a worker, but whether a prefetch may evict it. Jain's index
  (Jain, Chiu and Hawe, 1984) measures fairness.
- **Runtime prediction:** schedulers in this space usually learn from
  history (Tiresias deliberately avoids needing it). We combine history
  with static, code-derived features, as the instructor suggested.

## 10. Conclusion

A shared admission queue with size-based, cost-aware ordering makes
LooseLeaf's GPU pool behave like a scheduler instead of a lottery. In
simulation, failed runs disappear and p95 cell-start latency halves under
load. Under real notebook rhythm, a prefetch rule grounded in the traces,
Paperweight, removes 16–46% of the evictions in simulation, and with v2 it
roughly halves mean cell-start latency against today at 16–32 sessions. A cell's runtime can be predicted
from its code well enough for scheduling: rescaling by loop steps predicts
an edited cell's runtime within 2× for 76% of edits, and a small model
trained on 419
GPU-measured cells orders unseen notebooks with Spearman 0.89. On real
GPUs, the policy and gate comparisons were consistent with the simulator
(on one or two seeds, without confidence intervals), though the simulator's
absolute latencies did not, and an end-to-end run of the backend is still
to come. The same policy module runs in the simulator, on a real GPU, and
in the backend. The measurements that drove it are in this repository,
along with the calibration and the corrections to the October simulator.

## Appendix A. Reproducing everything

Environment: Windows 10, conda env `looseleaf` (Python 3.11.18), PyTorch
2.4.1+cu118, GeForce GTX 1650 SUPER (driver 457.51). `make sched-env`
creates the env. The A100 runs used Linux with Python 3.10.

```bash
make sim-test backend-sched-test        # 92 simulator tests + the testbed engine test; 14 admission + 100 existing backend tests
make corpus measure measure-long        # ~45 min of GPU time -> data/cells.jsonl (419 cells)
make calibrate                          # -> data/calibration.json, data/calibration_pinned.json
make train-predictor                    # trains on CUDA -> sim/src/looseleaf_sim/models/runtime_mlp.json
make tune experiments                   # ~3,100 simulations, ~40 min on 15 processes -> results/*.csv
make testbed testbed-report validate    # ~2 h of real GPU time -> results/testbed_runs.csv, results/e9_validation.csv
make backend-smoke figures              # results/e10_backend.csv, report/figures/*.png

# E12: JuNE-timed workload (needs data/june_runs.jsonl from eval/june_extract.py)
python eval/june_analyze.py             # -> results/june_stats.json
python eval/run_experiments.py e12_june_load e12_june_gates e12_june_gate_sens e12_june_hold e12_june_sens
python eval/e12_report.py --figures     # -> results/e12_paired.csv, report/figures/e12_*.png
python eval/run_testbed.py --matrix june --users 24 --seeds 0,1 --duration 660 --warmup 60   # on the GPU host
python eval/e9_validate.py --prefix june_ --rescale --out results/e9_june_validation.csv

python eval/build_report.py             # this file
```

| artifact | produced by |
|---|---|
| `data/corpus.jsonl`, `data/corpus_long.jsonl` | `gpu/corpus.py` (templates and variants) |
| `data/cells.jsonl` | `gpu/measure.py` (419 measured cells, with features) |
| `data/calibration.json` | `gpu/calibrate.py` |
| `data/june_runs.jsonl` | `eval/june_extract.py` (from JetBrains-Research/JuNE) |
| `sim/src/looseleaf_sim/models/runtime_mlp.json` | `gpu/train_predictor.py` |
| `results/predictor_*.csv` | `gpu/train_predictor.py` |
| `results/<experiment>.csv` (mean, 95% CI) | `eval/run_experiments.py` |
| `results/raw/` (per-seed rows, git-ignored; the A100 run folders under `raw/testbed/june_*` are committed) | `eval/run_experiments.py`, `testbed/run.py` |
| `results/e1_paired.csv` | `eval/build_report.py` (cached from `results/raw/e1_load.csv`) |
| `results/june_stats.json` | `eval/june_analyze.py` |
| `results/e12_paired.csv` | `eval/e12_report.py` |
| `results/testbed_runs.csv` | `testbed/report.py` |
| `results/e9_validation.csv`, `results/e9_june_validation.csv` | `eval/e9_validate.py` |
| `results/e12_gpu_a100.csv` | no script in the repository writes it: it combines the A100 runs' summaries (`results/raw/testbed/june_*`) with their simulator replays (`results/e9_june_validation.csv`) |
| `results/e10_backend.csv` | `eval/e10_backend_smoke.py` |
| `report/figures/` | `eval/make_figures.py`, `eval/e12_report.py --figures` |

**Backend tests on Windows.** `backend/tests/conftest.py` imports a module
that needs `fcntl`, so the backend tests run with `--noconftest`. Three
existing test files (`test_placement`, `test_migration_policy` and
`test_dispatcher_arena_kickoff`) cannot run on Windows, because they reach
Linux-only code (for example, loading `libc.so.6`). They fail the same way
on the unmodified code.

**Configuration.** The backend queue is enabled with
`LOOSELEAF_SCHED_POLICY` (default `default`, meaning off) and its gate is
chosen with `LOOSELEAF_SCHED_PREFETCH_GATE` (`native`, the policy's own
gate, is the default: always for most policies, selective for v2 and the
usefulness rule for v1; or `always`, `selective`, `off`, `paperweight`).
The predictor is chosen with `LOOSELEAF_SCHED_PREDICTOR` (default `ewma`,
history only; §7 recommends `hybrid`). The policies live in
`sim/src/looseleaf_sim/policies.py` and the gates in `prefetch_gate.py`; the
backend queue is `backend/looseleaf_backend/admission.py`.

## Appendix B. Additional tables

**B.1 Overload on 8 GPUs (2 hosts)** (§6.2):

{{TABLE:e1_8gpu_starve}}

**B.2 Consolidation, all loads** (§6.4):

{{TABLE:consol}}

**B.3 Simulator vs the local GPU testbed, every metric** (§6.8). "sim (5
seeds)" is the mean ± 95% CI over 5 other seeds:

{{TABLE:e9}}

**B.4 Prefetch gates under real rhythm, sensitivity** (§6.10). Paired change
in mean cell-start latency against prefetching always:

{{TABLE:e12_gate_sens}}
