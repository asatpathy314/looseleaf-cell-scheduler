# testbed — cell scheduling on a real GPU

A single-machine testbed for the cell-level scheduler. It runs the
simulator's engine (`looseleaf_sim.engine.Simulator`) in **real time**: the
same state machine, the same `looseleaf_sim.policies` objects, the same
GreedyDual eviction, prefetch mailbox, run-attaches-to-transition logic and
reserved TTLs. The only change is in the four transitions that cost time.
Instead of scheduling a completion `cost` seconds ahead, each one sends a
command to a slot-worker process on the GPU, and the worker's reply drives
the completion:

| engine transition | real effect (`testbed/worker.py`) |
|---|---|
| `_spawn` (zygote fork) | `assign`: a free slot worker resets its namespace for the session, then sleeps for the measured CUDA-context creation time (0.16 s), standing in for the fork + CUDA init a zygote child pays |
| `_warm` (restore) | `restore`: `torch.load(map_location="cuda")` of the template's checkpointed state; plus an *emulated* import-cache miss (sleep of the measured cold `import torch`, 2.7 s) for cells marked as needing packages |
| `_exec` | `exec`: the cell's real PyTorch code between `torch.cuda.synchronize()` calls |
| `_evict` | `evict`: drop all of the session's GPU state, `empty_cache()` |

Because the scheduling logic is literally the simulator's, comparing the
two (E9, `eval/e9_validate.py`) tests the **cost model** (spawn, restore,
execution, GPU sharing), not two implementations of the same policy.

## Setup

* K slot workers = K processes on one GPU, each holding one CUDA context
  for its whole life (~0.1 GB, 0.16 s to create). A slot holds at most one
  session; its warm state is the session's restored template namespaces.
* Each notebook cell comes from the measured corpus (`data/cells.jsonl`),
  filtered to what three slots can hold at once on a 4 GB GPU: peak memory
  ≤ 350 MB, restore ≤ 150 MB, runtime ≤ 30 s.
* Each template's setup state is checkpointed once, before the run
  (untimed), as one `torch.save` file per (user, notebook cell). One file
  keeps shared references intact (an optimizer's parameters *are* the
  model's). The corpus cells reference only setup state, so per-cell
  checkpoints are not taken during the run. The cost of saving defs would
  be ~0.57 GB/s on this machine (calibration), and it is left out of both
  the testbed and the simulator.
* The users are closed-loop `CorpusWorkload` users (think 8 s, edit window
  2 s, 2 cells per notebook, 30% of runs follow an edit), with per-user
  random streams. The simulator therefore reproduces the same user
  behaviour for a given seed.

## Running

```bash
python eval/run_testbed.py --quick          # 3-minute smoke run
python eval/run_testbed.py                  # the matrix: 7 runs x 15 min, ~2 h of GPU time
python -m testbed.run --policy sjf --users 6 --slots 3 --duration 900 --name sjf_u6
python -m testbed.report --all              # dashboards + results/testbed_runs.csv

# E12: real notebook rhythm (JuNE) and the Paperweight prefetch gate, 4 arms per seed
python eval/run_testbed.py --matrix june --quick --users 16          # 3-minute pilot
python eval/run_testbed.py --matrix june --users 16 --seeds 0,1 --duration 660 --warmup 60
python eval/run_testbed.py --matrix june --collect                   # table + paired comparisons
python eval/e9_validate.py --prefix june_ --rescale                  # simulator vs these runs
python eval/run_testbed.py --matrix june --dry-run --duration 60 --warmup 10   # plumbing check, no GPU
python eval/e9_validate.py                  # simulator vs testbed -> results/e9_validation.csv
python -m pytest -q testbed/test_realtime.py   # the real-time engine with a fake pool (no GPU)
```

Each run writes `results/raw/testbed/<name>/`:

* `config.json`
* `events.jsonl` — one row per request, the simulator's format, plus the measured and isolated runtimes
* `timeseries.jsonl` — 1 s engine samples merged with NVML
* `nvml.jsonl` — 4 Hz GPU utilization and memory
* `summary.json` — `looseleaf_sim.metrics.summarize`
* `dashboard.png`

## Limitations

* One host, one GPU. Slots time-share it, and on this GPU and driver (WDDM)
  two or more time-sharing processes reach only ~74% of one process's
  throughput (calibration, `gpu_share`). A multi-GPU pool would give each
  slot its own device. The simulator models the shared case with processor
  sharing and the measured curve.
* Cross-host restore and the zygote fork cannot be exercised here. Fork +
  CUDA init and import-cache misses are emulated with measured delays.
* Windows has no `fork`. Slot workers are long-lived processes, and a "spawn"
  reuses one, so the CUDA context is never actually recreated.
