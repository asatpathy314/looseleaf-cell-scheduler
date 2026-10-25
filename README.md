# LooseLeaf

LooseLeaf is a serverless runtime for interactive GPU notebooks.
Notebook cells execute on a shared pool of GPU and CPU workers rather
than on a dedicated per-user kernel. A GPU is occupied only while a
cell is running. Session state is kept in a host-wide checkpoint
store, and each cell restores only the variables that it references.
A session can therefore release its GPU between cells and resume later
with low latency.

The browser runs a static JupyterLite site and executes no user code.
A lightweight analyzer observes edits and warms workers before the
user runs a cell.

## Deploying

Requirements per host: Linux ≥ 5.14, docker, conda, `jq`; GPU hosts
additionally need the NVIDIA driver + container toolkit and a
hugetlbfs mount (default `/mnt/hugepages`).

All commands run from `backend/`:

```bash
# 0. Once per cluster: generate the two config files
#    (config/cluster.json = topology, config/host.json = this host's
#    GPUs/ports/hugepage pool; edit to match your hardware).
bash scripts/bringup/ensure_cluster_config.sh

# 1. Once per host: conda env + native extensions.
bash scripts/bringup/setup_host_env.sh
conda activate looseleaf31012

# 2. Once per GPU/CPU host: worker images + the package pool.
bash scripts/bringup/build_images.sh
bash scripts/bringup/build_package_pool.sh

# 3. Server host, once (and after frontend changes): build the site.
cd .. && make lite && cd backend

# 4. Every (re)start: role-driven bringup. Starts Redis/Ray/server/
#    frontend or zygote/agents per this host's roles, then runs a
#    verification gate — a non-zero exit means the host is not usable.
bash scripts/bringup/start_host.sh
```

Then open `http://<server-host>:8997`, create a notebook, and pick the
**Python (LooseLeaf GPU)** kernel.

Useful afterwards:

```bash
bash scripts/bringup/verify_host.sh        # re-run the health gate
bash scripts/recovery_drills.sh leases     # failure-recovery drills
bash scripts/bringup/start_host.sh --stop  # teardown (wipes session state)
```

Configuration lives in the two JSON files; a handful of optional
`LOOSELEAF_*` environment knobs (session idle timeout, CORS origins,
log verbosity, placement policy) have sensible defaults.

## Repository layout

| Path | What |
|---|---|
| `backend/` | The runtime: dispatcher, placement, GPU/CPU pools, zygote fork trees, checkpoint store, bringup scripts |
| `analysis/` | Self-contained notebook dependency analyzer (`looseleaf-dag`) |
| `server/` | HTTP/SSE proxy between the static site and the backend |
| `frontend/` | JupyterLite kernel adapter + analysis extension, site build |
| `supplementary/` | Technical appendix accompanying the paper |

## Appendix

The appendix (`supplementary/appendix.pdf`) gives the per-cell worker
acquisition algorithm and the derivation of the residency bound
referenced in Section 3.4 of the paper.

## License

Apache-2.0 (see `LICENSE`). Portions derived from
[marimo](https://github.com/marimo-team/marimo) — see `NOTICE`.
