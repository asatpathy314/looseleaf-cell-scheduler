#!/usr/bin/env bash
# One-shot bootstrap of the minimal host-level Python env required to
# run looseleaf-serverless on a new machine. Creates (or reuses) a
# ``looseleaf31012`` conda env with Python 3.10.12 pinned to match the
# docker images, installs the minimum packages that the host-level
# processes need — Ray raylet, ArenaOwnerActor, HostAgent, and
# optionally looseleaf-server — and then editable-installs this
# repository into it.
#
# Host env = the backend package (pyproject.toml is the version truth)
# plus a couple of eval-harness tools — no transformers / accelerate /
# vllm / etc. Rationale for torch being a host-level dep at all:
#
#   - The host runs the server dispatcher
#     (``looseleaf_backend.dispatcher``). That dispatcher
#     unconditionally imports ``looseleaf_backend.checkpoint``
#     when planning cross-host arena pool prefetch (Phase 4
#     ``_compute_cross_host_pool_regions``), and ``checkpoint.py``
#     does a top-level ``import torch``. Without torch on the host,
#     every GPU prefetch logs ``pool-pull kickoff: closure compute
#     failed sid=... err=No module named 'torch'`` and the prefetch
#     path falls back to a no-op — single-host clusters work but
#     multi-host strict-mode cold-start measurements miss the
#     prefetch window.
#   - Version pinned to ``2.8.0`` to match the package pool
#     (``2.8.0+cu128``) and both Dockerfiles. Default PyPI for
#     ``torch==2.8.0`` is the cu128 wheel (same as pool), so a plain
#     pin keeps the host wheel ABI-identical to the workers —
#     cross-process cloudpickle of tensors / state dicts won't see
#     ABI drift. The host doesn't actually use CUDA at runtime
#     (dispatcher only inspects shape/dtype/layout), but the cu128
#     wheel is what aligns ABI; CPU wheel would be ~800MB lighter
#     but introduces a build-tag mismatch we don't need.
#
# Cell payloads (transformers / vllm / ...) still live exclusively in
# the docker images + package pool. The host never runs user cell code.
#
# Usage:
#   cd /path/to/backend
#   bash scripts/bringup/setup_host_env.sh
#
# After this script completes, activate the env and bring up the host
# — a single role-aware script reads cluster.json and starts the right
# services:
#   conda activate looseleaf31012
#   bash scripts/bringup/start_host.sh
#
# Env overrides:
#   LOOSELEAF_HOST_ENV_NAME   conda env name (default: looseleaf31012)
#   LOOSELEAF_HOST_PYTHON     Python version pin (default: 3.10.12 — must
#                          match the Dockerfiles to avoid cross-process
#                          pickle incompatibilities)
#   LOOSELEAF_HOST_SKIP_EDITABLE   set to 1 to skip ``pip install -e .``
#                              (useful when the repo lives elsewhere)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"

ENV_NAME="${LOOSELEAF_HOST_ENV_NAME:-looseleaf31012}"
PY_VERSION="${LOOSELEAF_HOST_PYTHON:-3.10.12}"
SKIP_EDITABLE="${LOOSELEAF_HOST_SKIP_EDITABLE:-0}"

if ! command -v conda >/dev/null 2>&1; then
    echo "ERROR: conda not found in PATH. Install miniforge/miniconda first." >&2
    exit 1
fi

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"

echo "[1/5] Conda env: $ENV_NAME (Python $PY_VERSION)"
if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    echo "  env exists — reusing (rerun is idempotent)"
else
    conda create -n "$ENV_NAME" "python=$PY_VERSION" -y
fi

conda activate "$ENV_NAME"

# Sanity check: enforce Python version match so we don't silently let a
# pre-existing same-named env with a different Python leak into
# cross-host pickle paths.
ACTUAL_PY="$(python -c 'import sys; print(".".join(map(str, sys.version_info[:3])))')"
if [ "$ACTUAL_PY" != "$PY_VERSION" ]; then
    echo "ERROR: $ENV_NAME Python is $ACTUAL_PY, expected $PY_VERSION" >&2
    echo "  Delete it with: conda env remove -n $ENV_NAME" >&2
    exit 1
fi

echo "[2/5] Installing minimum host-level packages"
# Backend runtime deps (ray/torch/numpy/fastapi/...) come from
# pyproject.toml via the ``pip install -e .[dev]`` below — that file is
# the single source of truth for versions; do NOT re-pin them here.
# This layer installs only what the pyproject does not declare:
#
# - playwright: microbenchmark/run_browser_bench.py (and eval-driver
#   scripts) import it for headless chromium control.
# - scipy: eval bench typing model uses scipy.stats.skewnorm for the
#   CHI18 skew-normal typing-time sampler (Dhakal et al. 2018); written
#   to every bench CSV, so unconditionally required on eval hosts.
python -m pip install --upgrade pip
python -m pip install \
    playwright \
    scipy

# Playwright ships a Python package + needs a chromium binary downloaded
# separately to ~/.cache/ms-playwright (~150 MB). On EBS root it persists
# across EC2 stop/start — only downloads once per fresh host.
if ! [ -d "$HOME/.cache/ms-playwright" ] || \
   [ -z "$(find "$HOME/.cache/ms-playwright" -maxdepth 2 -name 'chrome-linux' -print -quit 2>/dev/null)" ]; then
    echo "  Downloading chromium for playwright (~150 MB, one-time)"
    python -m playwright install chromium
else
    echo "  chromium already in ~/.cache/ms-playwright — skip"
fi

# chromium-headless-shell links against GTK/X11 runtime libs (libatk-1.0,
# libcups, libxkbcommon, libgbm, libasound, libatspi, …) which the AWS
# DLAMI Ubuntu 24.04 base image does NOT pre-install. Without these,
# playwright's BrowserType.launch_persistent_context() raises
# TargetClosedError with `error while loading shared libraries: <lib>`
# and the bench driver exits before opening a single chromium tab.
# `playwright install-deps chromium` shells out to `sudo apt-get install`
# with the canonical package list playwright maintains; idempotent — apt
# is a no-op when packages are already present. Requires passwordless
# sudo (EC2 ubuntu user has this by default).
chromium_bin=$(find "$HOME/.cache/ms-playwright" -maxdepth 4 \
    -name 'chrome-headless-shell' -print -quit 2>/dev/null || true)
if [ -n "$chromium_bin" ] && ldd "$chromium_bin" 2>/dev/null | grep -q "not found"; then
    echo "  Installing chromium system libs via 'playwright install-deps chromium' (sudo)"
    # Non-fatal: chromium is eval-harness tooling, not a bringup
    # dependency — a missing password / offline apt must not kill host
    # provisioning. (sudo -n fails fast instead of prompting when the
    # script runs non-interactively.)
    if ! sudo -n "$(which python)" -m playwright install-deps chromium 2>/dev/null && \
       ! sudo "$(which python)" -m playwright install-deps chromium; then
        echo "  WARNING: install-deps failed (no sudo?). Browser benches will" >&2
        echo "  not run until you do: sudo python -m playwright install-deps chromium" >&2
    fi
else
    echo "  chromium system libs already resolved — skip install-deps"
fi

if [ "$SKIP_EDITABLE" != "1" ]; then
    # [dev] extra pulls pytest/fakeredis/transformers so the full backend
    # test suite runs on this host (without fakeredis ~200 tests silently
    # skip). Runtime deps (ray/torch/numpy/...) come from pyproject too —
    # this is the step that installs them.
    echo "[3/5] Editable-installing looseleaf-backend from $PROJECT_ROOT"
    python -m pip install -e "${PROJECT_ROOT}[dev]"
else
    echo "[3/5] Skipping editable install (LOOSELEAF_HOST_SKIP_EDITABLE=1)"
    echo "  NOTE: backend runtime deps (ray/torch/...) come from pyproject;"
    echo "  install the package from its real location before starting services."
fi

# libdlmalloc.so backs the arena pool's mspace allocator
# (ARENA_POOL_DESIGN.md). The .so is gitignored (``*.so``) so it has to
# be built from the vendored ``malloc.c`` on every fresh checkout.
# ``_dlmalloc.py`` will also lazy-build on first import if this step is
# skipped, but doing it eagerly here keeps the first ArenaOwnerActor
# boot off the build path. The `verify` target uses `nm -D` to confirm
# the required mspace_* symbols got exported — catches CFLAGS regressions
# at setup time instead of at runtime ctypes.CDLL.
echo "[4/5] Building + verifying libdlmalloc.so"
_DLMALLOC_DIR="$PROJECT_ROOT/looseleaf_backend/arena_pool/_lib"
_DLMALLOC_C="$_DLMALLOC_DIR/malloc.c"
_DLMALLOC_SO="$_DLMALLOC_DIR/libdlmalloc.so"
# Rebuild if .c is newer than .so (handles edits to malloc.c after first run).
if [ ! -f "$_DLMALLOC_SO" ] || [ "$_DLMALLOC_C" -nt "$_DLMALLOC_SO" ]; then
    if command -v make >/dev/null 2>&1 && command -v gcc >/dev/null 2>&1; then
        make -C "$_DLMALLOC_DIR" libdlmalloc.so verify
        echo "  built + verified: $_DLMALLOC_SO"
    else
        echo "  WARNING: make/gcc not found — leaving lazy build to runtime" >&2
    fi
else
    echo "  reusing: $_DLMALLOC_SO (.c not newer than .so)"
fi

# _memo_ext_impl.so is the C extension backing the semantic pickler
# (Projection / FastPersistentId). It is a HARD requirement — there is
# no pure-Python fallback (docs/design/08 §9). _memo_ext.py auto-compiles
# on first import (flock + atomic rename, concurrency-safe), but building
# eagerly here keeps the first /run off the build path. Importing the
# module builds the .so if missing/stale and loads it.
echo "[5/5] Building + verifying _memo_ext_impl.so"
_MEMO_EXT_DIR="$PROJECT_ROOT/looseleaf_backend"
_MEMO_EXT_C="$_MEMO_EXT_DIR/_memo_ext_impl.c"
_MEMO_EXT_SO="$_MEMO_EXT_DIR/_memo_ext_impl.so"
if [ ! -f "$_MEMO_EXT_SO" ] || [ "$_MEMO_EXT_C" -nt "$_MEMO_EXT_SO" ]; then
    if ! command -v gcc >/dev/null 2>&1; then
        echo "  WARNING: gcc not found — leaving lazy build to runtime" >&2
    fi
fi
# Always run a load check — even if .so existed, an ABI mismatch with the
# active conda Python (3.10.12) would surface here, not silently at the
# first /run.
#
# bash heredoc gotcha: don't combine `<<PYEOF || { ... }` on one line; the
# `{` gets swallowed into the heredoc body. Use `if ! cmd <<PYEOF ... PYEOF;
# then ...; fi` instead — heredoc terminates cleanly before the `then`.
if [ "$SKIP_EDITABLE" = "1" ]; then
    echo "  (LOOSELEAF_HOST_SKIP_EDITABLE=1 — skipping load check; run it after"
    echo "   installing the package: python -m looseleaf_backend._memo_ext)"
elif ! python - <<'PYEOF'
import sys
# Force a fresh import so we test the build that may have just been triggered.
sys.modules.pop("looseleaf_backend._memo_ext", None)
import looseleaf_backend._memo_ext as m
from looseleaf_backend._memo_ext_impl import FastPersistentId, Projection  # noqa: F401
print(f"  built + verified: {m._SO_PATH}")
PYEOF
then
    echo "  ERROR: _memo_ext_impl.so failed to compile or load." >&2
    echo "  The C extension is required (no Python fallback) — every save" >&2
    echo "  on this host would fail. Check gcc + Python headers." >&2
    exit 1
fi

echo
echo "Host env ready."
echo "  python:   $(python --version)"
echo "  ray:      $(python -c 'import ray; print(ray.__version__)' 2>/dev/null || echo 'not installed (SKIP_EDITABLE?)')"
echo "  backend:  $(python -c 'import looseleaf_backend; print("editable install OK")' 2>/dev/null || echo 'not installed (SKIP_EDITABLE?)')"
echo
echo "Activate with:  conda activate $ENV_NAME"
