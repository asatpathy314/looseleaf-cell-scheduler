#!/usr/bin/env bash
# Build / extend the host's package pool — the live-additive package
# library mounted read-only into every worker (ahead of the image on
# sys.path; see package_layer.py).
#
# The install runs INSIDE the worker image (a throwaway container with
# the pool directory bind-mounted), so wheels and source builds match
# the runtime environment by construction — same Python, same glibc,
# and for CUDA-extension packages the image's exact torch+CUDA ABI.
# The image itself is not modified.
#
# Usage:
#   bash scripts/bringup/build_package_pool.sh                  # config/requirements_pool.txt
#   bash scripts/bringup/build_package_pool.sh my_reqs.txt
#   bash scripts/bringup/build_package_pool.sh --add "seaborn==0.13"
#   bash scripts/bringup/build_package_pool.sh --rebuild        # wipe + reinstall
#
# Semantics:
#   default / --add   ADDITIVE. Live-safe: new package dirs appear in
#                     running containers via the bind mount and become
#                     importable on the user's next cell; the zygote
#                     tree warms them automatically via import feedback.
#                     REFUSES to change the version of a package already
#                     in the pool (running workers hold old modules in
#                     memory — an in-place upgrade neither takes effect
#                     nor stays atomic). Use --rebuild for that.
#   --rebuild         Wipe site-packages and reinstall the full
#                     requirements file. Follow with a rolling zygote
#                     restart (start_zygote.sh --stop && start_zygote.sh)
#                     on every GPU host.
#
# ABI guard: torch family / numpy / ray / nvidia-* / triton never enter
# the pool — the images provide them, and a pool copy would shadow the
# image cluster-wide. Resolution is constrained to the image's exact
# ``pip freeze`` (so any dependency that DOES land in the pool matches
# the image version), the resolved set is filtered against the deny
# list BEFORE download (two-phase: --dry-run --report, then --no-deps
# installs), and a final strip pass is kept as belt-and-braces.
#
# Env:
#   LOOSELEAF_PACKAGE_POOL_HOST_PATH   pool dir (default ~/.cache/looseleaf/package-pool)
#   POOL_BUILD_IMAGE                   builder image (default looseleaf-zygote:latest;
#                                      set looseleaf-cpu-worker:latest on CPU-only hosts)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"

POOL="${LOOSELEAF_PACKAGE_POOL_HOST_PATH:-$HOME/.cache/looseleaf/package-pool}"
IMAGE="${POOL_BUILD_IMAGE:-looseleaf-zygote:latest}"
REQS="$PROJECT_ROOT/config/requirements_pool.txt"

MODE="install"
ADD_SPECS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --add)     MODE="add"; shift; ADD_SPECS+=("$1") ;;
        --rebuild) MODE="rebuild" ;;
        -*)        echo "usage: $0 [reqs.txt] [--add SPEC]... [--rebuild]" >&2; exit 2 ;;
        *)         REQS="$1" ;;
    esac
    shift
done

if [ "$MODE" != "add" ] && [ ! -f "$REQS" ]; then
    echo "ERROR: requirements file not found: $REQS" >&2
    echo "  Seed it from scripts/bringup/templates/requirements_pool.template.txt" >&2
    exit 1
fi
if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    echo "ERROR: builder image $IMAGE not found — build it first:" >&2
    echo "  bash scripts/bringup/build_images.sh" >&2
    exit 1
fi

SITE="$POOL/site-packages"
mkdir -p "$SITE"

# ---- constraints = the image's exact environment (pip freeze) ----------
# Every dependency pip resolves INTO the pool is pinned to the version
# the image already carries, so a pool copy can never shadow an image
# package at a different version (the ABI base is stripped afterwards
# regardless). This inherits pyproject.toml's pins transitively — the
# image was built from them.
CONSTRAINTS="$(mktemp)"
trap 'rm -f "$CONSTRAINTS"' EXIT
# Local version tags (+cu128) don't exist on PyPI — strip them; the
# deny filter keeps those packages out of the pool anyway.
# grep keeps only ``name==version`` lines (the nvidia base image
# prints a license banner on stdout that must not leak into the file).
docker run --rm "$IMAGE" pip freeze 2>/dev/null \
    | grep -E '^[A-Za-z0-9._-]+==' | grep -v '^looseleaf' \
    | sed 's/+[A-Za-z0-9._]*$//' > "$CONSTRAINTS"
echo "Constraints: $(wc -l < "$CONSTRAINTS") pins from $IMAGE (pip freeze)"

if [ "$MODE" = "rebuild" ]; then
    echo "Rebuilding pool: wiping $SITE"
    rm -rf "$SITE"; mkdir -p "$SITE"
fi

# ---- two-phase install inside the image -------------------------------
# Phase 1: resolve only (--dry-run --report) under the image constraints.
# Phase 2: filter the resolved set against the ABI deny list, drop
# anything already in the pool at the same version, then install the
# survivors pinned + --no-deps. The ABI base is never even downloaded.
cp "$CONSTRAINTS" "$POOL/.constraints.txt"
if [ "$MODE" = "add" ]; then
    printf '%s\n' "${ADD_SPECS[@]}" > "$POOL/.requirements.txt"
else
    cp "$REQS" "$POOL/.requirements.txt"
fi
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -v "$POOL:/pool" "$IMAGE" \
    pip install --dry-run --quiet --report /pool/.resolve.json \
        -c /pool/.constraints.txt -r /pool/.requirements.txt

if ! python3 - "$POOL" > "$POOL/.install_specs.txt" <<'PYEOF'
import json, os, re, sys
pool = sys.argv[1]
site = os.path.join(pool, "site-packages")
DENY_EXACT = {
    "torch", "torchvision", "torchaudio", "torchgen", "functorch",
    "triton", "numpy", "ray",
}
def norm(n): return n.lower().replace("_", "-")
installed = {}
if os.path.isdir(site):
    for d in os.listdir(site):
        m = re.fullmatch(r"([A-Za-z0-9_.]+)-([^-]+)\.dist-info", d)
        if m:
            installed[norm(m.group(1))] = m.group(2)
report = json.load(open(os.path.join(pool, ".resolve.json")))
n_deny = n_have = 0
conflicts = []
for item in report.get("install", []):
    meta = item["metadata"]
    name, version = norm(meta["name"]), meta["version"]
    if name in DENY_EXACT or name.startswith("nvidia-"):
        n_deny += 1
        continue
    if installed.get(name) == version:
        n_have += 1
        continue
    if name in installed:
        # RESOLVED version differs from what the pool holds. Refuse:
        # an in-place upgrade neither takes effect in running workers
        # nor stays atomic, and pip --target leaves stale dist-infos.
        conflicts.append(f"{name}: pool has {installed[name]}, resolved {version}")
        continue
    print(f"{meta['name']}=={version}")
if conflicts:
    print("CONFLICTS", file=sys.stderr)
    for c in conflicts:
        print(f"  {c}", file=sys.stderr)
    sys.exit(3)
print(f"resolved: denied={n_deny} already_present={n_have}", file=sys.stderr)
PYEOF
then
    echo "ERROR: additive install would CHANGE existing pool package versions" >&2
    echo "  (see CONFLICTS above). In-place upgrades neither take effect in" >&2
    echo "  running workers nor stay atomic. Use --rebuild + a rolling zygote" >&2
    echo "  restart." >&2
    exit 1
fi

if [ -s "$POOL/.install_specs.txt" ]; then
    echo "Installing $(wc -l < "$POOL/.install_specs.txt") package(s) (ABI base excluded pre-download):"
    sed 's/^/  /' "$POOL/.install_specs.txt"
    docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp \
        -v "$POOL:/pool" "$IMAGE" \
        pip install --no-cache-dir --no-deps --target=/pool/site-packages \
            -r /pool/.install_specs.txt
else
    echo "Nothing to install (all resolved packages denied or already present)."
fi
cp "$POOL/.requirements.txt" "$POOL/.requested.txt"
rm -f "$POOL/.resolve.json" "$POOL/.install_specs.txt" "$POOL/.requirements.txt" "$POOL/.constraints.txt"

# ---- strip the ABI base pip may have pulled in as dependencies --------
echo "Stripping ABI-base packages (provided by the images):"
_stripped=0
for pat in torch torchvision torchaudio torchgen numpy ray triton functorch; do
    for d in "$SITE/$pat" "$SITE/$pat"-*.dist-info "$SITE/${pat}"*.libs; do
        if [ -e "$d" ]; then rm -rf "$d"; echo "  removed $(basename "$d")"; _stripped=1; fi
    done
done
for d in "$SITE"/nvidia "$SITE"/nvidia_*.dist-info "$SITE"/nvidia-*.dist-info; do
    if [ -e "$d" ]; then rm -rf "$d"; echo "  removed $(basename "$d")"; _stripped=1; fi
done
[ "$_stripped" -eq 0 ] && echo "  (none present)"

# ---- purge shadows: any pool dist the IMAGE already provides ----------
# The pool precedes the image on sys.path, so a pool copy of an
# image-provided package silently overrides it — at whatever version
# happens to be lying around (this is how a leftover transformers 5.x
# shadowed the image's pinned 4.55 and silently downgraded Qwen to the
# slow pure-Python tokenizer: ~600ms re-pickle per cell instead of
# ~70ms). Constraints only pin what pip installs TODAY; this pass also
# evicts legacy content. RECORD-based, so shared top-level names are
# removed file-precisely.
echo "Purging pool dists shadowed by the image:"
python3 - "$SITE" "$CONSTRAINTS" <<'PYEOF'
import os, re, shutil, sys
site, constraints = sys.argv[1], sys.argv[2]
img = set()
for line in open(constraints):
    m = re.match(r"([A-Za-z0-9._-]+)==", line.strip())
    if m:
        img.add(m.group(1).lower().replace("_", "-"))
n_d = n_f = 0
for d in sorted(os.listdir(site)):
    m = re.fullmatch(r"([A-Za-z0-9_.]+)-([^-]+)\.dist-info", d)
    if not m or m.group(1).lower().replace("_", "-") not in img:
        continue
    di = os.path.join(site, d)
    rec = os.path.join(di, "RECORD")
    if os.path.exists(rec):
        for line in open(rec):
            rel = line.split(",")[0]
            if rel.startswith("..") or os.path.isabs(rel):
                continue
            pth = os.path.normpath(os.path.join(site, rel))
            if pth.startswith(site) and (os.path.isfile(pth) or os.path.islink(pth)):
                os.remove(pth); n_f += 1
    shutil.rmtree(di, ignore_errors=True)
    print(f"  removed {d}")
    n_d += 1
for root, dirs, files in os.walk(site, topdown=False):
    for dd in dirs:
        try: os.rmdir(os.path.join(root, dd))
        except OSError: pass
print(f"  ({n_d} dist(s), {n_f} file(s))" if n_d else "  (none present)")
PYEOF

# ---- verify: import every explicitly requested dist with pool mounted --
echo "Verifying imports inside $IMAGE (pool mounted read-only):"
docker run --rm -i --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -v "$POOL:/pool:ro" "$IMAGE" \
    python3 - /pool/site-packages <<'PYEOF'
import os, re, sys
site = sys.argv[1]
sys.path.insert(0, site)
# Names explicitly requested this run — an import failure on these is
# fatal; failures elsewhere in the pool are warnings (e.g. GitPython
# needs a git binary the image may not carry).
requested = set()
req_file = os.path.join(os.path.dirname(site), ".requested.txt")
if os.path.exists(req_file):
    for l in open(req_file):
        l = l.split("#", 1)[0].strip()
        if l:
            requested.add(re.split(r"[=<>\[;]", l, 1)[0].strip().lower().replace("-", "_"))
fatal, warned, n_ok = [], [], 0
for d in sorted(os.listdir(site)):
    if not d.endswith(".dist-info"):
        continue
    dist = d.rsplit("-", 1)[0].lower()
    top = os.path.join(site, d, "top_level.txt")
    mods = []
    if os.path.exists(top):
        mods = [l.strip() for l in open(top) if l.strip() and not l.startswith("_")]
    for mod in mods:
        if "/" in mod or "\\" in mod:
            continue          # packaging quirk: paths in top_level.txt
        if not (os.path.isdir(os.path.join(site, mod))
                or os.path.exists(os.path.join(site, mod + ".py"))):
            continue          # namespace/plugin entries not present as code
        try:
            __import__(mod)
            n_ok += 1
        except Exception as exc:
            tgt = fatal if (dist in requested or mod.lower() in requested) else warned
            tgt.append((mod, f"{type(exc).__name__}: {exc}"))
print(f"  {n_ok} modules import OK")
for mod, err in warned:
    print(f"  WARN {mod}: {err}  (pre-existing pool content)", file=sys.stderr)
for mod, err in fatal:
    print(f"  FAIL {mod}: {err}", file=sys.stderr)
sys.exit(1 if fatal else 0)
PYEOF

rm -f "$POOL/.requested.txt"
echo
echo "Pool ready: $SITE ($(du -sh "$SITE" | cut -f1))"
[ "$MODE" = "rebuild" ] && echo "REMINDER: rolling-restart zygotes to drop old in-memory modules."
exit 0
