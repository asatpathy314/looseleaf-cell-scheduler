#!/usr/bin/env bash
# Build the LooseLeaf worker images with standardized names + tags.
#
#   looseleaf-zygote      docker/Dockerfile.zygote      (GPU worker fork parent)
#   looseleaf-cpu-worker  docker/Dockerfile.cpu-worker  (on-demand CPU worker)
#
# Each image is tagged twice per build:
#   :<git-tag>   traceability — g<shortsha>, plus "-dirty" if the tree
#                has uncommitted changes (override with IMAGE_TAG=...)
#   :latest      what start_zygote.sh / the HostAgent run by default
#                (ZYGOTE_IMAGE / LOOSELEAF_CPU_IMAGE env override at run
#                time). :latest only moves when the build succeeds, so a
#                failed build never breaks the running default.
#
# Usage (from anywhere):
#   bash scripts/bringup/build_images.sh            # both images
#   bash scripts/bringup/build_images.sh zygote     # one image
#   bash scripts/bringup/build_images.sh cpu-worker
#   IMAGE_TAG=v0.2 bash scripts/bringup/build_images.sh
#
# Version policy: backend dependency versions come from pyproject.toml
# (single source of truth); the Dockerfiles' explicit pins exist only
# for layer caching and must match it. Nothing here is configurable —
# deployment-specific values are injected at `docker run` time by the
# bringup scripts.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
cd "$PROJECT_ROOT"

_sha="$(git rev-parse --short HEAD 2>/dev/null || echo dev)"
_dirty=""
if [ -n "$(git status --porcelain 2>/dev/null | grep -v '^??' || true)" ]; then
    _dirty="-dirty"
fi
TAG="${IMAGE_TAG:-g${_sha}${_dirty}}"

TARGET="${1:-all}"
case "$TARGET" in
    all|zygote|cpu-worker) ;;
    *)
        echo "usage: $0 [all|zygote|cpu-worker]" >&2
        exit 2
        ;;
esac

build_one() {
    local name="$1" dockerfile="$2"
    echo "=== Building looseleaf-${name}:${TAG} (+ :latest) ==="
    docker build \
        -f "docker/${dockerfile}" \
        -t "looseleaf-${name}:${TAG}" \
        -t "looseleaf-${name}:latest" \
        .
    echo "=== looseleaf-${name}:${TAG} done ==="
}

if [ "$TARGET" = "all" ] || [ "$TARGET" = "cpu-worker" ]; then
    build_one "cpu-worker" "Dockerfile.cpu-worker"
fi
if [ "$TARGET" = "all" ] || [ "$TARGET" = "zygote" ]; then
    build_one "zygote" "Dockerfile.zygote"
fi

echo
echo "Images:"
docker images --format '{{.Repository}}:{{.Tag}}  {{.Size}}  {{.CreatedSince}}' \
    | grep -E '^looseleaf-(zygote|cpu-worker):' | sed 's/^/  /' | head -8
