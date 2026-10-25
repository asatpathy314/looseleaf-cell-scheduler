#!/usr/bin/env python3
"""Post-build config injection + wheel cache-busting for the lite site.

Two jobs, run after ``jupyter lite build`` (idempotent):

1. **Wheel cache-busting (Batch 0.5).** Browsers and the JupyterLite
   service worker cache by URL; a rebuilt ``looseleaf_dag`` wheel under
   the same filename kept serving stale code until the operator did the
   DevTools clear-site-data dance. Each wheel in ``files/wheels`` is
   moved into a content-hash subdirectory (``files/wheels/g<sha10>/``)
   — the wheel FILENAME stays untouched (micropip parses name/version
   from it; renaming risks metadata mismatch), but the URL changes with
   the content, so caches can never serve a stale copy. The
   ``looseleafWheels`` config value is DERIVED from what's on disk —
   no more hand-edited version strings in jupyter-lite.json.

2. **Config re-injection.** jupyterlite >=0.8 validates
   jupyter-config-data against its schema and drops unknown keys, so
   ``looseleafServerUrl`` / ``looseleafPyodideUrl`` /
   ``looseleafWheels`` from the source ``jupyter-lite.json`` never
   reach ``PageConfig.getOption`` at runtime. This copies them into
   every built ``jupyter-lite.json`` under ``_output``.
"""
import hashlib
import json
import pathlib
import re
import shutil
import sys

HERE = pathlib.Path(__file__).parent
SRC_WHEELS = HERE / "files" / "wheels"
OUT = HERE / "_output"
OUT_WHEELS = OUT / "files" / "wheels"

_HASH_DIR = re.compile(r"^g[0-9a-f]{10}$")


def _dist_of(wheel: pathlib.Path) -> str:
    """Distribution name = first dash-separated segment."""
    return wheel.name.split("-", 1)[0]


def _sha10(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:10]


def canonicalize_wheels() -> list[str]:
    """Move every wheel into its content-hash dir; drop stale copies.

    Returns the derived URL list (``/files/wheels/g<hash>/<name>``),
    one per distribution.
    """
    if not SRC_WHEELS.is_dir():
        return []

    # Inventory: plain top-level wheels (fresh from ``pip wheel``) win
    # over already-hashed copies of the same distribution.
    plain = {_dist_of(w): w for w in sorted(SRC_WHEELS.glob("*.whl"))}
    hashed: dict[str, pathlib.Path] = {}
    for d in sorted(SRC_WHEELS.iterdir()):
        if d.is_dir() and _HASH_DIR.match(d.name):
            for w in sorted(d.glob("*.whl")):
                hashed.setdefault(_dist_of(w), w)

    urls: list[str] = []
    for dist in sorted(set(plain) | set(hashed)):
        src = plain.get(dist) or hashed[dist]
        digest = _sha10(src)
        target_dir = SRC_WHEELS / f"g{digest}"
        target = target_dir / src.name
        if src != target:
            target_dir.mkdir(exist_ok=True)
            shutil.copy2(src, target)
        # Drop every other copy of this distribution (the plain file and
        # stale hash dirs) so the tree holds exactly one truth per dist.
        for w in list(SRC_WHEELS.glob("*.whl")) + [
            w
            for d in SRC_WHEELS.iterdir()
            if d.is_dir() and _HASH_DIR.match(d.name) and d != target_dir
            for w in d.glob("*.whl")
        ]:
            if _dist_of(w) == dist and w != target:
                w.unlink()
        for d in SRC_WHEELS.iterdir():
            if d.is_dir() and _HASH_DIR.match(d.name) and not any(d.iterdir()):
                d.rmdir()

        # Mirror into the built site (lite build may have copied the
        # pre-canonical layout, or the wheel changed after the build).
        if OUT_WHEELS.parent.is_dir():
            OUT_WHEELS.mkdir(parents=True, exist_ok=True)
            for w in OUT_WHEELS.rglob("*.whl"):
                if _dist_of(w) == dist:
                    w.unlink()
            for d in OUT_WHEELS.iterdir():
                if d.is_dir() and _HASH_DIR.match(d.name) and not any(d.iterdir()):
                    d.rmdir()
            out_target = OUT_WHEELS / f"g{digest}" / src.name
            out_target.parent.mkdir(exist_ok=True)
            shutil.copy2(target, out_target)

        urls.append(f"/files/wheels/g{digest}/{src.name}")
    return urls


def main() -> int:
    src_cfg_path = HERE / "jupyter-lite.json"
    src = json.loads(src_cfg_path.read_text())
    keys = {
        k: v
        for k, v in src.get("jupyter-config-data", {}).items()
        if k.startswith("looseleaf")
    }

    wheel_urls = canonicalize_wheels()
    if wheel_urls:
        derived = ",".join(wheel_urls)
        keys["looseleafWheels"] = derived
        # Keep the source config truthful too (single source of drift
        # was the hand-edited version string).
        if src.get("jupyter-config-data", {}).get("looseleafWheels") != derived:
            src["jupyter-config-data"]["looseleafWheels"] = derived
            src_cfg_path.write_text(json.dumps(src, indent=2) + "\n")
            print(f"inject_config: wheels canonicalized → {derived}")

    if not keys:
        print("inject_config: no looseleaf* keys in source; nothing to do")
        return 0

    targets = list(OUT.rglob("jupyter-lite.json"))
    if not targets:
        print(f"inject_config: no jupyter-lite.json under {OUT}", file=sys.stderr)
        return 1
    for t in targets:
        data = json.loads(t.read_text())
        cfg = data.setdefault("jupyter-config-data", {})
        cfg.update(keys)
        t.write_text(json.dumps(data, indent=2))
        print(f"inject_config: {t.relative_to(OUT.parent)} ← {list(keys)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
