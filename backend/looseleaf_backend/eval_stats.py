# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""Evaluation statistics for serverless notebook system."""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

# Bloat collection (paper eval harness). Default off = zero overhead.
# When on: per-var serialized sizes (cloudpickle) for the bloat-rate
# comparison + the NotebookOS torch.save/load baseline + per-cell JSONL
# records. The old "latency" mode is gone — its timing numbers are a
# strict subset of the dlog [SAVE-PIPELINE]/[EXEC] breakdowns
# (09-config-contract 1.4). Orthogonal behavior knob:
# LOOSELEAF_EVAL_RELEASE_PER_CELL (dispatcher) forces per-cell cold
# starts; combine both for a full paper eval run.
EVAL_BLOAT = os.getenv("LOOSELEAF_EVAL_BLOAT", "").lower() in {
    "1", "true", "yes",
}

# Output file for eval stats (JSONL format, one JSON object per line)
# Default: /tmp/looseleaf_eval_stats.jsonl
# Can be customized via LOOSELEAF_EVAL_OUTPUT env var
EVAL_OUTPUT_FILE = os.getenv(
    "LOOSELEAF_EVAL_OUTPUT",
    "/tmp/looseleaf_eval_stats.jsonl"
)


@dataclass
class ImportStats:
    """Statistics for import operations."""
    packages: list[str] = field(default_factory=list)
    total_ms: float = 0.0
    per_package_ms: dict[str, float] = field(default_factory=dict)


@dataclass
class FetchStats:
    """Statistics for the semantic-unit restore (fetch) phase."""
    vars: list[str] = field(default_factory=list)
    total_ms: float = 0.0
    per_var_ms: dict[str, float] = field(default_factory=dict)
    # Only populated in bloat mode
    total_bytes: int = 0
    per_var_bytes: dict[str, int] = field(default_factory=dict)


@dataclass
class SaveStats:
    """Statistics for variable save (commit_defs) operations."""
    vars: list[str] = field(default_factory=list)
    total_ms: float = 0.0
    per_var_ms: dict[str, float] = field(default_factory=dict)
    # Only populated in bloat mode
    total_bytes: int = 0
    per_var_bytes: dict[str, int] = field(default_factory=dict)


@dataclass
class ForkStats:
    """Timing breakdown of zygote fork → worker ready."""
    total_ms: float = 0.0
    mount_ns_ms: float = 0.0       # unshare + bind mount
    cuda_init_ms: float = 0.0      # torch.cuda.init()
    seed_ms: float = 0.0           # random seed reset
    ray_reset_ms: float = 0.0      # clear parent Ray state
    import_worker_ms: float = 0.0  # import gpu_worker module
    create_app_ms: float = 0.0     # FastAPI app creation
    node_packages: int = 0         # packages in the zygote node used


@dataclass
class WarmupStats:
    """Statistics for warmup (speculation/prefetch) phase."""
    prepare_ms: float = 0.0
    import_ms: float = 0.0
    import_packages: list[str] = field(default_factory=list)
    fetch_ms: float = 0.0
    fetch_refs: list[str] = field(default_factory=list)


@dataclass
class CheckpointStats:
    """Statistics for GPU checkpoint save/restore operations."""
    save_ms: float = 0.0
    restore_ms: float = 0.0
    save_bytes: int = 0
    restore_bytes: int = 0
    dirty_sids_skipped: int = 0
    dirty_sids_written: int = 0
    selective_sids_skipped: int = 0
    selective_sids_loaded: int = 0


@dataclass
class BaselineStats:
    """NotebookOS baseline stats (torch.save/torch.load in bloat mode)."""
    torch_save_ms: float = 0.0
    torch_load_ms: float = 0.0
    torch_bytes: int = 0
    # "full" = torch.save(obj) worked; "state_dict" = fell back to state_dict()
    method: str = "full"


@dataclass
class CellEvalStats:
    """Complete evaluation statistics for a single cell execution."""
    cell_id: str = ""
    session_id: str = ""

    # Zygote fork timing breakdown (GPU worker, first cell only)
    fork_stats: Optional[ForkStats] = None

    # Container startup (CPU worker, first cell only)
    cold_start_ms: float = 0.0

    # Warmup (speculation/prefetch) statistics — recorded during warmup_container()
    warmup_stats: Optional[WarmupStats] = None

    # Import statistics
    import_stats: ImportStats = field(default_factory=ImportStats)
    # For bloat comparison: what if we imported everything?
    full_import_packages: list[str] = field(default_factory=list)

    # Fetch statistics (load refs from Ray)
    fetch_stats: FetchStats = field(default_factory=FetchStats)
    # For bloat comparison: what if we fetched everything?
    full_fetch_vars: list[str] = field(default_factory=list)

    # Execution statistics
    exec_ms: float = 0.0
    gpu_used: bool = False
    gpu_memory_allocated_bytes: int = 0

    # Save statistics (commit defs to Ray)
    save_stats: SaveStats = field(default_factory=SaveStats)
    # For bloat comparison: what if we saved everything?
    full_save_vars: list[str] = field(default_factory=list)

    # Checkpoint statistics (GPU arena checkpoint system)
    checkpoint_stats: Optional[CheckpointStats] = None

    # NotebookOS baseline (bloat mode only)
    baseline_stats: Optional[BaselineStats] = None

    # Total e2e time
    e2e_ms: float = 0.0

    # Speculation info (set by caller if available)
    speculation_hit: Optional[bool] = None
    speculation_latency_ms: Optional[float] = None

    # Bloat rates (computed)
    @property
    def fetch_var_bloat_rate(self) -> float:
        if not self.fetch_stats.vars:
            return 1.0
        return len(self.full_fetch_vars) / len(self.fetch_stats.vars)

    @property
    def fetch_bytes_bloat_rate(self) -> float:
        if not self.fetch_stats.total_bytes:
            return 1.0
        # Need full_fetch_bytes for accurate calculation
        return 1.0  # Placeholder

    @property
    def save_var_bloat_rate(self) -> float:
        if not self.save_stats.vars:
            return 1.0
        return len(self.full_save_vars) / len(self.save_stats.vars)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        warmup_dict: Optional[dict[str, Any]] = None
        if self.warmup_stats is not None:
            warmup_dict = {
                "prepare_ms": self.warmup_stats.prepare_ms,
                "import_ms": self.warmup_stats.import_ms,
                "import_packages": self.warmup_stats.import_packages,
                "fetch_ms": self.warmup_stats.fetch_ms,
                "fetch_refs": self.warmup_stats.fetch_refs,
            }
        fork_dict: Optional[dict[str, Any]] = None
        if self.fork_stats is not None:
            fork_dict = {
                "total_ms": self.fork_stats.total_ms,
                "mount_ns_ms": self.fork_stats.mount_ns_ms,
                "cuda_init_ms": self.fork_stats.cuda_init_ms,
                "seed_ms": self.fork_stats.seed_ms,
                "ray_reset_ms": self.fork_stats.ray_reset_ms,
                "import_worker_ms": self.fork_stats.import_worker_ms,
                "create_app_ms": self.fork_stats.create_app_ms,
                "node_packages": self.fork_stats.node_packages,
            }
        return {
            "cell_id": self.cell_id,
            "session_id": self.session_id,
            "fork": fork_dict,
            "cold_start_ms": self.cold_start_ms,
            "warmup": warmup_dict,
            "import": {
                "packages": self.import_stats.packages,
                "total_ms": self.import_stats.total_ms,
                "per_package_ms": self.import_stats.per_package_ms,
                "full_packages": self.full_import_packages,
            },
            "fetch": {
                "vars": self.fetch_stats.vars,
                "total_ms": self.fetch_stats.total_ms,
                "per_var_ms": self.fetch_stats.per_var_ms,
                "total_bytes": self.fetch_stats.total_bytes,
                "per_var_bytes": self.fetch_stats.per_var_bytes,
                "full_vars": self.full_fetch_vars,
                "var_bloat_rate": self.fetch_var_bloat_rate,
            },
            "exec": {
                "ms": self.exec_ms,
                "gpu_used": self.gpu_used,
                "gpu_memory_bytes": self.gpu_memory_allocated_bytes,
            },
            "save": {
                "vars": self.save_stats.vars,
                "total_ms": self.save_stats.total_ms,
                "per_var_ms": self.save_stats.per_var_ms,
                "total_bytes": self.save_stats.total_bytes,
                "per_var_bytes": self.save_stats.per_var_bytes,
                "full_vars": self.full_save_vars,
                "var_bloat_rate": self.save_var_bloat_rate,
            },
            "checkpoint": {
                "save_ms": self.checkpoint_stats.save_ms,
                "restore_ms": self.checkpoint_stats.restore_ms,
                "save_bytes": self.checkpoint_stats.save_bytes,
                "restore_bytes": self.checkpoint_stats.restore_bytes,
                "dirty_sids_skipped": self.checkpoint_stats.dirty_sids_skipped,
                "dirty_sids_written": self.checkpoint_stats.dirty_sids_written,
                "selective_sids_skipped": self.checkpoint_stats.selective_sids_skipped,
                "selective_sids_loaded": self.checkpoint_stats.selective_sids_loaded,
            } if self.checkpoint_stats is not None else None,
            "baseline": {
                "torch_save_ms": self.baseline_stats.torch_save_ms,
                "torch_load_ms": self.baseline_stats.torch_load_ms,
                "torch_bytes": self.baseline_stats.torch_bytes,
                # 18-A3: "full" torch.save vs the state_dict fallback —
                # analytically different baselines, must reach the JSONL.
                "method": self.baseline_stats.method,
            } if self.baseline_stats is not None else None,
            "e2e_ms": self.e2e_ms,
            "speculation_hit": self.speculation_hit,
            "speculation_latency_ms": self.speculation_latency_ms,
            "eval_bloat": EVAL_BLOAT,
        }


def get_object_size(obj: Any) -> int:
    """Get serialized size of an object using Ray's cloudpickle.

    Only call this in bloat mode as it has performance overhead.
    """
    if not EVAL_BLOAT:
        return 0

    try:
        from ray import cloudpickle
        return len(cloudpickle.dumps(obj))
    except Exception:
        import sys
        return sys.getsizeof(obj)


def check_gpu_usage() -> tuple[bool, int]:
    """Check if GPU was used and get memory allocated.

    Returns (gpu_used, memory_allocated_bytes)
    """
    try:
        import torch
        if torch.cuda.is_available():
            # Check if any memory is allocated
            allocated = torch.cuda.memory_allocated()
            return allocated > 0, allocated
    except Exception:
        pass
    return False, 0


class StatsCollector:
    """Collects evaluation statistics across cell executions."""

    def __init__(self, output_file: Optional[str] = None, worker_type: Optional[str] = None) -> None:
        self._stats: list[CellEvalStats] = []
        self._container_start_time: float = time.time()
        self._first_cell_executed: bool = False
        self._output_file = output_file or EVAL_OUTPUT_FILE
        self._worker_type = worker_type or self._detect_worker_type()
        self._container_name = os.getenv(
            "LOOSELEAF_GPU_CONTAINER_NAME",
            os.getenv("LOOSELEAF_CPU_CONTAINER_NAME", "unknown")
        )

    def _detect_worker_type(self) -> str:
        """Auto-detect worker type from environment or process."""
        # Check explicit env var first
        explicit = os.getenv("LOOSELEAF_WORKER_TYPE")
        if explicit:
            return explicit

        # Check container name patterns
        gpu_container = os.getenv("LOOSELEAF_GPU_CONTAINER_NAME", "")
        if gpu_container:
            return "gpu"

        cpu_container = os.getenv("LOOSELEAF_CPU_CONTAINER_NAME", "")
        if cpu_container:
            return "cpu"

        # Check process command line
        try:
            import sys
            cmdline = " ".join(sys.argv)
            if "gpu_worker" in cmdline:
                return "gpu"
            if "cpu_worker" in cmdline:
                return "cpu"
        except Exception:
            pass

        return "unknown"

    def new_cell_stats(self, cell_id: str, session_id: str) -> CellEvalStats:
        """Create new stats for a cell execution."""
        stats = CellEvalStats(cell_id=cell_id, session_id=session_id)

        # Record cold start for first cell
        if not self._first_cell_executed:
            stats.cold_start_ms = (time.time() - self._container_start_time) * 1000
            self._first_cell_executed = True

        return stats

    def record(self, stats: CellEvalStats) -> None:
        """Record completed cell stats and write to file."""
        self._stats.append(stats)

        # Write to file if eval mode is enabled
        if EVAL_BLOAT and self._output_file:
            self._write_to_file(stats)

    def _write_to_file(self, stats: CellEvalStats) -> None:
        """Append stats to output file in JSONL format with file locking."""
        try:
            import fcntl

            # Ensure directory exists
            output_path = Path(self._output_file)
            output_path.parent.mkdir(parents=True, exist_ok=True)

            # Add metadata to stats
            record = stats.to_dict()
            record["_meta"] = {
                "worker_type": self._worker_type,
                "container_name": self._container_name,
                "timestamp": time.time(),
                "timestamp_iso": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }

            # Prepare the line to write
            line = json.dumps(record) + "\n"

            # Append to file with exclusive lock to prevent conflicts
            # between CPU and GPU workers writing simultaneously
            with open(self._output_file, "a") as f:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX)  # Exclusive lock
                try:
                    f.write(line)
                    f.flush()  # Ensure data is written before releasing lock
                finally:
                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)  # Release lock

        except Exception as e:
            # Don't fail the execution if writing stats fails
            import sys
            print(f"[EVAL_STATS] Failed to write stats to {self._output_file}: {e}", file=sys.stderr)

    def get_all(self) -> list[dict[str, Any]]:
        """Get all recorded stats as dictionaries."""
        return [s.to_dict() for s in self._stats]

    def clear(self) -> None:
        """Clear all recorded stats."""
        self._stats.clear()


# Global stats collector
_COLLECTOR = StatsCollector()


def get_collector() -> StatsCollector:
    """Get the global stats collector."""
    return _COLLECTOR


def is_bloat_mode() -> bool:
    """Bloat collection on? (per-var sizes + baseline + JSONL)."""
    return EVAL_BLOAT


def read_eval_stats_file(file_path: Optional[str] = None) -> list[dict[str, Any]]:
    """Read eval stats from JSONL file.

    Args:
        file_path: Path to stats file. Defaults to EVAL_OUTPUT_FILE.

    Returns:
        List of stats dictionaries.
    """
    file_path = file_path or EVAL_OUTPUT_FILE
    stats = []
    try:
        with open(file_path, "r") as f:
            for line in f:
                line = line.strip()
                if line:
                    stats.append(json.loads(line))
    except FileNotFoundError:
        pass
    except Exception as e:
        print(f"Error reading stats file: {e}")
    return stats


def summarize_eval_stats(file_path: Optional[str] = None) -> dict[str, Any]:
    """Generate summary statistics from eval stats file.

    Args:
        file_path: Path to stats file. Defaults to EVAL_OUTPUT_FILE.

    Returns:
        Summary dictionary with aggregated statistics.
    """
    stats = read_eval_stats_file(file_path)

    if not stats:
        return {"count": 0, "message": "No stats found"}

    # Group by worker type
    by_worker: dict[str, list[dict]] = {}
    for s in stats:
        worker = s.get("_meta", {}).get("worker_type", "unknown")
        by_worker.setdefault(worker, []).append(s)

    # Calculate summary
    summary: dict[str, Any] = {
        "count": len(stats),
        "eval_bloat": stats[0].get("eval_bloat", False) if stats else False,
        "by_worker": {},
    }

    for worker_type, worker_stats in by_worker.items():
        e2e_times = [s.get("e2e_ms", 0) for s in worker_stats]
        fetch_times = [s.get("fetch", {}).get("total_ms", 0) for s in worker_stats]
        save_times = [s.get("save", {}).get("total_ms", 0) for s in worker_stats]
        exec_times = [s.get("exec", {}).get("ms", 0) for s in worker_stats]
        import_times = [s.get("import", {}).get("total_ms", 0) for s in worker_stats]

        fork_totals = [s["fork"]["total_ms"] for s in worker_stats if s.get("fork") is not None]

        fetch_bytes = [s.get("fetch", {}).get("total_bytes", 0) for s in worker_stats]
        save_bytes = [s.get("save", {}).get("total_bytes", 0) for s in worker_stats]

        # Warmup stats (only for cells that had warmup)
        warmup_import_times = [
            s["warmup"]["import_ms"] for s in worker_stats
            if s.get("warmup") is not None
        ]
        warmup_fetch_times = [
            s["warmup"]["fetch_ms"] for s in worker_stats
            if s.get("warmup") is not None
        ]
        warmup_prepare_times = [
            s["warmup"]["prepare_ms"] for s in worker_stats
            if s.get("warmup") is not None
        ]

        worker_summary = {
            "count": len(worker_stats),
            "e2e_ms": {
                "total": sum(e2e_times),
                "avg": sum(e2e_times) / len(e2e_times) if e2e_times else 0,
                "min": min(e2e_times) if e2e_times else 0,
                "max": max(e2e_times) if e2e_times else 0,
            },
            "import_ms": {
                "total": sum(import_times),
                "avg": sum(import_times) / len(import_times) if import_times else 0,
            },
            "fetch_ms": {
                "total": sum(fetch_times),
                "avg": sum(fetch_times) / len(fetch_times) if fetch_times else 0,
            },
            "exec_ms": {
                "total": sum(exec_times),
                "avg": sum(exec_times) / len(exec_times) if exec_times else 0,
            },
            "save_ms": {
                "total": sum(save_times),
                "avg": sum(save_times) / len(save_times) if save_times else 0,
            },
        }

        if warmup_import_times:
            worker_summary["warmup_ms"] = {
                "count": len(warmup_import_times),
                "import_total": sum(warmup_import_times),
                "import_avg": sum(warmup_import_times) / len(warmup_import_times),
                "fetch_total": sum(warmup_fetch_times),
                "fetch_avg": sum(warmup_fetch_times) / len(warmup_fetch_times) if warmup_fetch_times else 0,
                "prepare_total": sum(warmup_prepare_times),
                "prepare_avg": sum(warmup_prepare_times) / len(warmup_prepare_times) if warmup_prepare_times else 0,
            }

        if fork_totals:
            cuda_inits = [s["fork"]["cuda_init_ms"] for s in worker_stats if s.get("fork") is not None]
            import_workers = [s["fork"]["import_worker_ms"] for s in worker_stats if s.get("fork") is not None]
            worker_summary["fork_ms"] = {
                "count": len(fork_totals),
                "total_avg": sum(fork_totals) / len(fork_totals),
                "cuda_init_avg": sum(cuda_inits) / len(cuda_inits) if cuda_inits else 0,
                "import_worker_avg": sum(import_workers) / len(import_workers) if import_workers else 0,
            }

        # Checkpoint stats
        ckpt_saves = [s["checkpoint"]["save_ms"] for s in worker_stats if s.get("checkpoint") is not None]
        ckpt_restores = [s["checkpoint"]["restore_ms"] for s in worker_stats if s.get("checkpoint") is not None and s["checkpoint"]["restore_ms"] > 0]
        if ckpt_saves:
            dirty_written = [s["checkpoint"]["dirty_sids_written"] for s in worker_stats if s.get("checkpoint") is not None]
            dirty_skipped = [s["checkpoint"]["dirty_sids_skipped"] for s in worker_stats if s.get("checkpoint") is not None]
            sel_loaded = [s["checkpoint"]["selective_sids_loaded"] for s in worker_stats if s.get("checkpoint") is not None and s["checkpoint"]["selective_sids_loaded"] > 0]
            sel_skipped = [s["checkpoint"]["selective_sids_skipped"] for s in worker_stats if s.get("checkpoint") is not None and s["checkpoint"]["selective_sids_skipped"] > 0]

            worker_summary["checkpoint"] = {
                "save_count": len(ckpt_saves),
                "save_avg_ms": sum(ckpt_saves) / len(ckpt_saves),
                "restore_count": len(ckpt_restores),
                "restore_avg_ms": sum(ckpt_restores) / len(ckpt_restores) if ckpt_restores else 0,
                "dirty_written_total": sum(dirty_written),
                "dirty_skipped_total": sum(dirty_skipped),
                "selective_loaded_total": sum(sel_loaded),
                "selective_skipped_total": sum(sel_skipped),
            }

        # Baseline stats (NotebookOS comparison)
        baseline_saves = [s["baseline"]["torch_save_ms"] for s in worker_stats if s.get("baseline") is not None]
        baseline_loads = [s["baseline"]["torch_load_ms"] for s in worker_stats if s.get("baseline") is not None]
        if baseline_saves:
            worker_summary["baseline"] = {
                "count": len(baseline_saves),
                "torch_save_avg_ms": sum(baseline_saves) / len(baseline_saves),
                "torch_load_avg_ms": sum(baseline_loads) / len(baseline_loads) if baseline_loads else 0,
            }

        # Only include bytes if bloat mode
        if any(b > 0 for b in fetch_bytes + save_bytes):
            worker_summary["fetch_bytes"] = {
                "total": sum(fetch_bytes),
                "avg": sum(fetch_bytes) / len(fetch_bytes) if fetch_bytes else 0,
            }
            worker_summary["save_bytes"] = {
                "total": sum(save_bytes),
                "avg": sum(save_bytes) / len(save_bytes) if save_bytes else 0,
            }

        summary["by_worker"][worker_type] = worker_summary

    return summary


def print_eval_summary(file_path: Optional[str] = None) -> None:
    """Print a formatted summary of eval stats."""
    summary = summarize_eval_stats(file_path)

    print("=" * 60)
    print("Serverless Eval Stats Summary")
    print("=" * 60)
    print(f"Total cells: {summary['count']}")
    print(f"Bloat collection: {summary.get('eval_bloat', False)}")
    print()

    for worker_type, ws in summary.get("by_worker", {}).items():
        print(f"--- {worker_type.upper()} Worker ({ws['count']} cells) ---")
        print(f"  E2E:    total={ws['e2e_ms']['total']:.0f}ms, avg={ws['e2e_ms']['avg']:.1f}ms")
        print(f"  Import: total={ws['import_ms']['total']:.0f}ms, avg={ws['import_ms']['avg']:.1f}ms")
        print(f"  Fetch:  total={ws['fetch_ms']['total']:.0f}ms, avg={ws['fetch_ms']['avg']:.1f}ms")
        print(f"  Exec:   total={ws['exec_ms']['total']:.0f}ms, avg={ws['exec_ms']['avg']:.1f}ms")
        print(f"  Save:   total={ws['save_ms']['total']:.0f}ms, avg={ws['save_ms']['avg']:.1f}ms")

        if "fork_ms" in ws:
            fm = ws["fork_ms"]
            print(f"  Fork: {fm['count']} workers — total_avg={fm['total_avg']:.0f}ms, cuda_init={fm['cuda_init_avg']:.0f}ms, import_worker={fm['import_worker_avg']:.0f}ms")

        if "warmup_ms" in ws:
            wm = ws["warmup_ms"]
            print(f"  Warmup: {wm['count']} cells — prepare_avg={wm['prepare_avg']:.0f}ms, import_avg={wm['import_avg']:.0f}ms, fetch_avg={wm['fetch_avg']:.0f}ms")

        if "checkpoint" in ws:
            ck = ws["checkpoint"]
            dirty_total = ck["dirty_written_total"] + ck["dirty_skipped_total"]
            dirty_skip_pct = ck["dirty_skipped_total"] / dirty_total * 100 if dirty_total else 0
            sel_total = ck["selective_loaded_total"] + ck["selective_skipped_total"]
            sel_skip_pct = ck["selective_skipped_total"] / sel_total * 100 if sel_total else 0
            print(f"  Checkpoint save:  {ck['save_count']} cells, avg={ck['save_avg_ms']:.0f}ms, dirty_skip={dirty_skip_pct:.0f}%")
            print(f"  Checkpoint restore: {ck['restore_count']} cells, avg={ck['restore_avg_ms']:.0f}ms, selective_skip={sel_skip_pct:.0f}%")

        if "baseline" in ws:
            bl = ws["baseline"]
            print(f"  Baseline (NotebookOS): {bl['count']} cells, torch.save avg={bl['torch_save_avg_ms']:.0f}ms, torch.load avg={bl['torch_load_avg_ms']:.0f}ms")

        if "fetch_bytes" in ws:
            print(f"  Fetch bytes: total={ws['fetch_bytes']['total']:,}, avg={ws['fetch_bytes']['avg']:,.0f}")
            print(f"  Save bytes:  total={ws['save_bytes']['total']:,}, avg={ws['save_bytes']['avg']:,.0f}")

        print()
