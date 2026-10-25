#!/usr/bin/env python3
# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""
CPU Worker Entrypoint - Starts async commit infrastructure and CPU worker.

This script is designed to be used as the Docker container entrypoint.
It handles:
1. Starting the async commit infrastructure (shm arena + commit worker)
2. Starting the CPU worker (FastAPI server)
3. Graceful shutdown of all components

Usage:
    python -m looseleaf_backend.cpu_worker_entrypoint

Or in Dockerfile:
    CMD ["python", "-m", "looseleaf_backend.cpu_worker_entrypoint"]
"""
from __future__ import annotations

import atexit
import logging
import multiprocessing as mp
import os
import signal
import subprocess
import sys
import time
from typing import Any, Optional

# Setup logging early. CPU workers execute cells (data path), so the
# default routing role is data_plane.
from looseleaf_backend._log_context import set_role
from looseleaf_backend._log_handler import install as _install_log_handler

set_role("data_plane")
_install_log_handler()
logging.getLogger().setLevel(
    getattr(logging, os.getenv("LOOSELEAF_LOG_LEVEL", "INFO").upper(), logging.INFO)
)

LOGGER = logging.getLogger("looseleaf.cpu_worker_entrypoint")


class CpuWorkerEntrypoint:
    """Manages the lifecycle of the CPU worker (uvicorn) process."""

    def __init__(self):
        self._uvicorn_process: Optional[subprocess.Popen] = None
        self._shutdown_requested = False

    def start(self) -> int:
        """Start all components and wait for them to complete."""
        # Setup signal handlers
        self._setup_signals()

        # Register cleanup on exit
        atexit.register(self._cleanup)

        try:
            # Start CPU worker
            self._start_cpu_worker()

            # Wait for CPU worker to exit
            return self._wait_for_exit()

        except Exception as e:
            LOGGER.exception("Entrypoint failed: %s", e)
            return 1
        finally:
            self._cleanup()

    def _start_cpu_worker(self) -> None:
        """Start the CPU worker using uvicorn."""
        LOGGER.info("Starting CPU worker")

        host = os.getenv("LOOSELEAF_CPU_HOST", "0.0.0.0")
        port = os.getenv("LOOSELEAF_CPU_CONTAINER_PORT", "9100")
        # Pinned to 1: >1 uvicorn workers silently breaks per-session
        # affinity (15·D5); the knob is deleted (09-config-contract 1.3).
        workers = "1"
        log_level = os.getenv("LOOSELEAF_LOG_LEVEL", "info").lower()

        cmd = [
            sys.executable, "-m", "uvicorn",
            "looseleaf_backend.cpu_worker:app",
            "--host", host,
            "--port", port,
            "--workers", workers,
            "--log-level", log_level,
        ]

        LOGGER.info("Starting uvicorn: %s", " ".join(cmd))

        self._uvicorn_process = subprocess.Popen(
            cmd,
            stdout=sys.stdout,
            stderr=sys.stderr,
        )

        LOGGER.info(
            "CPU worker started: pid=%d host=%s port=%s",
            self._uvicorn_process.pid, host, port
        )

    def _wait_for_exit(self) -> int:
        """Wait for CPU worker to exit."""
        if self._uvicorn_process is None:
            return 1

        while not self._shutdown_requested:
            # Check if uvicorn is still running
            exit_code = self._uvicorn_process.poll()
            if exit_code is not None:
                LOGGER.info("CPU worker exited with code %d", exit_code)
                return exit_code

            time.sleep(1)

        # Shutdown was requested
        return 0

    def _setup_signals(self) -> None:
        """Setup signal handlers for graceful shutdown."""
        def _handler(signum: int, frame: Any) -> None:
            LOGGER.info("Received signal %d, initiating shutdown", signum)
            self._shutdown_requested = True
            self._cleanup()

        signal.signal(signal.SIGTERM, _handler)
        signal.signal(signal.SIGINT, _handler)

    def _cleanup(self) -> None:
        """Clean up all components."""
        LOGGER.info("Cleaning up")

        # Stop CPU worker
        if self._uvicorn_process is not None:
            if self._uvicorn_process.poll() is None:
                LOGGER.info("Stopping CPU worker")
                self._uvicorn_process.terminate()
                try:
                    self._uvicorn_process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    LOGGER.warning("CPU worker did not stop, killing")
                    self._uvicorn_process.kill()
                    self._uvicorn_process.wait(timeout=5)
            self._uvicorn_process = None

        LOGGER.info("Cleanup complete")


def main() -> int:
    """Main entry point."""
    # Use spawn to avoid fork issues with Ray
    mp.set_start_method("spawn", force=True)

    entrypoint = CpuWorkerEntrypoint()
    return entrypoint.start()


if __name__ == "__main__":
    sys.exit(main())
