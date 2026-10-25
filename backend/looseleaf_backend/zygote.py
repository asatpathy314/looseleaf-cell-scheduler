# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""Dynamic Zygote Tree for GPU workers (SOCK-style).

Container entrypoint. Architecture:

  Root Process (tree manager, NO ML imports)
    │  Unix domain socket
    ├── Base Zygote Node (torch, numpy, ...)     ← fork at startup
    │     ├── NLP Node (+transformers)           ← created on demand
    │     │     └── Workers (CUDA init → uvicorn)
    │     └── Workers
    └── uvicorn control plane (:8999)

Three process roles:
  - Root (tree manager): maintains tree, routes /spawn, runs control plane
  - Zygote Node: long-lived, select()-based loop, forks workers/child nodes
  - Worker: ephemeral, CUDA init → uvicorn → execute cells

Key design:
  - Root does NOT import ML packages (no fork pollution from event loop)
  - Zygote nodes have NO threads (select() loop, fork-safe)
  - Strict subset matching for multi-tenant safety (SOCK-style)
  - Dynamic node creation: miss → fork best match → import extras → register
  - Workers don't know they came from a tree (gpu_worker.py unchanged)
"""
import ctypes
import ctypes.util
import json
import logging
import os

from looseleaf_backend._log import dlog
import queue
import select as sel
import signal
import socket
import struct
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Optional
from contextlib import contextmanager

# Install context-routing log infrastructure at module import time so
# every subsequent ``logging.*`` call (including third-party library
# imports below) routes by ``_log_ctx``. Default role is
# ``control_plane`` — the zygote root, base node, and tree-grow
# children all live in the control plane. The gpu_worker fork hook
# below switches its child to ``data_plane``.
from looseleaf_backend._log_context import set_role
from looseleaf_backend._log_handler import install as _install_log_handler

set_role("control_plane")
_install_log_handler()
logger = logging.getLogger("looseleaf.zygote")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

_DEFAULT_PRELOAD = [
    # Universal NB packages — empirically used by ≥50% of the
    # eval_workload_24 benchmark NBs. Packages used by fewer NBs
    # belong in package-pool, where the *feedback growth* mechanism
    # (`grow_from_feedback`) dynamically creates specialized derived
    # nodes for clusters of NBs sharing the same imports. Putting
    # them in `_DEFAULT_PRELOAD` would waste base-node memory + COW
    # cost on workers that never touch them, AND deprive feedback
    # growth of the opportunity to specialize.
    #
    # Frequency in eval_workload_24 (24 NBs):
    #   pandas 100%, torch 100%, numpy 96%, sklearn 79%,
    #   transformers 75%, tqdm 62%, matplotlib 50%
    #
    # Dropped (formerly in this list, now learned by feedback growth):
    #   PIL 29%, datasets 29%, torchvision 21%, scipy 17%,
    #   albumentations 17%, cv2 8%
    # Image still installs them — they're available; just not preloaded
    # into the base node.
    "numpy",
    "torch",
    "torch.nn",
    "torch.optim",
    "torch.cuda",
    "transformers",
    "pandas",
    "sklearn",
    "tqdm",
    "matplotlib",
    # Infrastructure: not used by NB code, but gpu_worker.py needs them
    # at startup for its FastAPI HTTP server. Cold-import cost ~422ms per
    # fork (measured), so preload is non-negotiable.
    # ray was removed from preload separately: gRPC C++ globals are not
    # fork-safe, causing intermittent SIGSEGV in forked workers. Worker
    # does cold import (~100ms) after fork instead.
    "fastapi",
    "starlette",
    "uvicorn",
    # Both workers run cells through an embedded IPython shell (Stage C/D).
    # import ~420ms and is CUDA-clean (verified: no CUDA context, 1 thread),
    # so preload once in the base node and inherit into every forked worker
    # (.instance() is ~20ms post-fork). matplotlib_inline backs
    # ``%matplotlib inline``.
    "IPython",
    "matplotlib_inline",
]


def _resolve_base_packages() -> list[str]:
    """Resolve the base zygote preload list.

    ``LOOSELEAF_ZYGOTE_PRELOAD_BASE`` replaces the default preload
    baseline when set.
    ``LOOSELEAF_ZYGOTE_PRELOAD_EXTRA`` appends to the default preload
    set (or the configured base preload) instead of replacing it, which makes
    deployment overrides additive.
    """
    raw_base = os.getenv("LOOSELEAF_ZYGOTE_PRELOAD_BASE")
    if raw_base is not None:
        base_packages = [p.strip() for p in raw_base.split(",") if p.strip()]
    else:
        base_packages = list(_DEFAULT_PRELOAD)

    raw_extra = os.getenv("LOOSELEAF_ZYGOTE_PRELOAD_EXTRA", "")
    if not raw_extra:
        return base_packages

    seen = set(base_packages)
    for pkg in (p.strip() for p in raw_extra.split(",")):
        if pkg and pkg not in seen:
            base_packages.append(pkg)
            seen.add(pkg)
    return base_packages

MAX_ZYGOTE_NODES = int(os.getenv("LOOSELEAF_ZYGOTE_MAX_NODES", "10"))
IDLE_TIMEOUT_S = float(os.getenv("LOOSELEAF_ZYGOTE_IDLE_TIMEOUT", "300"))

# ---------------------------------------------------------------------------
# Wire protocol: length-prefixed JSON over Unix socket
# ---------------------------------------------------------------------------


def _send_msg(sock: socket.socket, obj: dict) -> None:
    """Send a JSON message with 4-byte big-endian length prefix."""
    payload = json.dumps(obj).encode()
    header = struct.pack("!I", len(payload))
    sock.sendall(header + payload)


def _recv_msg(sock: socket.socket, timeout: float = 30.0) -> dict:
    """Receive a length-prefixed JSON message."""
    sock.settimeout(timeout)
    raw_len = b""
    while len(raw_len) < 4:
        chunk = sock.recv(4 - len(raw_len))
        if not chunk:
            raise ConnectionError("Socket closed while reading length")
        raw_len += chunk
    length = struct.unpack("!I", raw_len)[0]
    data = b""
    while len(data) < length:
        chunk = sock.recv(length - len(data))
        if not chunk:
            raise ConnectionError("Socket closed while reading payload")
        data += chunk
    return json.loads(data)


# ---------------------------------------------------------------------------
# CUDA sentinel mock for fork-safe preload
# ---------------------------------------------------------------------------
#
# Why a sentinel instead of a "lying" mock:
# A naive mock that returns False/0 for cuda probes lets packages cache an
# incorrect cuda state at import time (e.g. bitsandbytes caches
# BNB_BACKEND="CPU" instead of "CUDA", transformers caches
# _use_top_left_mask=False). The cached state then leaks into every forked
# worker via copy-on-write, silently corrupting them.
#
# The sentinel raises _CudaInImportError instead of returning a lie. Packages
# that probe cuda at import time get loudly rejected — caller is expected to
# evict them from sys.modules so the worker imports them cleanly post-fork
# with a real cuda runtime.
#
# Packages that don't probe cuda at import time (the vast majority — torch,
# transformers, accelerate, ...) see no behavior change vs the original lambda
# mock. Empirically validated: 28/30 importable packages from the candidate
# list pass through cleanly; only bitsandbytes and peft (via transformers
# eager submodule) trigger the sentinel.

# CUDA APIs the sentinel intercepts. Two categories:
#   1. Read/probe APIs (is_available, device_count, get_device_*, ...) —
#      a silent mock would let packages cache a wrong value at import.
#   2. Lazy-init APIs (init, _lazy_init) — calling them in the zygote
#      would trigger native cuInit and contaminate the fork.
# Write APIs (set_device etc) are intentionally absent: they don't make
# sense at import time, and intercepting them would mask legitimate
# worker-side use that runs after _restore_cuda_sentinel.
#
# DO NOT add `_is_in_bad_fork` here — the post-import safety check
# in create_zygote / base node calls it after restore and relies on
# it being a real callable. (Adding it would also self-trip the
# safety check during install.)
_SENTINEL_CUDA_APIS: tuple[str, ...] = (
    "is_available",
    "is_initialized",
    "device_count",
    "current_device",
    "get_device_capability",
    "get_device_name",
    "get_device_properties",
    "init",
    "_lazy_init",
    "synchronize",
    "memory_allocated",
    "memory_reserved",
)

# Marker attribute set on every sentinel callable so a repeated
# _install_cuda_sentinel call can recognize "already mocked" and skip
# (preventing a sentinel from being snapshotted as the "original" and
# permanently shadowing the real function).
_SENTINEL_MARK = "__looseleaf_cuda_sentinel__"


class _CudaInImportError(RuntimeError):
    """Raised by sentinel mock when a package queries cuda at import time."""

    def __init__(self, api: str) -> None:
        self.api = api
        super().__init__(f"torch.cuda.{api} called during import")


def _install_cuda_sentinel() -> dict:
    """Replace probing torch.cuda.* APIs with sentinels that raise.

    Returns a dict of original callables, suitable for passing to
    ``_restore_cuda_sentinel``. Returns ``{}`` if torch is unavailable.

    Safe to call in environments without torch (returns ``{}``).

    Reentrancy: if a sentinel is already installed for an API (detected
    via ``_SENTINEL_MARK``), it is left alone and not re-snapshotted —
    so a stray double-install never permanently buries the real
    callable. The returned dict still only references real originals.
    """
    originals: dict = {}
    try:
        import torch as _torch
    except Exception:
        return originals
    if not hasattr(_torch, "cuda"):
        return originals

    def _make(api: str):
        def _sentinel(*_args: Any, **_kwargs: Any) -> Any:
            raise _CudaInImportError(api)
        _sentinel.__name__ = f"_cuda_sentinel_{api}"
        setattr(_sentinel, _SENTINEL_MARK, True)
        return _sentinel

    for fn in _SENTINEL_CUDA_APIS:
        if not hasattr(_torch.cuda, fn):
            continue
        cur = getattr(_torch.cuda, fn)
        if getattr(cur, _SENTINEL_MARK, False):
            # Already a sentinel from a prior install — don't snapshot
            # it (we'd lose the real fn forever) and don't replace it.
            continue
        originals[fn] = cur
        setattr(_torch.cuda, fn, _make(fn))
    return originals


def _restore_cuda_sentinel(originals: dict) -> None:
    """Restore real torch.cuda.* APIs replaced by ``_install_cuda_sentinel``.

    Safe to call with an empty dict (no-op). If a setattr fails for any
    reason, log a warning instead of failing silently — a leaked
    sentinel would make every later cuda call raise inside the worker.
    """
    if not originals:
        return
    try:
        import torch as _torch
    except Exception:
        return
    for fn, orig in originals.items():
        try:
            setattr(_torch.cuda, fn, orig)
        except Exception:
            logger.warning(
                "Failed to restore torch.cuda.%s; sentinel will leak "
                "into worker (every cuda call will raise)",
                fn, exc_info=True,
            )


def _evict_package_modules(pkg: str) -> int:
    """Remove ``pkg`` and all its submodules from sys.modules.

    Returns count of evicted entries. Used after sentinel rejection so the
    rejected package gets a clean re-import in the worker post-fork.
    """
    prefix = pkg + "."
    to_evict = [m for m in list(sys.modules) if m == pkg or m.startswith(prefix)]
    for m in to_evict:
        sys.modules.pop(m, None)
    return len(to_evict)


# ---------------------------------------------------------------------------
# Zygote Node Process (runs in forked child, NO threads)
# ---------------------------------------------------------------------------


def _close_inherited_fds(keep: Optional[set] = None) -> None:
    """Close file descriptors inherited from parent (except stdin/out/err
    and the data/control plane log fds).

    The log fds (``_log._DATA_FD`` / ``_log._CTRL_FD``) were just
    reopened by ``_reset_after_fork`` (the ``register_at_fork``
    after-in-child hook) and the child still needs them for [FORK] /
    [WORKER] / [CELL] / [RESTORE] etc. Without preserving them here,
    closing the underlying OS fd leaves the Python ``TextIOWrapper``
    object in ``_log._DATA_FD`` pointing at a closed fd; subsequent
    writes raise ``ValueError("I/O operation on closed file")`` (or
    ``OSError(EBADF)``) which ``_log._emit`` swallows under its blanket
    ``except``. Net effect: every dlog from a forked gpu_worker
    silently disappeared.
    """
    keep = keep or set()
    keep.update({0, 1, 2})
    # Late import — ``_log`` was already imported at module top, but
    # accessing the module-globals via the package keeps the reference
    # robust to any reload. Read filenos from the live wrappers, not
    # from a frozen snapshot, so the keep set picks up fresh fds from
    # ``_reset_after_fork``.
    from looseleaf_backend import _log
    for log_fd in (_log._DATA_FD, _log._CTRL_FD):
        if log_fd is None:
            continue
        try:
            keep.add(log_fd.fileno())
        except (ValueError, OSError):
            pass
    try:
        fds = os.listdir("/proc/self/fd")
        for fd_str in fds:
            try:
                fd = int(fd_str)
                if fd not in keep:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
            except ValueError:
                pass
    except (FileNotFoundError, PermissionError):
        import resource
        max_fd = min(resource.getrlimit(resource.RLIMIT_NOFILE)[0], 1024)
        for fd in range(3, max_fd):
            if fd not in keep:
                try:
                    os.close(fd)
                except OSError:
                    pass


def _setup_mount_namespace(data_mounts: list) -> None:
    """Set up a private mount namespace with bind mounts for data isolation.

    Uses Linux unshare(CLONE_NEWNS) + mount(MS_BIND) via ctypes to give
    this worker its own /kaggle/input (or other paths) without affecting
    the parent or sibling workers.

    Parameters
    ----------
    data_mounts : list
        List of [host_path, container_path] pairs to bind-mount.
    """
    # Use dlog() instead of logger in forked child — logging handlers
    # inherited from the zygote parent don't always flush to Docker's stdout.
    # L2 because mount events are static-config detail; the mount path
    # rarely changes between runs, errors surface on their own.
    def _log(msg: str) -> None:
        dlog(level=2, depth=2, tag="MOUNT", msg=msg)

    if not data_mounts:
        return

    _log(f"setting up {len(data_mounts)} mounts: {data_mounts}")
    libc_name = ctypes.util.find_library("c")
    if not libc_name:
        _log("libc not found, skipping")
        return
    libc = ctypes.CDLL(libc_name, use_errno=True)

    CLONE_NEWNS = 0x00020000
    MS_BIND = 4096

    # 1. Create a new mount namespace
    ret = libc.unshare(ctypes.c_int(CLONE_NEWNS))
    if ret != 0:
        errno = ctypes.get_errno()
        _log(f"unshare(CLONE_NEWNS) failed errno={errno} (need CAP_SYS_ADMIN)")
        return

    # 2. Bind-mount each pair
    for pair in data_mounts:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            _log(f"invalid mount pair {pair!r}, skipping")
            continue
        host_path, container_path = pair
        os.makedirs(container_path, exist_ok=True)
        ret = libc.mount(
            ctypes.c_char_p(host_path.encode()),
            ctypes.c_char_p(container_path.encode()),
            None,  # filesystem type (NULL for bind)
            ctypes.c_ulong(MS_BIND),
            None,  # data (NULL for bind)
        )
        if ret != 0:
            errno = ctypes.get_errno()
            _log(f"mount --bind {host_path} {container_path} FAILED errno={errno}")
        else:
            _log(f"bound {host_path} -> {container_path}")


def _child_worker_main(
    device: str,
    port: int,
    session_id: str,
    container_name: str,
    data_mounts: list | None = None,
    node_packages: int = 0,
    host_id: str = "",
) -> None:
    """Worker entry point after fork from a zygote node.

    1. Close inherited fds (including the node's control socket)
    2. CUDA init
    3. Reset random seeds
    4. Import gpu_worker (fresh singletons)
    5. Start uvicorn
    """
    try:
        import time as _time
        _t0 = _time.perf_counter()

        _close_inherited_fds()
        _setup_mount_namespace(data_mounts or [])
        _t_fds = _time.perf_counter()

        os.environ["CUDA_VISIBLE_DEVICES"] = device
        os.environ["LOOSELEAF_GPU_DEVICE"] = device
        os.environ["LOOSELEAF_GPU_PORT"] = str(port)
        os.environ["LOOSELEAF_GPU_CONTAINER_NAME"] = container_name
        # Cross-machine: tell the child which host it's on so its
        # host-scoped Redis writes (pool, ready signal, session home)
        # land in the correct namespace. Inherit from zygote's own env
        # when the caller didn't pass one explicitly (prefetch path).
        if host_id:
            os.environ["LOOSELEAF_HOST_ID"] = host_id
        elif "LOOSELEAF_HOST_ID" not in os.environ:
            raise RuntimeError(
                "LOOSELEAF_HOST_ID is required on a zygote child; "
                "set it in the zygote process env or pass it via /spawn"
            )

        import torch
        # Warm CUDA + Ray in parallel (both are one-time fork costs)
        import threading

        _ray_init_error = [None]

        def _init_ray_bg():
            """Connect to host Ray cluster in background thread."""
            try:
                import ray._private.worker as _rw
                _rw._global_node = None  # Clear parent's stale state
                from looseleaf_backend.runtime import get_runtime
                _rt = get_runtime()
                if hasattr(_rt, '_object_store'):
                    _rt._object_store._ensure_initialized()
            except Exception as e:
                _ray_init_error[0] = e

        _ray_thread = threading.Thread(target=_init_ray_bg, daemon=True)
        _ray_thread.start()

        # CUDA init (runs in main thread while Ray connects in background)
        # L2 — CUDA fork-init state. Default-off because most runs
        # don't care; turn it on to debug "child process saw stale
        # parent CUDA state" / bad-fork issues. Depth 2 because it's
        # a sub-step inside [FORK] (which is logged below).
        dlog(
            level=2, depth=2, tag="FORK-CUDA-DEBUG",
            msg=(
                f"before_init: "
                f"_initialized={torch.cuda._initialized} "
                f"_is_in_bad_fork={torch.cuda._is_in_bad_fork()} "
                f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'unset')}"
            ),
        )
        n_devices = torch.cuda.device_count()
        dlog(
            level=2, depth=2, tag="FORK-CUDA-DEBUG",
            msg=(
                f"after_device_count: n={n_devices} "
                f"_is_in_bad_fork={torch.cuda._is_in_bad_fork()}"
            ),
        )
        for i in range(n_devices):
            torch.cuda.set_device(i)
            torch.cuda.init()
        if n_devices > 0:
            torch.cuda.set_device(0)  # Reset to primary device

        _ray_thread.join(timeout=10)
        if _ray_init_error[0] is not None:
            # L0 — Ray init failure means the actor handle calls in
            # the child will all fail; surface at default verbosity.
            dlog(
                level=0, depth=2, tag="FORK",
                msg=f"ray-init-failed err={_ray_init_error[0]!r}",
            )
        import ray as _ray_check
        if not _ray_check.is_initialized():
            # L0 — same severity; ray.is_initialized() returning False
            # after join is a hard failure mode.
            dlog(
                level=0, depth=2, tag="FORK",
                msg="WARN ray-not-initialized-after-join",
            )
        _t_cuda = _time.perf_counter()

        import random
        import numpy as np
        seed = int.from_bytes(os.urandom(4), "big")
        random.seed(seed)
        np.random.seed(seed % (2**32))
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        _t_seed = _time.perf_counter()

        # Ray reset + init is done in _ray_thread above (parallel with CUDA init)
        _t_ray_reset = _time.perf_counter()

        # Export fork timing + node info as env vars for gpu_worker eval_stats
        os.environ["_ZYGOTE_FORK_TOTAL_MS"] = str((_time.perf_counter() - _t0) * 1000)
        os.environ["_ZYGOTE_FORK_MOUNT_MS"] = str((_t_fds - _t0) * 1000)
        os.environ["_ZYGOTE_FORK_CUDA_MS"] = str((_t_cuda - _t_fds) * 1000)
        os.environ["_ZYGOTE_FORK_SEED_MS"] = str((_t_seed - _t_cuda) * 1000)
        os.environ["_ZYGOTE_FORK_RAY_MS"] = str((_t_ray_reset - _t_seed) * 1000)
        os.environ["_ZYGOTE_NODE_PACKAGES"] = str(node_packages)

        from looseleaf_backend.gpu_worker import create_app
        _t_import = _time.perf_counter()

        os.environ["_ZYGOTE_FORK_IMPORT_MS"] = str((_t_import - _t_ray_reset) * 1000)

        app = create_app()
        _t_app = _time.perf_counter()

        os.environ["_ZYGOTE_FORK_APP_MS"] = str((_t_app - _t_import) * 1000)
        # Update total to include import + app creation
        os.environ["_ZYGOTE_FORK_TOTAL_MS"] = str((_t_app - _t0) * 1000)

        _total = _t_app - _t0
        # L0 — fork timing is the headline for "how long did spawn
        # take?" Visible by default. depth 1 (control plane top-level
        # under [SPAWN], to be added in a follow-up zygote pass).
        dlog(
            level=0, depth=1, tag="FORK",
            msg=(
                f"pid={os.getpid()} total={_total*1000:.0f}ms "
                f"fds+mount={(_t_fds-_t0)*1000:.0f}ms "
                f"cuda_init={(_t_cuda-_t_fds)*1000:.0f}ms "
                f"seed={(_t_seed-_t_cuda)*1000:.0f}ms "
                f"ray_reset={(_t_ray_reset-_t_seed)*1000:.0f}ms "
                f"import_gpu_worker={(_t_import-_t_ray_reset)*1000:.0f}ms "
                f"create_app={(_t_app-_t_import)*1000:.0f}ms"
            ),
        )
        device_names = [torch.cuda.get_device_name(i) for i in range(n_devices)]
        logger.info(
            "Worker %d: CUDA init device=%s n_devices=%d (%s)",
            os.getpid(), device, n_devices, ", ".join(device_names),
        )

        import uvicorn
        # timeout_graceful_shutdown: an in-flight request (e.g. a long
        # /run SSE stream) otherwise blocks uvicorn shutdown forever;
        # after this many seconds uvicorn cancels it and proceeds to
        # the app shutdown event, which runs _perform_shutdown so the
        # pool gets device/port/routing keys back before exit.
        uvicorn.run(
            app, host="0.0.0.0", port=port,
            log_level="info", access_log=False,
            timeout_graceful_shutdown=10,
        )
    except Exception:
        logger.exception("Worker %d: fatal error", os.getpid())
    finally:
        os._exit(1)


def _reap_node_children() -> None:
    """Non-blocking waitpid to reap zombie children of a zygote node."""
    while True:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
            if pid == 0:
                break
        except ChildProcessError:
            break


def _zygote_node_main(
    tree_socket_path: str,
    packages: frozenset,
    parent_pid: Optional[int] = None,
    extra_keys: list | None = None,
) -> None:
    """Main loop for a zygote node process.

    Connects to tree manager via Unix socket, registers itself,
    then waits for commands in a select() loop (no threads, fork-safe).
    """
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.connect(tree_socket_path)
    _send_msg(sock, {
        "type": "register",
        "pid": os.getpid(),
        "packages": sorted(packages),
        "parent_pid": parent_pid,
        "extra_keys": extra_keys or [],
    })

    while True:
        readable, _, _ = sel.select([sock], [], [], 1.0)
        if readable:
            try:
                cmd = _recv_msg(sock, timeout=5.0)
            except (ConnectionError, TimeoutError, OSError):
                break

            cmd_type = cmd.get("cmd")

            if cmd_type == "fork_worker":
                pid = os.fork()
                if pid == 0:
                    # The forked GPU worker is data plane: cell exec,
                    # restore/save, arena DMA all live there. Override
                    # the inherited control_plane default before the
                    # first dlog/logging call in the child.
                    set_role("data_plane")
                    _install_log_handler()
                    sock.close()
                    _child_worker_main(
                        device=cmd["device"],
                        port=cmd["port"],
                        session_id=cmd.get("session_id", ""),
                        container_name=cmd.get("container_name", ""),
                        data_mounts=cmd.get("data_mounts", []),
                        node_packages=cmd.get("node_packages", 0),
                        host_id=cmd.get("host_id", "default"),
                    )
                    os._exit(1)  # unreachable
                _send_msg(sock, {"pid": pid})

            elif cmd_type == "create_zygote":
                extra_packages = cmd["extra_packages"]
                class_imports = cmd.get("class_imports", [])
                cmd_parent_pid = cmd.get("parent_pid", os.getpid())
                child = os.fork()
                if child == 0:
                    # Tree-grow child stays control_plane like its
                    # parent zygote node — it's a node-management
                    # process. Reinstall handler so the child has its
                    # own buffer rather than sharing the parent's.
                    set_role("control_plane")
                    _install_log_handler()
                    sock.close()

                    # Install CUDA sentinel mock. Any package whose import
                    # path probes torch.cuda.* state will raise
                    # _CudaInImportError instead of caching a wrong value.
                    # See module-level docs above _install_cuda_sentinel for
                    # rationale.
                    _cuda_mocks = _install_cuda_sentinel()

                    # Phase 1: Module-level imports
                    rejected_packages: list[tuple[str, str]] = []
                    for pkg in extra_packages:
                        try:
                            __import__(pkg)
                        except _CudaInImportError as e:
                            evicted = _evict_package_modules(pkg)
                            rejected_packages.append((pkg, e.api))
                            logger.warning(
                                "Node %d: package %s probed torch.cuda.%s "
                                "during import (evicted %d modules; worker "
                                "will cold-import)",
                                os.getpid(), pkg, e.api, evicted,
                            )
                        except ImportError:
                            logger.debug("Node %d: package %s not available",
                                         os.getpid(), pkg)
                        except Exception:
                            logger.warning("Node %d: failed to import %s",
                                           os.getpid(), pkg, exc_info=True)

                    # Phase 2: Class-level imports (trigger lazy init).
                    # Two failure modes are tracked:
                    #   - CUDA sentinel rejection (the class probed
                    #     torch.cuda.* during lazy resolve): the parent
                    #     module stays loaded (selection treats class
                    #     keys as overlap-only, so the sibling classes
                    #     are still useful), but the rejected class is
                    #     filtered from extra_keys below.
                    #   - Non-CUDA exception (AttributeError on a
                    #     partial-name class, ImportError on a missing
                    #     submodule, etc.): the class doesn't actually
                    #     exist in this node's state. Filter it from
                    #     extra_keys too — otherwise the new node would
                    #     register claiming an extra_packages key it
                    #     can't honor, polluting selection scores and
                    #     burning a MAX_NODES slot for nothing.
                    # Reject keys use ":" to match the selection key
                    # format (`module:class`). The Phase 1 module
                    # rejects above use bare module names; the filter
                    # below differentiates by checking for ":".
                    for entry in class_imports:
                        mod_name = entry[0] if len(entry) > 0 else ""
                        cls_name = entry[1] if len(entry) > 1 else ""
                        if not cls_name:
                            continue
                        try:
                            mod = sys.modules.get(mod_name)
                            if mod is None:
                                continue
                            obj = mod
                            for part in cls_name.split("."):
                                obj = getattr(obj, part)
                        except _CudaInImportError as e:
                            rejected_packages.append(
                                (f"{mod_name}:{cls_name}", e.api)
                            )
                            logger.warning(
                                "Node %d: class %s.%s probed "
                                "torch.cuda.%s during lazy resolve "
                                "(filtering from extra_keys; module "
                                "stays loaded)",
                                os.getpid(), mod_name, cls_name, e.api,
                            )
                        except Exception:
                            rejected_packages.append(
                                (f"{mod_name}:{cls_name}",
                                 "resolve_failed")
                            )
                            # L1 — partial-name / missing-class reject.
                            # Default-off because a busy zygote tree
                            # firing this often is normal (users edit
                            # imports), but visible at L1 to debug
                            # "why didn't my tree grow this class?"
                            dlog(
                                level=1, depth=3, tag="NODE",
                                msg=(
                                    f"phase2-reject {mod_name}:{cls_name}"
                                    f" (non-cuda)"
                                ),
                            )
                            logger.debug(
                                "Node %d: class %s.%s lazy resolve "
                                "failed (non-cuda)",
                                os.getpid(), mod_name, cls_name,
                                exc_info=True,
                            )

                    # Restore CUDA functions before freeze (workers need real ones)
                    _restore_cuda_sentinel(_cuda_mocks)

                    # Safety check: if something bypassed the sentinel and
                    # contaminated CUDA at the driver level, abort this node.
                    # Complementary to the sentinel: sentinel catches
                    # python-level torch.cuda.* probes; bad_fork catches
                    # native cuInit triggered through other paths (e.g. raw
                    # libcuda dlopen).
                    _cuda_ok = True
                    try:
                        import torch as _torch_check
                        if (hasattr(_torch_check, "cuda")
                                and _torch_check.cuda._is_in_bad_fork()):
                            # L0 — CUDA contamination is a hard kill;
                            # always show.
                            dlog(
                                level=0, depth=2, tag="NODE",
                                msg=(
                                    f"pid={os.getpid()} "
                                    f"cuda-contaminated aborting"
                                ),
                            )
                            _cuda_ok = False
                    except Exception:
                        pass
                    if not _cuda_ok:
                        os._exit(1)

                    # Filter rejected entries out of both the module set
                    # and the class extra_keys. Reject keys are
                    # disambiguated by ":" — Phase 1 module rejects use
                    # bare names (`peft`), Phase 2 class rejects use
                    # `module:class` (`transformers:AutoTokeniz`).
                    rejected_module_names = {
                        p for p, _api in rejected_packages
                        if ":" not in p
                    }
                    rejected_class_keys = {
                        p for p, _api in rejected_packages
                        if ":" in p
                    }
                    accepted_extras = [
                        pkg for pkg in extra_packages
                        if pkg not in rejected_module_names
                    ]
                    new_packages = packages | frozenset(accepted_extras)
                    raw_extra_keys = cmd.get("extra_keys") or []

                    # Drop any key whose underlying module was Phase-1
                    # rejected — both the bare module key itself AND
                    # every class key under that module. Without this,
                    # a CUDA-unsafe Phase-1 reject (e.g.
                    # ``bitsandbytes.nn.modules`` probing
                    # ``torch.cuda.is_available`` at import) would leave
                    # the dependent class key
                    # ``bitsandbytes.nn.modules:Linear4bit`` in the new
                    # node's claim. Selection would then steer future
                    # spawns onto a node that doesn't actually have the
                    # module in ``sys.modules`` — worker still cold-
                    # imports, slot wasted.
                    def _accept_extra_key(k: str) -> bool:
                        if k in rejected_class_keys:
                            return False
                        if ":" in k:
                            mod, _ = k.split(":", 1)
                            if mod in rejected_module_names:
                                return False
                            return True
                        return k not in rejected_module_names

                    child_extra_keys = [
                        k for k in raw_extra_keys
                        if _accept_extra_key(k)
                    ]
                    if (
                        len(raw_extra_keys) != len(child_extra_keys)
                        and rejected_class_keys
                    ):
                        # L1 — show how many class keys were filtered so
                        # tree-growth debugging can spot when feedback
                        # contains nothing actionable.
                        dlog(
                            level=1, depth=2, tag="NODE",
                            msg=(
                                f"pruned "
                                f"{len(raw_extra_keys) - len(child_extra_keys)}"
                                f" rejected class keys from extra_keys"
                            ),
                        )

                    # Early exit: if every extra got rejected, this new
                    # node would just clone its parent's package set
                    # while still occupying a MAX_NODES slot. Don't
                    # register — let the parent handle future spawns.
                    if not accepted_extras and not child_extra_keys:
                        dlog(
                            level=1, depth=2, tag="NODE",
                            msg=(
                                f"pid={os.getpid()} no usable extras "
                                f"after rejection, exiting without "
                                f"registering"
                            ),
                        )
                        os._exit(0)

                    import gc as _gc
                    _gc.collect()
                    _gc.freeze()
                    _zygote_node_main(
                        tree_socket_path, new_packages,
                        parent_pid=cmd_parent_pid,
                        extra_keys=child_extra_keys,
                    )
                    os._exit(0)
                _send_msg(sock, {"ok": True, "child_pid": child})

            elif cmd_type == "shutdown":
                break

        _reap_node_children()

    sock.close()


# ---------------------------------------------------------------------------
# Tree Manager (runs in root process)
# ---------------------------------------------------------------------------


@dataclass
class ZygoteNodeInfo:
    """Tree manager's view of a zygote node.

    Concurrency contract:
      - All mutations of `_nodes`/`_workers` and node bookkeeping
        (children_pids, workers, pending_provisions, use_count,
        last_used) happen under ZygoteTree._lock.
      - `conn` is a socket; every send-then-recv pair on it MUST be
        wrapped in `with node.conn_lock:` so concurrent control-plane
        callers (provision / grow_from_feedback / shutdown) cannot
        interleave bytes or mismatch responses. conn_lock is taken
        WITHOUT _lock held — never nest the two.
      - `pending_provisions` is incremented by ZygoteTree.select while
        the caller still intends to fork a worker off this node, and
        decremented when the slot is released. evict_idle_nodes treats
        any non-zero count as "busy" — prevents racing evict against
        in-flight provision.
    """
    pid: int
    packages: frozenset          # full module set (inherited + own)
    extra_packages: frozenset    # modules added on top of base
    accessed_classes: frozenset   # (module, class) pairs with lazy init done
    conn: socket.socket
    parent_pid: Optional[int] = None
    children_pids: list = field(default_factory=list)
    use_count: int = 0
    last_used: float = field(default_factory=time.time)
    workers: dict = field(default_factory=dict)  # pid -> WorkerInfo
    pending_provisions: int = 0  # in-flight select() reservations
    conn_lock: threading.Lock = field(default_factory=threading.Lock)


@dataclass
class WorkerInfo:
    """Tracks a worker process."""
    pid: int
    port: int
    device: str
    session_id: str
    container_name: str
    node_pid: int  # which zygote node forked this worker
    started_at: float = field(default_factory=time.time)


@dataclass(frozen=True)
class NodeSummary:
    """Immutable snapshot of a zygote node's placement-relevant fields.

    Phase 4 placement uses this to score candidate hosts without
    touching ZygoteTree._lock (which can be held for seconds during
    fork + import). Published via ``get_tree_snapshot()`` and rebuilt
    inside _lock on every add/remove so the out-of-lock read is
    always-consistent: caller sees either the pre-change or
    post-change snapshot, never a torn half-updated tuple.
    """
    pid: int
    extra_packages: frozenset


class ZygoteTree:
    """Manages a dynamic tree of zygote processes.

    SOCK-style: strict subset matching, dynamic node creation on miss.
    """

    def __init__(self, socket_path: str) -> None:
        self._socket_path = socket_path
        self._nodes: dict[int, ZygoteNodeInfo] = {}  # pid -> node
        self._base_node: Optional[ZygoteNodeInfo] = None
        self._workers: dict[int, WorkerInfo] = {}  # pid -> worker
        self._server_sock: Optional[socket.socket] = None
        # RLock so a SIGCHLD handler firing on the main thread while it
        # already holds the lock (e.g. inside provision()) can safely
        # call reap_children() without deadlocking on itself.
        self._lock = threading.RLock()
        self._accept_thread: Optional[threading.Thread] = None
        self._feedback_queue: queue.Queue = queue.Queue()
        self._shutdown = False
        # Phase 4 placement snapshot: immutable tuple rebuilt under
        # _lock after every tree mutation. Read-side is lock-free —
        # callers (ArenaOwnerActor.zygote_score) read the attribute,
        # get either the pre- or post-mutation snapshot, never a
        # torn state. Placement tolerates microsecond staleness.
        self._tree_snapshot: tuple[NodeSummary, ...] = ()

    @property
    def socket_path(self) -> str:
        return self._socket_path

    def start_server(self) -> None:
        """Create the Unix domain socket server for node registration."""
        self._server_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            os.unlink(self._socket_path)
        except FileNotFoundError:
            pass
        self._server_sock.bind(self._socket_path)
        self._server_sock.listen(32)
        self._server_sock.setblocking(False)

    def start_accept_thread(self) -> None:
        """Start background thread to accept node registrations."""
        self._accept_thread = threading.Thread(
            target=self._accept_loop, daemon=True,
            name="zygote-accept",
        )
        self._accept_thread.start()

    def _accept_loop(self) -> None:
        """Unified loop: accept registrations + process feedback queue."""
        assert self._server_sock is not None
        while not self._shutdown:
            try:
                # Wait for socket activity or 1s timeout
                readable, _, _ = sel.select(
                    [self._server_sock], [], [], 1.0,
                )

                # Drain all pending registrations
                if readable:
                    while True:
                        try:
                            conn, _ = self._server_sock.accept()
                            self._handle_registration(conn)
                        except BlockingIOError:
                            break

                # Drain all pending feedback
                while not self._feedback_queue.empty():
                    try:
                        item = self._feedback_queue.get_nowait()
                        # Queue item is (declared, discovered). Older
                        # callers that pushed a plain list still work
                        # — we treat them as 'declared only'.
                        if isinstance(item, tuple) and len(item) == 2:
                            declared, discovered = item
                        else:
                            declared, discovered = item, []
                        self.grow_from_feedback(declared, discovered)
                    except Exception:
                        logger.warning("Feedback processing failed", exc_info=True)

            except Exception:
                if not self._shutdown:
                    logger.debug("Accept loop error", exc_info=True)

    def _handle_registration(self, conn: socket.socket) -> None:
        """Register a single node from its socket connection."""
        try:
            msg = _recv_msg(conn, timeout=10.0)
        except Exception:
            conn.close()
            return
        if msg.get("type") != "register":
            conn.close()
            return
        pid = msg["pid"]
        packages = frozenset(msg["packages"])
        parent_pid = msg.get("parent_pid")
        # Unified extra keys: module ("peft") + class ("transformers:AutoModelForCausalLM")
        extra_keys_list = msg.get("extra_keys", [])
        if extra_keys_list:
            # Feedback-created node: use explicit keys
            base_extra = self._base_node.extra_packages if self._base_node else frozenset()
            extra = base_extra | frozenset(extra_keys_list)
        else:
            # Base node or legacy: derive from module diff
            base_pkgs = (
                self._base_node.packages if self._base_node
                else frozenset()
            )
            extra = frozenset(packages - base_pkgs)
        node = ZygoteNodeInfo(
            pid=pid,
            packages=packages,
            extra_packages=extra,
            accessed_classes=frozenset(),
            conn=conn,
            parent_pid=parent_pid,
        )
        with self._lock:
            self._nodes[pid] = node
            if parent_pid and parent_pid in self._nodes:
                self._nodes[parent_pid].children_pids.append(pid)
            if self._base_node is None:
                self._base_node = node
                node.extra_packages = frozenset()
            self._rebuild_snapshot_locked()
        # L1 — node-tree growth event (a new fork registered itself).
        # Default-off because a busy zygote tree fires this often;
        # depth 2 under [SPAWN] (added in a follow-up).
        dlog(
            level=1, depth=2, tag="TREE",
            msg=f"node-registered pid={pid} extra={sorted(extra)}",
        )

    def accept_registration(self, timeout: float = 30.0) -> ZygoteNodeInfo:
        """Accept a node connection and register it in the tree."""
        assert self._server_sock is not None
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            remaining = max(0.1, deadline - time.monotonic())
            readable, _, _ = sel.select([self._server_sock], [], [], min(remaining, 0.5))
            if self._server_sock in readable:
                conn, _ = self._server_sock.accept()
                msg = _recv_msg(conn, timeout=5.0)
                if msg.get("type") != "register":
                    conn.close()
                    continue

                pid = msg["pid"]
                packages = frozenset(msg["packages"])
                parent_pid = msg.get("parent_pid")

                # Compute extra_packages relative to base
                base_pkgs = self._base_node.packages if self._base_node else frozenset()
                extra = packages - base_pkgs

                node = ZygoteNodeInfo(
                    pid=pid,
                    packages=packages,
                    extra_packages=extra,
                    accessed_classes=frozenset(),
                    conn=conn,
                    parent_pid=parent_pid,
                )

                with self._lock:
                    self._nodes[pid] = node
                    if parent_pid and parent_pid in self._nodes:
                        self._nodes[parent_pid].children_pids.append(pid)
                    if self._base_node is None:
                        self._base_node = node
                        node.extra_packages = frozenset()
                    self._rebuild_snapshot_locked()

                logger.info(
                    "Node registered: pid=%d packages=%s parent=%s",
                    pid, sorted(packages), parent_pid,
                )
                return node

        raise TimeoutError("No node registered within timeout")

    def _select_locked(
        self, required_extra: frozenset
    ) -> ZygoteNodeInfo:
        """Pick the best matching node. MUST be called with _lock held.

        Module keys (no ":") must be a strict subset of required_extra.
        Class keys ("mod:cls") are matched by overlap — more overlap is
        better since extra class init is harmless (COW memory).
        """
        best = self._base_node
        assert best is not None, "No base node registered"
        best_overlap = 0
        req_modules = frozenset(
            k for k in required_extra if ":" not in k
        )
        for node in self._nodes.values():
            node_modules = frozenset(
                k for k in node.extra_packages if ":" not in k
            )
            if node_modules <= req_modules:
                overlap = len(node.extra_packages & required_extra)
                if overlap > best_overlap or (
                    overlap == best_overlap
                    and len(node.extra_packages)
                    > len(best.extra_packages)
                ):
                    best = node
                    best_overlap = overlap
        return best

    @contextmanager
    def _provision_slot(self, required_extra: frozenset):
        """Atomically pick a node and reserve a provision slot on it.

        Increments node.pending_provisions under _lock so a concurrent
        evict_idle_nodes() will see the node as busy and skip it. The
        slot is released on context exit (success or exception).

        Yields the chosen ZygoteNodeInfo. Caller does socket I/O on
        node.conn outside _lock but inside this slot.
        """
        with self._lock:
            node = self._select_locked(required_extra)
            node.pending_provisions += 1
        try:
            yield node
        finally:
            with self._lock:
                node.pending_provisions = max(
                    0, node.pending_provisions - 1
                )

    def select(self, required_extra: frozenset) -> ZygoteNodeInfo:
        """Lock-free wrapper around _select_locked.

        Kept for read-only callers (status, tests). Production code that
        will then talk to node.conn MUST use _provision_slot instead so
        the node cannot be evicted out from under the I/O.
        """
        with self._lock:
            return self._select_locked(required_extra)

    # ------------------------------------------------------------------
    # Phase 4: placement-facing tree snapshot (lock-free read)
    # ------------------------------------------------------------------

    def _rebuild_snapshot_locked(self) -> None:
        """Rebuild the placement snapshot from current node state.

        MUST be called with _lock held. Cheap: N items, tuple/frozenset
        construction only, no I/O. Called after every self._nodes
        mutation so readers see a stable post-change view on their
        very next read.
        """
        self._tree_snapshot = tuple(
            NodeSummary(pid=n.pid, extra_packages=n.extra_packages)
            for n in self._nodes.values()
        )

    def get_tree_snapshot(self) -> tuple[NodeSummary, ...]:
        """Return the placement-visible snapshot of this tree.

        Lock-free. Reads a single attribute holding an immutable tuple
        — Python guarantees torn-read-free for reference assignment,
        so a concurrent ``_rebuild_snapshot_locked`` call can only
        swap in a new tuple; the reader gets either the old or new
        one atomically.
        """
        return self._tree_snapshot

    def provision(
        self,
        required_packages: list,
        device: str,
        port: int,
        session_id: str,
        container_name: str,
        data_mounts: list | None = None,
        host_id: str = "default",
    ) -> tuple[int, int, bool]:
        """Full SOCK provisioning: select → maybe create node → fork worker.

        Returns (worker_pid, node_package_count, node_created).
        """
        required = frozenset(required_packages)
        # Match on extra packages (beyond base)
        with self._lock:
            base_pkgs = (
                self._base_node.packages
                if self._base_node else frozenset()
            )
        required_extra = required - base_pkgs

        # _provision_slot reserves the node so it cannot be evicted
        # while we do socket I/O below; conn_lock serializes that I/O
        # against feedback / shutdown that may target the same node.
        with self._provision_slot(required_extra) as node:
            missing = required_extra - node.extra_packages
            # L1 — provisioning decision (which tree node was picked
            # for this spawn). Default-off because every spawn fires
            # one; surface at L1 when debugging "why did spawn pick
            # the wrong node?".
            dlog(
                level=1, depth=2, tag="TREE",
                msg=(
                    f"provision required_extra="
                    f"{sorted(required_extra)} selected={node.pid} "
                    f"extra={sorted(node.extra_packages)} "
                    f"missing={sorted(missing)}"
                ),
            )
            node_created = False

            if missing:
                logger.info(
                    "Provision miss: best=%d (%d pkgs), missing=%s "
                    "(worker will import)",
                    node.pid, len(node.packages), sorted(missing),
                )

            with self._lock:
                node.use_count += 1
                node.last_used = time.time()

            with node.conn_lock:
                _send_msg(node.conn, {
                    "cmd": "fork_worker",
                    "device": device,
                    "port": port,
                    "session_id": session_id,
                    "container_name": container_name,
                    "data_mounts": data_mounts or [],
                    "node_packages": len(node.packages),
                    "node_created": node_created,
                    "host_id": host_id,
                })
                resp = _recv_msg(node.conn, timeout=10.0)
            worker_pid = resp["pid"]

            worker = WorkerInfo(
                pid=worker_pid,
                port=port,
                device=device,
                session_id=session_id,
                container_name=container_name,
                node_pid=node.pid,
            )
            with self._lock:
                self._workers[worker_pid] = worker
                node.workers[worker_pid] = worker

            node_pkg_count = len(node.packages)
            logger.info(
                "Worker spawned: pid=%d port=%d device=%s "
                "from_node=%d (%d pkgs) created=%s",
                worker_pid, port, device, node.pid,
                node_pkg_count, node_created,
            )
            return worker_pid, node_pkg_count, node_created

    def kill_worker(self, pid: int) -> bool:
        """Send SIGTERM to a worker."""
        try:
            os.kill(pid, signal.SIGTERM)
            logger.info("Sent SIGTERM to worker pid=%d", pid)
            return True
        except ProcessLookupError:
            logger.warning("Worker pid=%d already gone", pid)
            return False
        except Exception:
            logger.exception("Failed to kill worker pid=%d", pid)
            return False
        finally:
            with self._lock:
                worker = self._workers.pop(pid, None)
                if worker and worker.node_pid in self._nodes:
                    self._nodes[worker.node_pid].workers.pop(pid, None)

    def evict_idle_nodes(self) -> list:
        """Evict idle leaf nodes (TTL + max count). Never evicts base."""
        evicted = []
        now = time.time()

        # Phase 1 (locked): pick eviction targets and remove them from
        # internal indexes so concurrent provision()/grow_from_feedback()
        # can no longer pick them. We do NOT do socket I/O here — that
        # would block other lock holders.
        targets: list[tuple[float, ZygoteNodeInfo]] = []
        with self._lock:
            if len(self._nodes) <= 1:
                return evicted

            # Candidates: leaf nodes (no children), not base, no active
            # workers, and no in-flight provision reservation.
            candidates = []
            for node in self._nodes.values():
                if node == self._base_node:
                    continue
                if node.children_pids:
                    continue  # not a leaf
                if node.workers:
                    continue  # has active workers
                if node.pending_provisions:
                    continue  # in-flight provision; let it finish
                idle_s = now - node.last_used
                candidates.append((idle_s, node))

            candidates.sort(key=lambda x: -x[0])  # most idle first
            any_evicted = False
            for idle_s, node in candidates:
                should_evict = (
                    idle_s > IDLE_TIMEOUT_S
                    or len(self._nodes) > MAX_ZYGOTE_NODES
                )
                if not should_evict:
                    break
                if node.parent_pid and node.parent_pid in self._nodes:
                    parent = self._nodes[node.parent_pid]
                    if node.pid in parent.children_pids:
                        parent.children_pids.remove(node.pid)
                del self._nodes[node.pid]
                targets.append((idle_s, node))
                evicted.append(node.pid)
                any_evicted = True
            if any_evicted:
                self._rebuild_snapshot_locked()

        # Phase 2 (lock-free): tell each evicted node to shut down. Use
        # conn_lock so we don't tear down a socket mid-way through some
        # other thread's send/recv on the same node — even though the
        # node is no longer in self._nodes, an in-flight slot reference
        # may still be using it for a few microseconds.
        for idle_s, node in targets:
            with node.conn_lock:
                try:
                    _send_msg(node.conn, {"cmd": "shutdown"})
                except (BrokenPipeError, OSError):
                    pass
                try:
                    node.conn.close()
                except OSError:
                    pass
            try:
                os.kill(node.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            logger.info(
                "Evicted node: pid=%d idle=%.0fs packages=%s",
                node.pid, idle_s, sorted(node.packages),
            )

        return evicted

    @staticmethod
    def _build_keys(
        declared: list[tuple[str, str]],
        discovered: list[tuple[str, str]] | None = None,
    ) -> frozenset:
        """Build unified key set from (module, class) tuples.

        Two channels apply different rules:
          - declared (from the cell's static AST analysis): both the
            bare module key AND the ``module:class`` key are emitted —
            a sibling cell that does the same ``from X import Y`` will
            strict-subset-match on the bare key.
          - discovered (from runtime ``find_class`` feedback): only the
            ``module:class`` key is emitted. The bare module would
            survive the strict-subset filter (it's not in any user's
            declared required) and reject otherwise-perfect nodes. The
            actual module is still imported in Phase 1 via the
            ``class_imports`` path inside ``grow_from_feedback`` — the
            omission only affects the node's outward capability claim.
        """
        keys: set[str] = set()
        for mod, cls in declared:
            keys.add(mod)
            if cls:
                keys.add(f"{mod}:{cls}")
        for mod, cls in (discovered or []):
            if cls:
                keys.add(f"{mod}:{cls}")
            else:
                # Plain `import X` somehow surfaced via discovery; fall
                # back to declared-style behaviour.
                keys.add(mod)
        return frozenset(keys)

    def grow_from_feedback(
        self,
        declared_packages: list[tuple[str, str]],
        discovered_packages: list[tuple[str, str]] | None = None,
    ) -> int | None:
        """Grow a new node from worker-reported packages.

        ``declared_packages`` come from the cell's static AST imports
        (bare + class keys emitted). ``discovered_packages`` come from
        runtime ``find_class`` slow path (class keys only) — see
        ``_build_keys``.
        """
        if not declared_packages and not discovered_packages:
            return None
        reported_keys = self._build_keys(declared_packages,
                                          discovered_packages)
        # Subtract base's full package set (modules), consistent with provision
        base_pkgs = self._base_node.packages if self._base_node else frozenset()
        reported_extra = reported_keys - base_pkgs
        if not reported_extra:
            return None

        with self._lock:
            for node in self._nodes.values():
                if reported_extra <= node.extra_packages:
                    return None
            if len(self._nodes) >= MAX_ZYGOTE_NODES:
                # L1 — feedback skipped because tree is at capacity.
                # Worth surfacing because it explains why a missing
                # package didn't trigger a node grow.
                dlog(
                    level=1, depth=2, tag="TREE",
                    msg=f"feedback at-max-nodes={MAX_ZYGOTE_NODES} skip",
                )
                return None
            best = self._base_node
            assert best is not None
            for node in self._nodes.values():
                if node.extra_packages <= reported_extra:
                    if len(node.extra_packages) > len(best.extra_packages):
                        best = node

        missing = reported_extra - best.extra_packages
        if not missing:
            return None

        # Split missing into module-level and class-level for the create_zygote
        # command. Phase 1 needs to actually import the module behind each
        # class key — discovered class keys don't emit a bare key in
        # _build_keys, so we derive their modules from missing_classes
        # before sending. (Bare keys explicitly in missing already cover
        # declared plain-import paths.)
        missing_classes = [
            [k.split(":", 1)[0], k.split(":", 1)[1]]
            for k in missing if ":" in k
        ]
        missing_modules = sorted(
            {k for k in missing if ":" not in k}
            | {m for m, _ in missing_classes}
        )

        # L1 — feedback growth decision (which existing node we're
        # forking from + what extras to pre-import).
        dlog(
            level=1, depth=2, tag="TREE",
            msg=f"feedback grow-from={best.pid} +{sorted(missing)}",
        )
        try:
            with best.conn_lock:
                _send_msg(best.conn, {
                    "cmd": "create_zygote",
                    "extra_packages": missing_modules,
                    "parent_pid": best.pid,
                    "class_imports": missing_classes,
                    "extra_keys": sorted(reported_extra),
                })
                resp = _recv_msg(best.conn, timeout=60.0)
            if not resp.get("ok"):
                logger.warning(
                    "Feedback: create_zygote failed: %s", resp,
                )
                return None
            child_pid = resp.get("child_pid")
            # L1 — feedback fork completed; child_pid is the new node.
            dlog(
                level=1, depth=2, tag="TREE",
                msg=(
                    f"feedback node-fork-started "
                    f"child_pid={child_pid}"
                ),
            )
            return child_pid
        except Exception:
            logger.warning(
                "Feedback: failed to grow tree", exc_info=True,
            )
            return None

    def reap_children(self) -> list:
        """Reap zombie child processes. Returns reaped PIDs."""
        reaped = []
        while True:
            try:
                pid, status = os.waitpid(-1, os.WNOHANG)
                if pid == 0:
                    break
                reaped.append(pid)
                with self._lock:
                    # Check if it's a worker
                    worker = self._workers.pop(pid, None)
                    if worker and worker.node_pid in self._nodes:
                        self._nodes[worker.node_pid].workers.pop(pid, None)
                    # Check if it's a node
                    node = self._nodes.pop(pid, None)
                    if node:
                        # Reparent children to node's parent
                        for child_pid in node.children_pids:
                            if child_pid in self._nodes:
                                self._nodes[child_pid].parent_pid = node.parent_pid
                                if node.parent_pid and node.parent_pid in self._nodes:
                                    self._nodes[node.parent_pid].children_pids.append(child_pid)
                        if node.parent_pid and node.parent_pid in self._nodes:
                            parent = self._nodes[node.parent_pid]
                            if pid in parent.children_pids:
                                parent.children_pids.remove(pid)
                        try:
                            node.conn.close()
                        except OSError:
                            pass
                        # Phase 4: node removed — refresh placement snapshot.
                        self._rebuild_snapshot_locked()

                exit_code = os.WEXITSTATUS(status) if os.WIFEXITED(status) else -1
                sig = os.WTERMSIG(status) if os.WIFSIGNALED(status) else 0
                logger.info(
                    "Reaped child: pid=%d exit_code=%d signal=%d",
                    pid, exit_code, sig,
                )
            except ChildProcessError:
                break
        return reaped

    def get_status(self) -> dict:
        """Return tree status for the /status endpoint."""
        with self._lock:
            nodes = {}
            for pid, node in self._nodes.items():
                nodes[str(pid)] = {
                    "packages": sorted(node.packages),
                    "extra_packages": sorted(node.extra_packages),
                    "parent_pid": node.parent_pid,
                    "children_pids": node.children_pids[:],
                    "use_count": node.use_count,
                    "last_used": node.last_used,
                    "idle_s": time.time() - node.last_used,
                    "worker_count": len(node.workers),
                }
            workers = {}
            for pid, w in self._workers.items():
                workers[str(pid)] = {
                    "port": w.port,
                    "device": w.device,
                    "session_id": w.session_id,
                    "container_name": w.container_name,
                    "node_pid": w.node_pid,
                    "uptime_s": time.time() - w.started_at,
                }
            return {
                "tree_size": len(self._nodes),
                "worker_count": len(self._workers),
                "nodes": nodes,
                "workers": workers,
            }

    def shutdown(self) -> None:
        """Shutdown all nodes and workers."""
        with self._lock:
            worker_pids = list(self._workers.keys())
        for pid in worker_pids:
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

        # Wait (bounded) for workers to finish their SIGTERM cleanup
        # (uvicorn drain + _perform_shutdown releasing device/port).
        # This runs as PID 1 is exiting; the moment we return and the
        # process dies, container teardown SIGKILLs everything left in
        # the pid namespace — an unbounded exit here would cut workers
        # off mid-cleanup. Worker zombies are reaped by their parent
        # node's 1s select loop, so pid-existence polling converges.
        grace = float(
            os.getenv("LOOSELEAF_ZYGOTE_SHUTDOWN_GRACE_SECONDS", "30")
        )
        deadline = time.time() + grace
        remaining = list(worker_pids)
        while remaining and time.time() < deadline:
            time.sleep(0.2)
            still = []
            for pid in remaining:
                try:
                    os.kill(pid, 0)
                    still.append(pid)
                except ProcessLookupError:
                    pass
            remaining = still
        if remaining:
            logger.warning(
                "Zygote shutdown: %d workers still alive after %.0fs "
                "grace; SIGKILL: %s", len(remaining), grace, remaining,
            )
            for pid in remaining:
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass

        # Shutdown nodes (lock-free phase: drop the index first so no
        # one else picks them, then talk to each conn under its own
        # conn_lock to avoid colliding with any in-flight slot).
        nodes_to_close: list[ZygoteNodeInfo] = []
        with self._lock:
            nodes_to_close = list(self._nodes.values())
            self._nodes.clear()
        for node in nodes_to_close:
            with node.conn_lock:
                try:
                    _send_msg(node.conn, {"cmd": "shutdown"})
                except (BrokenPipeError, OSError):
                    pass
                try:
                    node.conn.close()
                except OSError:
                    pass
            try:
                os.kill(node.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

        if self._server_sock:
            self._server_sock.close()
        try:
            os.unlink(self._socket_path)
        except (FileNotFoundError, OSError):
            pass


# Module-level tree instance (initialized in main())
_TREE: Optional[ZygoteTree] = None


# ---------------------------------------------------------------------------
# Control Plane (FastAPI, runs in root process)
# ---------------------------------------------------------------------------


_ZYGOTE_REDIS_CLIENT: Any = None


def _get_zygote_redis_client() -> Any:
    """Lazily create a Redis client for control-plane session bookkeeping.

    Used by ``/report_packages`` to SADD into
    ``looseleaf:session:{sid}:cumul_imports``. The dispatcher SMEMBERS this
    set when computing the augmented required_extra for selection — see
    dispatcher.py ``_dispatch_gpu_cell`` around the
    ``set_required_packages`` call.

    Returns ``None`` if the redis package isn't installed or env vars
    point at an unreachable server — callers must treat the result as
    best-effort.
    """
    global _ZYGOTE_REDIS_CLIENT
    if _ZYGOTE_REDIS_CLIENT is not None:
        return _ZYGOTE_REDIS_CLIENT
    try:
        import redis as _redis_mod
    except ImportError:
        return None
    from looseleaf_backend._redis import client_from_env

    _ZYGOTE_REDIS_CLIENT = client_from_env()
    return _ZYGOTE_REDIS_CLIENT


def create_control_app(tree: ZygoteTree) -> Any:
    """Create the zygote control plane FastAPI app."""
    try:
        from fastapi import FastAPI, HTTPException
        from pydantic import BaseModel
    except ImportError as exc:
        raise RuntimeError(
            "fastapi and pydantic required for zygote control plane"
        ) from exc

    app = FastAPI(title="Marimo Zygote Tree Control Plane")

    class SpawnRequest(BaseModel):
        device: str = "0"
        port: int = 9000
        session_id: str = ""
        container_name: str = ""
        required_packages: list = []  # packages needed by this cell
        data_mounts: list = []  # [[host_path, container_path], ...]
        # Cross-machine: which host this worker runs on. Empty string
        # means "use the zygote process's own LOOSELEAF_HOST_ID".
        # Callers on the same host as the zygote can leave this blank.
        host_id: str = ""

    class KillRequest(BaseModel):
        pid: int

    class ScoreRequest(BaseModel):
        """Phase 4 placement probe: ``required_packages`` is the full
        key set the session's cell needs (module names + ``mod:cls``
        class keys). Server responds with the best-node score."""
        required_packages: list[str] = []

    import asyncio

    @app.get("/health")
    async def health():
        return {
            "ok": True,
            "pid": os.getpid(),
            "tree_size": len(tree._nodes),
            "active_workers": len(tree._workers),
        }

    @app.get("/status")
    async def status():
        tree.reap_children()
        tree.evict_idle_nodes()
        return {"ok": True, "zygote_pid": os.getpid(), **tree.get_status()}

    @app.post("/zygote_score")
    async def zygote_score(body: ScoreRequest):
        """Phase 4 placement-facing: return the best (overlap, total)
        score across this host's zygote nodes that pass the module
        subset filter. Lock-free snapshot read (microsecond staleness
        acceptable — placement is advisory)."""
        required = frozenset(body.required_packages)
        req_modules = frozenset(k for k in required if ":" not in k)
        best_overlap = 0
        best_total = 0
        for summary in tree.get_tree_snapshot():
            node_modules = frozenset(
                k for k in summary.extra_packages if ":" not in k
            )
            if node_modules <= req_modules:
                overlap = len(summary.extra_packages & required)
                total = len(summary.extra_packages)
                if overlap > best_overlap or (
                    overlap == best_overlap and total > best_total
                ):
                    best_overlap = overlap
                    best_total = total
        return {
            "ok": True,
            "overlap": best_overlap,
            "total": best_total,
            "nodes": len(tree.get_tree_snapshot()),
        }

    @app.post("/spawn")
    async def spawn(body: SpawnRequest):
        tree.reap_children()

        name = body.container_name or f"looseleaf-zygote-{int(time.time() * 1000)}"

        # If no required_packages specified, use base node's packages
        # (backward compatible with old fat-root behavior)
        required = body.required_packages
        if not required and tree._base_node:
            required = list(tree._base_node.packages)

        # L0 — top-level spawn boundary. depth 0 because [SPAWN] is
        # the natural parent of [PROVISION], [FORK], [WORKER] events
        # that follow. This is the entry log per /spawn HTTP request.
        dlog(
            level=0, depth=0, tag="SPAWN",
            msg=f"required_packages={sorted(required)}",
        )

        try:
            worker_pid, node_pkg_count, node_created = tree.provision(
                required_packages=required,
                device=body.device,
                port=body.port,
                session_id=body.session_id,
                container_name=name,
                data_mounts=body.data_mounts,
                host_id=body.host_id,
            )
            return {
                "ok": True,
                "pid": worker_pid,
                "port": body.port,
                "device": body.device,
                "container_name": name,
                "node_packages": node_pkg_count,
                "node_created": node_created,
            }
        except Exception as exc:
            logger.exception("Provision failed")
            raise HTTPException(status_code=500, detail=str(exc))

    class ReportPackagesRequest(BaseModel):
        packages: list = []                 # declared [[module, class], ...]
        discovered_packages: list = []      # runtime-discovered [[module, class], ...]
        session_id: str = ""                # for session-cumulative SADD

    @app.post("/report_packages")
    async def report_packages(body: ReportPackagesRequest):
        """Receive package report from worker, queue for tree growth.

        Two channels with different key-set semantics in the tree:
          - ``packages``: declared imports — bare module + class key both
            join the new node's claim, so spawns of cells with the same
            declared imports hit strict-subset.
          - ``discovered_packages``: find_class-discovered transitive
            classes — only the class key joins the claim; the bare
            module is still Phase-1 imported via the class_imports path
            so selection's strict-subset rule isn't tripped by a
            transitive module the user never typed.

        Also SADDs the same keys into ``looseleaf:session:{sid}:cumul_imports``
        so dispatcher can augment subsequent provisions' required_extra
        with the session's full import history — fixes the strict-subset
        rejection of a perfectly-fit node when the current cell's
        ref_imports happen to be a subset of an earlier cell's declared
        bare modules (DAG closure breaks on private vars).
        """
        declared = [
            (p[0], p[1] if len(p) > 1 else "")
            for p in body.packages
        ]
        discovered = [
            (p[0], p[1] if len(p) > 1 else "")
            for p in body.discovered_packages
        ]
        # Tuple of (declared, discovered) into the queue; accept loop
        # unwraps and routes to grow_from_feedback.
        tree._feedback_queue.put((declared, discovered))

        # Session-cumulative SADD. Same key set the tree node will claim
        # (so dispatcher's SMEMBERS view matches what selection compares
        # against). Best-effort: Redis hiccups must not break the ship.
        if body.session_id:
            try:
                keys = tree._build_keys(declared, discovered)
                if keys:
                    _client = _get_zygote_redis_client()
                    if _client is not None:
                        _client.sadd(
                            f"looseleaf:session:{body.session_id}:cumul_imports",
                            *keys,
                        )
            except Exception:
                pass  # non-fatal; first-cell-of-next-cell will pay cold

        return {
            "ok": True,
            "received_declared": len(declared),
            "received_discovered": len(discovered),
        }

    @app.post("/kill")
    async def kill(body: KillRequest):
        tree.reap_children()
        success = tree.kill_worker(body.pid)
        return {"ok": success, "pid": body.pid}

    # Background tasks
    import asyncio

    async def _maintenance_loop():
        while True:
            await asyncio.sleep(10)
            tree.reap_children()
            tree.evict_idle_nodes()

    _background_tasks: set = set()

    @app.on_event("startup")
    async def _on_startup():
        task = asyncio.create_task(_maintenance_loop())
        _background_tasks.add(task)
        task.add_done_callback(_background_tasks.discard)
        logger.info("Zygote tree control plane started on PID %d", os.getpid())

    def _sigchld_handler(signum, frame):
        tree.reap_children()

    signal.signal(signal.SIGCHLD, _sigchld_handler)

    return app


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """Zygote tree entry point.

    1. Set env vars (CUDA disabled, single-threaded BLAS)
    2. Create Unix socket + tree manager
    3. Fork base zygote node (imports base packages)
    4. Start uvicorn control plane
    """
    global _TREE

    control_port = int(os.getenv("LOOSELEAF_ZYGOTE_PORT", "8999"))

    # MUST be set before any torch import in children
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    # IPython history/config dir must be writable (workers run as an
    # unprivileged uid with HOME=/tmp); a per-process tmpfs dir avoids any
    # sqlite/config write to a read-only image path. matplotlib inline
    # backend for %matplotlib inline in a headless worker.
    os.environ.setdefault("IPYTHONDIR", "/tmp/looseleaf_ipython")
    os.environ.setdefault("MPLBACKEND", "module://matplotlib_inline.backend_inline")
    try:
        os.makedirs(os.environ["IPYTHONDIR"], exist_ok=True)
    except Exception:
        pass
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

    # Workers need this to POST /report_packages back for tree growth
    # feedback. MUST be set BEFORE the base node fork below — base node
    # (and its forked workers) inherit env at fork time, so a setdefault
    # later in this function only affects the root process. Without this,
    # _report_packages_to_tree silently early-returns on every worker
    # because os.getenv returns None, and the zygote tree never learns
    # from feedback.
    os.environ.setdefault(
        "LOOSELEAF_ZYGOTE_URL",
        f"http://{os.getenv('HOSTNAME', 'localhost')}:{control_port}",
    )

    # Mount the shared package pool into sys.path BEFORE forking. Children
    # inherit sys.path, so zygote nodes can import pool-provided packages.
    from looseleaf_backend.package_layer import mount_package_pool

    mounted = mount_package_pool()
    if mounted:
        logger.info("Mounted package pool: %s", mounted)

    # Determine base packages: defaults plus any additive deployment extras.
    base_packages = _resolve_base_packages()

    # Create tree
    socket_path = f"/tmp/zygote_tree_{os.getpid()}.sock"
    _TREE = ZygoteTree(socket_path)
    _TREE.start_server()

    logger.info("=== Phase 1: Forking base zygote node ===")
    logger.info("Base packages: %s", base_packages)

    # Fork base zygote node — child imports packages, parent continues
    base_pid = os.fork()
    if base_pid == 0:
        # Child: become the base zygote node.
        # Install the CUDA sentinel for the same reason as create_zygote:
        # base packages run with CUDA_VISIBLE_DEVICES="", so any package
        # whose import probes torch.cuda.* would cache a wrong value
        # (e.g. is_available() == False, BNB_BACKEND="CPU"). That cached
        # value would COW into every worker forked off this node. Sentinel
        # rejects such packages loudly; rejected ones are evicted and the
        # worker will cold-import them post-fork.
        _base_cuda_mocks = _install_cuda_sentinel()
        loaded = []
        rejected_base: list[tuple[str, str]] = []
        t0 = time.perf_counter()
        for pkg in base_packages:
            try:
                __import__(pkg)
                loaded.append(pkg)
            except _CudaInImportError as e:
                evicted = _evict_package_modules(pkg)
                rejected_base.append((pkg, e.api))
                logger.warning(
                    "Base node: package %s probed torch.cuda.%s during "
                    "import (evicted %d modules; worker will cold-import)",
                    pkg, e.api, evicted,
                )
            except ImportError:
                pass
            except Exception:
                logger.warning("Base node: failed to import %s",
                               pkg, exc_info=True)
        elapsed = time.perf_counter() - t0
        # Restore real cuda APIs before the node enters its main loop.
        _restore_cuda_sentinel(_base_cuda_mocks)
        logger.info(
            "Base node %d: loaded %d/%d packages in %.2fs (rejected: %s)",
            os.getpid(), len(loaded), len(base_packages), elapsed,
            [p for p, _ in rejected_base] or "none",
        )

        # Sentinel catches python-level torch.cuda.* probes; bad_fork
        # catches native cuInit through other paths (e.g. raw libcuda
        # dlopen). If that fired, the whole tree is unusable - abort.
        if "torch" in sys.modules:
            import torch
            # L2 — base-node CUDA state, one-time at container start.
            # Default-off because this is debug for "did the base
            # node leak CUDA state into the tree?" rather than
            # routine info.
            dlog(
                level=2, depth=0, tag="BASE-CUDA-DEBUG",
                msg=(
                    f"_initialized={torch.cuda._initialized} "
                    f"_is_in_bad_fork={torch.cuda._is_in_bad_fork()} "
                    f"peft_loaded={'peft' in sys.modules} "
                    f"bnb_loaded={'bitsandbytes' in sys.modules}"
                ),
            )
            assert not torch.cuda._initialized, (
                "CUDA initialized in base node!"
            )
            assert not torch.cuda._is_in_bad_fork(), (
                "CUDA contaminated base node via non-sentinel path!"
            )

        non_daemon = [
            t for t in threading.enumerate()
            if t != threading.main_thread() and not t.daemon
        ]
        if non_daemon:
            logger.warning(
                "Base node: non-daemon threads: %s",
                [t.name for t in non_daemon],
            )

        # Forbidden modules (must only be imported post-fork in workers).
        # When run via `python -m`, __init__.py may have imported some of
        # these — purge them so workers get fresh singletons after fork.
        _forbidden = [
            "looseleaf_backend.runtime",
            "looseleaf_backend.checkpoint",
            "looseleaf_backend.gpu_worker",
            "looseleaf_backend.eval_stats",
            "looseleaf_backend.package_layer",
        ]
        for mod in _forbidden:
            if mod in sys.modules:
                logger.warning(
                    "Base node: purging inherited module %s from sys.modules",
                    mod,
                )
                del sys.modules[mod]

        # Freeze GC: move all imported objects to the permanent generation.
        # After fork, children's GC will only scan their own objects, not
        # the ~500K inherited objects from package imports.  Without this,
        # a gen2 collection in a child scans all inherited COW pages,
        # costing ~500ms per collection.
        import gc as _gc
        _gc.collect()
        _gc.freeze()

        # Enter node loop
        packages = frozenset(loaded)
        _zygote_node_main(socket_path, packages, parent_pid=None)
        os._exit(0)

    # Parent: wait for base node to register
    logger.info("Waiting for base node (pid=%d) to register...", base_pid)
    base_node = _TREE.accept_registration(timeout=120.0)
    logger.info(
        "Base node registered: pid=%d, %d packages: %s",
        base_node.pid, len(base_node.packages), sorted(base_node.packages),
    )

    # Start background accept thread for dynamic node registrations
    _TREE.start_accept_thread()

    # Start control plane
    logger.info(
        "=== Phase 2: Starting control plane on :%d ===", control_port,
    )
    app = create_control_app(_TREE)

    # Cross-machine: start a HostAgent so this GPU host advertises its
    # liveness + zygote URL to the cluster-wide Redis. Best-effort: if
    # Redis is misconfigured, log and continue — the zygote is still
    # usable via the static cluster config fallback.
    host_agent = None
    try:
        from looseleaf_backend.host_agent import (
            HostAgent,
            agent_from_env,
        )
        from looseleaf_backend._redis import client_from_env

        _client = client_from_env()
        # LOOSELEAF_ZYGOTE_URL was already set up before the base
        # node fork above (so workers can use it). Don't re-setdefault
        # here — by this point the parent process already has it.
        host_agent = agent_from_env(_client)
        host_agent.start_background_thread()
        logger.info(
            "HostAgent started (host_id=%s, zygote=%s)",
            os.getenv("LOOSELEAF_HOST_ID", "default"),
            os.getenv("LOOSELEAF_ZYGOTE_URL"),
        )
    except Exception:
        logger.warning("HostAgent could not start", exc_info=True)

    import uvicorn
    try:
        uvicorn.run(
            app, host="0.0.0.0", port=control_port,
            log_level="info", access_log=False,
        )
    finally:
        logger.info("Shutting down zygote tree...")
        if host_agent is not None:
            host_agent.stop()
        _TREE.shutdown()


# For `uvicorn looseleaf_backend.zygote:app` (not recommended,
# use `python looseleaf_backend/zygote.py` instead)
def _create_module_level_app():
    """Lazy app creation for uvicorn module-level import."""
    # This path doesn't fork the base node — use main() instead
    socket_path = f"/tmp/zygote_tree_{os.getpid()}.sock"
    tree = ZygoteTree(socket_path)
    return create_control_app(tree)


if __name__ == "__main__":
    main()
else:
    # Only create module-level app when imported (e.g., by uvicorn)
    app = _create_module_level_app()
