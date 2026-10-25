"""Stage A2 surface pins (docs/design/06 §3): one save path, no async
commit, no flush barriers, no manifest promotion. These are cheap
"the deleted thing stays deleted" checks."""
from __future__ import annotations

import importlib
import inspect

import pytest


@pytest.mark.parametrize("mod", [
    "looseleaf_backend.commit_client",
    "looseleaf_backend.async_commit_worker",
    "looseleaf_backend.async_commit_launcher",
    "looseleaf_backend.async_commit_config",
    "looseleaf_backend.shm_arena",
])
def test_async_commit_modules_are_gone(mod: str) -> None:
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(mod)


def test_dispatcher_has_no_flush_or_promotion() -> None:
    import looseleaf_backend.dispatcher as d
    for name in ("_flush_cpu_before_gpu", "_flush_gpu_before_cpu",
                 "_check_manifest_promotion", "_ASYNC_COMMIT"):
        assert not hasattr(d, name), name


@pytest.mark.asyncio
async def test_route_static_cpu_is_final(monkeypatch) -> None:
    """A statically CPU-tagged cell is routed to CPU without consulting the
    manifest (no promotion) and without touching placement."""
    import looseleaf_backend.dispatcher as d
    monkeypatch.setattr(d, "_resolve_gpu_placement",
                        lambda *a, **k: pytest.fail("placement consulted"))
    req = d.RunRequest(session_id="s", code="x", cell_id="c", refs=["model"],
                       defs=[], ref_imports=[], min_imports=[], target="cpu",
                       num_gpus=0)
    dec = await d.route(req)
    assert dec.target == "cpu" and dec.reason == "static-cpu"


def test_cpu_worker_has_no_flush_route_or_commit_client() -> None:
    import looseleaf_backend.cpu_worker as cw
    assert not hasattr(cw, "flush_pending_commits")
    assert not hasattr(cw, "ASYNC_COMMIT_ENABLED")
    assert "commit_client" not in {f.name for f in cw.SessionShell.__dataclass_fields__.values()}
    app = cw.create_app()
    paths = {r.path for r in app.routes}
    assert "/flush" not in paths and "/stats" not in paths and "/prefetch" not in paths
    assert {"/run", "/warmup", "/health"} <= paths


def test_gpu_worker_has_no_flush_route() -> None:
    import looseleaf_backend.gpu_worker as gw
    src = inspect.getsource(gw)
    assert '@app.post("/flush")' not in src


def test_cpu_entrypoint_has_no_launcher() -> None:
    import looseleaf_backend.cpu_worker_entrypoint as ep
    src = inspect.getsource(ep)
    assert "async_commit" not in src.lower()


@pytest.mark.asyncio
async def test_prewarm_is_gated_and_best_effort(monkeypatch) -> None:
    import looseleaf_backend.dispatcher as d
    monkeypatch.setenv("LOOSELEAF_CPU_PREWARM_ON_CONNECT", "0")
    assert await d.prewarm_cpu_worker("s") is None
    monkeypatch.setenv("LOOSELEAF_CPU_PREWARM_ON_CONNECT", "1")
    # Pool is unconditional now (LOOSELEAF_CPU_POOL_ENABLE deleted,
    # 09-config-contract 1.3); best-effort = acquire failure -> None.
    async def _boom(req):
        raise RuntimeError("no cpu host")
    monkeypatch.setattr(d, "_acquire_cpu_worker_core", _boom)
    assert await d.prewarm_cpu_worker("s") is None


def test_backend_server_has_session_connect_route() -> None:
    from looseleaf_backend.server import app
    assert {"/sessions", "/sessions/{sid}", "/run", "/prefetch"} <= {r.path for r in app.routes}
