# Serverless Test Boundary

This directory holds formal pytest coverage for `looseleaf_backend`.

Keep tests here when they are:
- deterministic and in-process
- CPU-only, or GPU-gated with `pytest.importorskip()` / explicit skips
- suitable for regular CI-style execution

Keep them in `scripts/serverless/` instead when they require manual bringup,
external workers, Docker/Ray/Redis orchestration, benchmarks, or exploratory
diagnostics.
