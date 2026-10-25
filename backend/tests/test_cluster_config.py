# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
"""Tests for cluster_config.py.

Covers:
- JSON file loading (single and multi-host)
- for_self() worker-side lookup
- Invalid config rejection
- Hard-fail on missing env vars (no legacy synthesis)
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterator

import pytest

from looseleaf_backend.cluster_config import (
    ClusterConfig,
    HostConfig,
)


@pytest.fixture()
def clean_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for key in list(os.environ):
        if key.startswith("LOOSELEAF_"):
            monkeypatch.delenv(key, raising=False)
    yield


class TestHardFailOnMissingEnv:
    def test_load_without_env_raises(self, clean_env: None) -> None:
        with pytest.raises(RuntimeError, match="CLUSTER_CONFIG is required"):
            ClusterConfig.load()

    def test_for_self_without_host_id_raises(
        self,
        clean_env: None,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        p = tmp_path / "cluster.json"
        p.write_text(json.dumps({
            "hosts": [{"host_id": "x", "fqdn": "1.2.3.4"}],
        }))
        monkeypatch.setenv("LOOSELEAF_CLUSTER_CONFIG", str(p))
        with pytest.raises(RuntimeError, match="HOST_ID is required"):
            ClusterConfig.for_self()


class TestJsonLoad:
    def _write_cfg(self, tmp_path: Path, data: object) -> Path:
        p = tmp_path / "cluster.json"
        p.write_text(json.dumps(data))
        return p

    def test_single_host_both_roles(
        self,
        clean_env: None,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        p = self._write_cfg(tmp_path, {
            "hosts": [
                {
                    "host_id": "local",
                    "fqdn": "127.0.0.1",
                    "zygote_url": "http://127.0.0.1:8999",
                    "host_agent_url": "http://127.0.0.1:8097",
                    "gpu": {
                        "devices": ["0", "1"],
                        "container_port": 9000,
                        "worker_ports": [9000, 9001],
                        "pool_size": 2,
                    },
                    "cpu": {
                        "container_port": 9100,
                        "worker_ports": [9100, 9101],
                    },
                },
            ],
        })
        monkeypatch.setenv("LOOSELEAF_CLUSTER_CONFIG", str(p))
        cfg = ClusterConfig.load()
        assert cfg.host_ids() == ["local"]
        h = cfg.get("local")
        assert h.fqdn == "127.0.0.1"
        assert h.zygote_url == "http://127.0.0.1:8999"
        # Legacy cluster.json with gpu/cpu sections → roles auto-inferred.
        assert h.has_gpu()
        assert h.has_cpu()

    def test_multi_host(
        self,
        clean_env: None,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        p = self._write_cfg(tmp_path, {
            "hosts": [
                {
                    "host_id": "server",
                    "fqdn": "10.0.0.1",
                    "host_agent_url": "http://10.0.0.1:8097",
                    "cpu": {"worker_ports": [9100, 9101]},
                },
                {
                    "host_id": "gpu-a",
                    "fqdn": "10.0.0.2",
                    "zygote_url": "http://10.0.0.2:8999",
                    "gpu": {
                        "devices": ["0"],
                        "worker_ports": [9000],
                    },
                },
                {
                    "host_id": "gpu-b",
                    "fqdn": "10.0.0.3",
                    "zygote_url": "http://10.0.0.3:8999",
                    "gpu": {
                        "devices": ["0"],
                        "worker_ports": [9000],
                    },
                },
            ],
        })
        monkeypatch.setenv("LOOSELEAF_CLUSTER_CONFIG", str(p))
        cfg = ClusterConfig.load()
        assert set(cfg.host_ids()) == {"server", "gpu-a", "gpu-b"}
        assert len(cfg.gpu_hosts()) == 2
        assert len(cfg.cpu_hosts()) == 1
        assert not cfg.get("server").has_gpu()
        assert cfg.get("gpu-a").has_gpu()

    def test_missing_file_raises(
        self,
        clean_env: None,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv(
            "LOOSELEAF_CLUSTER_CONFIG", "/does/not/exist.json"
        )
        with pytest.raises(FileNotFoundError):
            ClusterConfig.load()

    def test_malformed_rejected(
        self,
        clean_env: None,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        p = tmp_path / "bad.json"
        p.write_text("[]")  # top-level list, not object
        monkeypatch.setenv("LOOSELEAF_CLUSTER_CONFIG", str(p))
        with pytest.raises(ValueError, match="top-level object"):
            ClusterConfig.load()

    def test_missing_hosts_rejected(
        self,
        clean_env: None,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        p = self._write_cfg(tmp_path, {"hosts": []})
        monkeypatch.setenv("LOOSELEAF_CLUSTER_CONFIG", str(p))
        with pytest.raises(ValueError, match="at least one host"):
            ClusterConfig.load()

    def test_duplicate_host_id_rejected(
        self,
        clean_env: None,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        p = self._write_cfg(tmp_path, {
            "hosts": [
                {"host_id": "a", "fqdn": "1.2.3.4"},
                {"host_id": "a", "fqdn": "1.2.3.5"},
            ],
        })
        monkeypatch.setenv("LOOSELEAF_CLUSTER_CONFIG", str(p))
        with pytest.raises(ValueError, match="duplicate host_id"):
            ClusterConfig.load()

    def test_missing_host_id_rejected(
        self,
        clean_env: None,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        p = self._write_cfg(tmp_path, {
            "hosts": [{"fqdn": "1.2.3.4"}],
        })
        monkeypatch.setenv("LOOSELEAF_CLUSTER_CONFIG", str(p))
        with pytest.raises(ValueError, match="missing 'host_id'"):
            ClusterConfig.load()

    def test_missing_fqdn_rejected(
        self,
        clean_env: None,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        p = self._write_cfg(tmp_path, {
            "hosts": [{"host_id": "a"}],
        })
        monkeypatch.setenv("LOOSELEAF_CLUSTER_CONFIG", str(p))
        with pytest.raises(ValueError, match="missing 'fqdn'"):
            ClusterConfig.load()

    def test_gpu_role_without_zygote_url_rejected(
        self,
        clean_env: None,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        p = self._write_cfg(tmp_path, {
            "hosts": [
                {
                    "host_id": "gpu-a",
                    "fqdn": "10.0.0.5",
                    "roles": ["gpu"],
                },
            ],
        })
        monkeypatch.setenv("LOOSELEAF_CLUSTER_CONFIG", str(p))
        with pytest.raises(ValueError, match="zygote_url"):
            ClusterConfig.load()

    def test_zygote_url_without_gpu_role_rejected(
        self,
        clean_env: None,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        p = self._write_cfg(tmp_path, {
            "hosts": [
                {
                    "host_id": "cpu-a",
                    "fqdn": "10.0.0.5",
                    "zygote_url": "http://10.0.0.5:8999",
                    "roles": ["cpu"],
                },
            ],
        })
        monkeypatch.setenv("LOOSELEAF_CLUSTER_CONFIG", str(p))
        with pytest.raises(ValueError, match="no 'gpu' role"):
            ClusterConfig.load()


class TestForSelf:
    def test_explicit_host_id_resolves(
        self,
        clean_env: None,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        p = tmp_path / "cluster.json"
        p.write_text(json.dumps({
            "hosts": [
                {
                    "host_id": "gpu-b",
                    "fqdn": "10.0.0.7",
                    "zygote_url": "http://10.0.0.7:8999",
                    "gpu": {"worker_ports": [9000]},
                },
            ],
        }))
        monkeypatch.setenv("LOOSELEAF_CLUSTER_CONFIG", str(p))
        monkeypatch.setenv("LOOSELEAF_HOST_ID", "gpu-b")
        host = ClusterConfig.for_self()
        assert host.host_id == "gpu-b"
        assert host.fqdn == "10.0.0.7"

    def test_unknown_host_id_raises(
        self,
        clean_env: None,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        p = tmp_path / "cluster.json"
        p.write_text(json.dumps({
            "hosts": [
                {"host_id": "gpu-a", "fqdn": "10.0.0.5"},
            ],
        }))
        monkeypatch.setenv("LOOSELEAF_CLUSTER_CONFIG", str(p))
        monkeypatch.setenv("LOOSELEAF_HOST_ID", "gpu-zzz")
        with pytest.raises(KeyError, match="gpu-zzz"):
            ClusterConfig.for_self()


class TestHostConfigPredicates:
    def test_roles_drive_has_gpu(self) -> None:
        h = HostConfig(host_id="x", fqdn="1.2.3.4")
        assert not h.has_gpu()
        h2 = HostConfig(
            host_id="x", fqdn="1.2.3.4", roles=frozenset({"gpu"}),
        )
        assert h2.has_gpu()

    def test_roles_drive_has_cpu(self) -> None:
        h = HostConfig(host_id="x", fqdn="1.2.3.4")
        assert not h.has_cpu()
        h2 = HostConfig(
            host_id="x", fqdn="1.2.3.4", roles=frozenset({"cpu"}),
        )
        assert h2.has_cpu()

    def test_is_server(self) -> None:
        h = HostConfig(host_id="x", fqdn="1.2.3.4")
        assert not h.is_server()
        h2 = HostConfig(
            host_id="x", fqdn="1.2.3.4", roles=frozenset({"server"}),
        )
        assert h2.is_server()

    def test_cluster_server_host(self) -> None:
        from looseleaf_backend.cluster_config import ClusterConfig
        cluster = ClusterConfig(hosts={
            "a": HostConfig(
                host_id="a", fqdn="1.2.3.4",
                roles=frozenset({"server", "gpu"}),
            ),
            "b": HostConfig(
                host_id="b", fqdn="5.6.7.8",
                roles=frozenset({"gpu"}),
            ),
        })
        assert cluster.server_host().host_id == "a"

    def test_cluster_server_host_rejects_zero(self) -> None:
        from looseleaf_backend.cluster_config import ClusterConfig
        cluster = ClusterConfig(hosts={
            "a": HostConfig(
                host_id="a", fqdn="1.2.3.4", roles=frozenset({"gpu"}),
            ),
        })
        with pytest.raises(ValueError, match="no host has 'server'"):
            cluster.server_host()

    def test_cluster_server_host_rejects_multiple(self) -> None:
        from looseleaf_backend.cluster_config import ClusterConfig
        cluster = ClusterConfig(hosts={
            "a": HostConfig(
                host_id="a", fqdn="1.2.3.4",
                roles=frozenset({"server"}),
            ),
            "b": HostConfig(
                host_id="b", fqdn="5.6.7.8",
                roles=frozenset({"server"}),
            ),
        })
        with pytest.raises(ValueError, match="multiple server hosts"):
            cluster.server_host()
