"""Platform hardening: the scheduled retrain flow never crash-loops on a fresh stack, and
model hot-reload fans out to every API replica."""

from __future__ import annotations

import importlib.util
import socket
import types
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def flow_module() -> types.ModuleType:
    pytest.importorskip("prefect")
    spec = importlib.util.spec_from_file_location(
        "retrain_on_drift_platform", ROOT / "pipelines" / "retrain_on_drift.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def prefect_harness():  # type: ignore[no-untyped-def]
    from prefect.testing.utilities import prefect_test_harness

    with prefect_test_harness():
        yield


def test_skip_reason_cases(flow_module: types.ModuleType, tmp_path: Path) -> None:
    ref = tmp_path / "ref.parquet"
    log = tmp_path / "predictions.jsonl"
    assert "reference" in flow_module.skip_reason(str(ref), str(log), 10)
    pd.DataFrame({"a": range(5)}).to_parquet(ref)
    assert "not found" in flow_module.skip_reason(str(ref), str(log), 10)
    log.write_text("", encoding="utf-8")
    assert "only 0 rows" in flow_module.skip_reason(str(ref), str(log), 10)
    log.write_text("{}\n" * 12 + "\n", encoding="utf-8")
    assert flow_module.skip_reason(str(ref), str(log), 10) is None
    assert flow_module.count_rows(ref) == 5


def test_flow_skips_on_empty_prediction_log(
    prefect_harness: None, flow_module: types.ModuleType, tmp_path: Path
) -> None:
    ref = tmp_path / "ref.parquet"
    pd.DataFrame({"a": [1.0, 2.0]}).to_parquet(ref)
    log = tmp_path / "predictions.jsonl"
    log.write_text("", encoding="utf-8")
    summary = flow_module.retrain_on_drift(str(ref), str(log), api_url="http://api:8000")
    assert summary["skipped"] and not summary["retrained"] and not summary["should_retrain"]
    missing = flow_module.retrain_on_drift(str(tmp_path / "nope.parquet"), str(log))
    assert "reference" in missing["skipped"]


def _fake_socket(ips: list[str] | None) -> types.SimpleNamespace:
    """Stand-in for the flow module's socket (patched locally, not process-wide)."""

    def getaddrinfo(host: str, port: int, *args: Any, **kwargs: Any) -> list[Any]:
        if ips is None:
            raise socket.gaierror("no such host")
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port)) for ip in ips]

    return types.SimpleNamespace(
        getaddrinfo=getaddrinfo, AF_INET=socket.AF_INET, SOCK_STREAM=socket.SOCK_STREAM
    )


def test_replica_urls_fan_out(
    flow_module: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(flow_module, "socket", _fake_socket(["10.0.0.3", "10.0.0.2"]))
    assert flow_module.replica_urls("http://api:8000") == [
        "http://10.0.0.2:8000",
        "http://10.0.0.3:8000",
    ]
    monkeypatch.setattr(flow_module, "socket", _fake_socket(["10.0.0.2"]))
    assert flow_module.replica_urls("http://api:8000/") == ["http://api:8000/"]
    monkeypatch.setattr(flow_module, "socket", _fake_socket(None))
    assert flow_module.replica_urls("http://api:8000") == ["http://api:8000"]


def test_reload_task_hits_every_replica(
    flow_module: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []

    def fake_reload(api_url: str, timeout: float = 30.0) -> dict[str, Any]:
        calls.append(api_url)
        return {"status": "reloaded"}

    monkeypatch.setattr(flow_module, "post_reload", fake_reload)
    monkeypatch.setattr(flow_module, "socket", _fake_socket(["10.0.0.2", "10.0.0.3"]))
    result = flow_module.reload_api_model.fn("http://api:8000")
    assert calls == ["http://10.0.0.2:8000", "http://10.0.0.3:8000"]
    assert set(result["replicas"]) == set(calls)
