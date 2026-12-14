"""End-to-end pipeline smoke test on tiny data (no Docker, no Kafka, no real artifacts).

data -> validate -> train (tiny) -> MLflow registry promote -> API (in-process + uvicorn)
-> HTTP scoring -> Kafka-less stream replay -> prediction log -> drift check
-> retrain_on_drift flow + hot reload -> MLflow-mode API -> online/offline feature parity.

Everything is written to a pytest temp dir. The steps share state through the module-scoped
``ctx`` fixture and must run in file order (pytest's default).

Run:  pytest tests/integration --run-integration -s
Set FRAUDSHIELD_E2E_REPORT_DIR to also write a JSON summary (timings + key numbers).
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import socket
import subprocess
import sys
import time
import types
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[2]
TINY = {"n_users": 400, "days": 14, "victim_rate": 0.3}  # same data for step 1 and training
N_REPLAY = 500  # held-out txns replayed through /predict + /predict/batch
N_STREAM = 100  # following txns replayed through the Kafka-less consumer
BATCH = 50
API_START_TIMEOUT_S = 60.0
COUNTER_RE = re.compile(r"^fraudshield_predictions_total\{[^}]*\}\s+([0-9.eE+-]+)$", re.M)


# --------------------------------------------------------------------------- helpers
def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _predictions_total(metrics_text: str) -> float:
    return sum(float(v) for v in COUNTER_RE.findall(metrics_text))


def _txn_payloads(df: pd.DataFrame) -> list[dict[str, Any]]:
    from fraudshield.streaming.producer import iter_records

    return [txn.model_dump(mode="json") for txn, _ in iter_records(df)]


class ApiProcess:
    """A real `uvicorn fraudshield.serving.app:app` subprocess configured via env vars."""

    def __init__(self, workdir: Path, env_overrides: dict[str, str], name: str) -> None:
        self.port = _free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        env = {**os.environ, **env_overrides, "PYTHONUNBUFFERED": "1"}
        self.log_path = workdir / f"{name}.uvicorn.log"
        self._log = self.log_path.open("w", encoding="utf-8")
        # cwd=workdir so the repo's .env (read relative to the CWD) cannot leak in.
        self.proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "fraudshield.serving.app:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(self.port),
                "--log-level",
                "warning",
            ],
            cwd=workdir,
            env=env,
            stdout=self._log,
            stderr=subprocess.STDOUT,
        )

    def wait_ready(self, timeout: float = API_START_TIMEOUT_S) -> httpx.Response:
        deadline = time.monotonic() + timeout
        last: Exception | None = None
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                break
            try:
                r = httpx.get(f"{self.url}/ready", timeout=2.0)
                if r.status_code == 200:
                    return r
            except httpx.TransportError as exc:
                last = exc
            time.sleep(0.25)
        raise AssertionError(
            f"API not ready after {timeout}s (exit={self.proc.poll()}, last={last}):\n"
            + self.log_path.read_text(encoding="utf-8")[-3000:]
        )

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self._log.close()


class Timer:
    def __init__(self, ctx: dict[str, Any], step: str) -> None:
        self.ctx, self.step = ctx, step

    def __enter__(self) -> Timer:
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc: object) -> None:
        dt = time.perf_counter() - self.t0
        self.ctx["timings_s"][self.step] = round(dt, 2)
        print(f"\n[e2e] {self.step}: {dt:.2f}s")


# --------------------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def ctx(tmp_path_factory: pytest.TempPathFactory) -> Iterator[dict[str, Any]]:
    root = tmp_path_factory.mktemp("e2e")
    real_model = ROOT / "artifacts" / "model" / "metadata.json"
    real_mtime = real_model.stat().st_mtime if real_model.exists() else None
    state: dict[str, Any] = {
        "root": root,
        "tracking_uri": f"sqlite:///{(root / 'mlflow.db').as_posix()}",
        "artifacts_dir": root / "artifacts",
        "timings_s": {},
        "numbers": {},
        "procs": [],
    }
    t0 = time.perf_counter()
    yield state
    for p in state["procs"]:
        p.stop()
    state["timings_s"]["total"] = round(time.perf_counter() - t0, 2)
    # Guard: the run must never touch the repo's real model bundle.
    assert (real_model.stat().st_mtime if real_model.exists() else None) == real_mtime
    out_dir = os.environ.get("FRAUDSHIELD_E2E_REPORT_DIR")
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        summary = {"timings_s": state["timings_s"], "numbers": state["numbers"]}
        Path(out_dir, "pipeline_e2e_summary.json").write_text(
            json.dumps(summary, indent=2, default=str), encoding="utf-8"
        )
    print(f"\n[e2e] summary: {json.dumps(state['numbers'], default=str)}")
    print(f"[e2e] timings: {state['timings_s']}")


@pytest.fixture(scope="module")
def flow_module() -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(
        "retrain_on_drift_e2e", ROOT / "pipelines" / "retrain_on_drift.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _local_env(ctx: dict[str, Any], log_name: str) -> dict[str, str]:
    return {
        "FRAUDSHIELD_MODEL_SOURCE": "local",
        "FRAUDSHIELD_ARTIFACTS_DIR": str(ctx["artifacts_dir"]),
        "FRAUDSHIELD_MLFLOW_TRACKING_URI": ctx["tracking_uri"],
        "FRAUDSHIELD_PREDICTION_LOG_PATH": str(ctx["root"] / log_name),
        "FRAUDSHIELD_DATA_DIR": str(ctx["root"] / "data"),
    }


# --------------------------------------------------------------------------- steps
def test_01_generate_and_validate(ctx: dict[str, Any]) -> None:
    from fraudshield.data import generate_transactions
    from fraudshield.data.validation import validate_transactions

    with Timer(ctx, "01_generate_validate"):
        raw = generate_transactions(**TINY)
        report = validate_transactions(raw)
    assert report.ok, report
    assert raw["is_fraud"].sum() > 0
    ctx["raw"] = raw
    ctx["numbers"]["n_rows"] = len(raw)
    ctx["numbers"]["fraud_rate"] = round(float(raw["is_fraud"].mean()), 4)


def test_02_train_and_promote(ctx: dict[str, Any]) -> None:
    from mlflow import MlflowClient

    from fraudshield.config import get_settings
    from fraudshield.training.train import run_training_pipeline

    with Timer(ctx, "02_train_promote"):
        result = run_training_pipeline(
            dataset="synthetic",
            n_trials=2,
            tracking_uri=ctx["tracking_uri"],
            artifacts_dir=ctx["artifacts_dir"],
            **TINY,
        )
    assert result["promoted"] is True and result["model_version"] == "1"
    s = get_settings()
    mv = MlflowClient(ctx["tracking_uri"]).get_model_version_by_alias(
        s.registered_model_name, s.champion_alias
    )
    assert str(mv.version) == "1"
    assert (ctx["artifacts_dir"] / "model" / "metadata.json").exists()
    ctx["train1"] = result
    ctx["numbers"]["train1"] = {
        "model_type": result["model_type"],
        "test_pr_auc": round(float(result["metrics"]["pr_auc"]), 4),
        "baseline_test_pr_auc": round(float(result["baseline_test_pr_auc"]), 4),
        "threshold": round(float(result["threshold"]), 4),
    }


def test_03_api_in_process_and_subprocess(ctx: dict[str, Any]) -> None:
    from fastapi.testclient import TestClient

    from fraudshield.config import Settings
    from fraudshield.serving.app import create_app

    with Timer(ctx, "03_api_start"):
        settings = Settings(
            model_source="local",
            artifacts_dir=ctx["artifacts_dir"],
            prediction_log_path=ctx["root"] / "inproc_smoke.jsonl",
        )
        with TestClient(create_app(settings)) as client:
            r = client.get("/ready")
            assert r.status_code == 200, r.text
            assert client.get("/model-info").json()["model_version"] == "1"

        api = ApiProcess(ctx["root"], _local_env(ctx, "uvicorn_predictions.jsonl"), "api_local")
        ctx["procs"].append(api)
        ready = api.wait_ready()
    assert ready.json()["model_loaded"] is True
    ctx["api"] = api


def test_04_replay_held_out_over_http(ctx: dict[str, Any]) -> None:
    from fraudshield.schemas import PredictionResponse

    api: ApiProcess = ctx["api"]
    tail = ctx["raw"].tail(N_REPLAY + N_STREAM).reset_index(drop=True)
    ctx["replayed"] = tail
    payloads = _txn_payloads(tail.head(N_REPLAY))
    n_single = N_REPLAY // 2
    latencies: list[float] = []
    responses: list[PredictionResponse] = []

    with Timer(ctx, "04_http_replay"), httpx.Client(base_url=api.url, timeout=10) as c:
        for p in payloads[:n_single]:
            t0 = time.perf_counter()
            r = c.post("/predict", json=p)
            latencies.append((time.perf_counter() - t0) * 1000)
            assert r.status_code == 200, r.text
            responses.append(PredictionResponse.model_validate(r.json()))
        for i in range(n_single, N_REPLAY, BATCH):
            chunk = payloads[i : i + BATCH]
            r = c.post("/predict/batch", json=chunk)
            assert r.status_code == 200, r.text
            body = r.json()
            assert [b["transaction_id"] for b in body] == [p["transaction_id"] for p in chunk]
            responses.extend(PredictionResponse.model_validate(b) for b in body)
        metrics_text = c.get("/metrics").text

    assert len(responses) == N_REPLAY
    assert all(0.0 <= r.fraud_probability <= 1.0 and r.model_version == "1" for r in responses)
    assert _predictions_total(metrics_text) == N_REPLAY
    log_lines = (ctx["root"] / "uvicorn_predictions.jsonl").read_text("utf-8").splitlines()
    assert len([ln for ln in log_lines if ln.strip()]) == N_REPLAY

    y = tail.head(N_REPLAY)["is_fraud"].to_numpy()
    flagged = np.array([r.is_fraud for r in responses])
    ctx["numbers"]["http_replay"] = {
        "n": N_REPLAY,
        "single_p50_ms": round(float(np.percentile(latencies, 50)), 2),
        "single_p99_ms": round(float(np.percentile(latencies, 99)), 2),
        "alerts": int(flagged.sum()),
        "true_frauds": int(y.sum()),
        "caught": int((flagged & (y == 1)).sum()),
    }


def test_05_stream_replay_without_kafka(ctx: dict[str, Any]) -> None:
    from fraudshield.streaming.consumer import MessageProcessor, make_http_client
    from fraudshield.streaming.producer import encode, iter_records

    api: ApiProcess = ctx["api"]
    stream_df = ctx["replayed"].tail(N_STREAM)
    with Timer(ctx, "05_stream_replay"), make_http_client(api.url) as client:
        proc = MessageProcessor(client)
        preds = []
        for txn, _ in iter_records(stream_df):
            _key, value = encode(txn)  # exactly what the producer puts on Kafka
            pred = proc.process_message(value)
            assert pred is not None and pred.transaction_id == txn.transaction_id
            preds.append(pred)
        assert proc.process_message(b"{not json") is None  # malformed -> skipped, not raised
        metrics_text = client.get("/metrics").text

    assert proc.stats.processed == N_STREAM and proc.stats.skipped == 1
    assert proc.stats.failures == 0
    assert _predictions_total(metrics_text) == N_REPLAY + N_STREAM
    ctx["numbers"]["stream_replay"] = {
        "processed": proc.stats.processed,
        "alerts": sum(p.is_fraud for p in preds),
    }


def _score_through_api(ctx: dict[str, Any], df: pd.DataFrame, log_name: str) -> pd.DataFrame:
    """Score a whole dataset through an in-process API; return its parsed prediction log."""
    from fastapi.testclient import TestClient

    from fraudshield.config import Settings
    from fraudshield.monitoring.drift import load_prediction_log
    from fraudshield.serving.app import create_app

    log_path = ctx["root"] / log_name
    settings = Settings(
        model_source="local", artifacts_dir=ctx["artifacts_dir"], prediction_log_path=log_path
    )
    payloads = _txn_payloads(df)
    with TestClient(create_app(settings)) as client:
        for i in range(0, len(payloads), 1000):
            r = client.post("/predict/batch", json=payloads[i : i + 1000])
            assert r.status_code == 200, r.text
    return load_prediction_log(log_path)


def test_06_drift_detection(ctx: dict[str, Any]) -> None:
    from fraudshield.data import generate_transactions
    from fraudshield.features import FEATURE_NAMES, build_offline_features
    from fraudshield.model_artifact import load_bundle
    from fraudshield.monitoring.drift import run_drift_check

    with Timer(ctx, "06_drift"):
        # Reference = training features + the champion's scores on them.
        model, _meta = load_bundle(ctx["artifacts_dir"] / "model")
        ref = build_offline_features(ctx["raw"])
        ref["fraud_probability"] = model.predict_proba(ref[FEATURE_NAMES].astype("float64"))[:, 1]
        common = {"n_users": 200, "days": 14, "seed": 7, "victim_rate": 0.3}
        stable = _score_through_api(ctx, generate_transactions(**common), "stable.jsonl")
        drifted_raw = generate_transactions(**common, amount_shift=3, fraud_rate_multiplier=5)
        drifted = _score_through_api(ctx, drifted_raw, "drifted.jsonl")

        no_drift = run_drift_check(ref, stable)
        drift = run_drift_check(ref, drifted)

    ref_path = ctx["root"] / "reference.parquet"
    ref.to_parquet(ref_path)
    ctx["drift_paths"] = (str(ref_path), str(ctx["root"] / "drifted.jsonl"))
    ctx["drift_result"] = drift
    ctx["numbers"]["drift"] = {
        "stable": {
            "drift_share": round(no_drift.drift_share, 3),
            "prediction_psi": no_drift.prediction_psi and round(no_drift.prediction_psi, 3),
            "should_retrain": no_drift.should_retrain,
        },
        "drifted": {
            "drift_share": round(drift.drift_share, 3),
            "drifted_features": drift.drifted_features,
            "prediction_psi": drift.prediction_psi and round(drift.prediction_psi, 3),
            "should_retrain": drift.should_retrain,
            "reasons": drift.reasons,
        },
    }
    assert no_drift.should_retrain is False, no_drift.reasons
    assert no_drift.drift_share == 0.0
    # The shift is detected at feature level and moves the score distribution ...
    assert {"amount", "log_amount"} <= set(drift.drifted_features)
    assert drift.prediction_psi is not None and no_drift.prediction_psi is not None
    assert drift.prediction_psi > 10 * no_drift.prediction_psi


@pytest.mark.xfail(
    strict=True,
    reason=(
        "KNOWN ISSUE (MLOps, monitoring/drift.py run_drift_check): amount_shift=3 + "
        "fraud_rate_multiplier=5 drifts only 4/22 features (share 0.18 < 0.30) and moves "
        "prediction PSI to ~0.13 (< 0.25) when the reference has a ~5% fraud rate, so "
        "should_retrain stays False. Remove this xfail once the decision rule is recalibrated."
    ),
)
def test_06b_drift_decision_triggers_retrain(ctx: dict[str, Any]) -> None:
    assert ctx["drift_result"].should_retrain is True


def test_07_retrain_on_drift_flow_and_hot_reload(
    ctx: dict[str, Any], flow_module: types.ModuleType
) -> None:
    from prefect.testing.utilities import prefect_test_harness

    api: ApiProcess = ctx["api"]
    ref_path, cur_path = ctx["drift_paths"]
    dataset_kwargs = {
        "dataset": "synthetic",
        "n_trials": 0,
        "tracking_uri": ctx["tracking_uri"],
        "artifacts_dir": str(ctx["artifacts_dir"]),
        **TINY,
    }
    # Until the drift rule is recalibrated (see test_06b) the flow is forced; the drift check
    # still runs inside the flow and its verdict must match the standalone check.
    force = not ctx["drift_result"].should_retrain
    with Timer(ctx, "07_retrain_flow"), prefect_test_harness():
        summary = flow_module.retrain_on_drift(
            ref_path, cur_path, api_url=api.url, force=force, dataset_kwargs=dataset_kwargs
        )

    assert summary["should_retrain"] is ctx["drift_result"].should_retrain
    assert summary["retrained"] is True
    training = summary["training"]
    assert training["model_version"] == "2"
    info = httpx.get(f"{api.url}/model-info", timeout=5).json()
    if summary["promoted"]:
        assert summary["reloaded"] is True, summary.get("reload_error")
        assert summary["reload_response"]["previous_version"] == "1"
        assert info["model_version"] == "2"
    else:
        # Champion kept: the API must still serve v1, and a manual reload must keep v1.
        r = httpx.post(f"{api.url}/admin/reload-model", timeout=30)
        assert r.status_code == 200 and r.json()["model_version"] == "1"
        assert info["model_version"] == "1"
    ctx["champion_version"] = info["model_version"]
    ctx["numbers"]["retrain"] = {
        "forced": force,
        "new_version": training["model_version"],
        "promoted": summary["promoted"],
        "reloaded": summary["reloaded"],
        "serving_version": info["model_version"],
        "new_test_pr_auc": round(float(training["metrics"]["pr_auc"]), 4),
    }


def test_08_mlflow_model_source(ctx: dict[str, Any]) -> None:
    env = {
        **_local_env(ctx, "uvicorn_mlflow_predictions.jsonl"),
        "FRAUDSHIELD_MODEL_SOURCE": "mlflow",
        # a missing local bundle proves the model really comes from the registry
        "FRAUDSHIELD_ARTIFACTS_DIR": str(ctx["root"] / "no_local_artifacts"),
    }
    with Timer(ctx, "08_mlflow_source"):
        api = ApiProcess(ctx["root"], env, "api_mlflow")
        ctx["procs"].append(api)
        api.wait_ready()
        info = httpx.get(f"{api.url}/model-info", timeout=5).json()
        payload = _txn_payloads(ctx["raw"].head(1))[0]
        r = httpx.post(f"{api.url}/predict", json=payload, timeout=10)
    assert info["model_version"] == ctx["champion_version"]
    assert r.status_code == 200 and r.json()["model_version"] == ctx["champion_version"]
    ctx["numbers"]["mlflow_mode_version"] = info["model_version"]


def test_09_online_offline_feature_parity(ctx: dict[str, Any]) -> None:
    from fraudshield.features import FEATURE_NAMES, build_offline_features
    from fraudshield.monitoring.drift import load_prediction_log

    with Timer(ctx, "09_parity"):
        online = load_prediction_log(ctx["root"] / "uvicorn_predictions.jsonl")
        offline = build_offline_features(ctx["replayed"])
        merged = offline.merge(
            online[["transaction_id", *FEATURE_NAMES]],
            on="transaction_id",
            suffixes=("_off", "_on"),
            validate="one_to_one",
        )
    assert len(merged) == N_REPLAY + N_STREAM
    mismatched = [
        f
        for f in FEATURE_NAMES
        if not np.allclose(merged[f"{f}_off"], merged[f"{f}_on"], rtol=1e-9, atol=1e-6)
    ]
    assert not mismatched, f"train/serve skew in {mismatched}"
    ctx["numbers"]["parity"] = {
        "rows": len(merged),
        "features": len(FEATURE_NAMES),
        "match_pct": 100.0,
    }
