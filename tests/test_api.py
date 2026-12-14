"""API tests against a tiny real model bundle (LogisticRegression on synthetic data)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from fraudshield.config import Settings
from fraudshield.data import generate_transactions
from fraudshield.features import FEATURE_NAMES, RedisStateStore, build_offline_features
from fraudshield.model_artifact import ModelMetadata, save_bundle
from fraudshield.schemas import PredictionLogRecord, PredictionResponse
from fraudshield.serving.app import create_app
from fraudshield.serving.model_loader import ModelService

MODEL_VERSION = "test-lr-1"
THRESHOLD = 0.5


@pytest.fixture(scope="module")
def artifacts_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    df = generate_transactions(n_users=100, days=5, victim_rate=0.3)
    feats = build_offline_features(df)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    model.fit(feats[FEATURE_NAMES], feats["is_fraud"])
    root = tmp_path_factory.mktemp("artifacts")
    save_bundle(
        model,
        ModelMetadata(
            model_version=MODEL_VERSION,
            threshold=THRESHOLD,
            model_type="logistic_regression",
            metrics={"pr_auc": 0.5},
        ),
        root / "model",
    )
    return root


@pytest.fixture
def settings(artifacts_dir: Path, tmp_path: Path) -> Settings:
    return Settings(
        artifacts_dir=artifacts_dir,
        prediction_log_path=tmp_path / "logs" / "p.jsonl",
        redis_url=None,
        model_source="local",
    )


@pytest.fixture
def client(settings: Settings):
    with TestClient(create_app(settings)) as c:
        yield c


def _txn(i: int, user: str = "u_1", minute: int = 0, amount: float = 42.0, **kw) -> dict:
    return {
        "transaction_id": f"t_{i}",
        "user_id": user,
        "merchant_id": kw.get("merchant_id", "m_1"),
        "amount": amount,
        "timestamp": f"2026-02-01T10:{minute:02d}:00Z",
        "txn_type": kw.get("txn_type", "PAYMENT"),
        "device_id": kw.get("device_id", "d_1"),
        "country": kw.get("country", "US"),
        "home_country": "US",
    }


def _read_log(settings: Settings) -> list[PredictionLogRecord]:
    lines = settings.prediction_log_path.read_text(encoding="utf-8").splitlines()
    return [PredictionLogRecord.model_validate_json(line) for line in lines]


def test_predict_returns_valid_response(client: TestClient):
    r = client.post("/predict", json=_txn(1))
    assert r.status_code == 200, r.text
    body = PredictionResponse.model_validate(r.json())
    assert body.transaction_id == "t_1"
    assert 0.0 <= body.fraud_probability <= 1.0
    assert body.is_fraud == (body.fraud_probability >= THRESHOLD)
    assert body.threshold == THRESHOLD
    assert body.model_version == MODEL_VERSION
    assert body.latency_ms > 0


def test_batch_endpoint_scores_in_timestamp_order(client: TestClient, settings: Settings):
    # Sent out of order; returned in input order, but state built in timestamp order.
    batch = [_txn(3, minute=30), _txn(1, minute=10), _txn(2, minute=20), _txn(9, user="u_9")]
    r = client.post("/predict/batch", json=batch)
    assert r.status_code == 200, r.text
    out = [PredictionResponse.model_validate(x) for x in r.json()]
    assert [o.transaction_id for o in out] == ["t_3", "t_1", "t_2", "t_9"]
    by_id = {rec.transaction_id: rec for rec in _read_log(settings)}
    assert by_id["t_1"].features["user_total_txns"] == 0
    assert by_id["t_2"].features["user_total_txns"] == 1
    assert by_id["t_3"].features["user_total_txns"] == 2
    assert by_id["t_9"].features["user_total_txns"] == 0


def test_batch_limits(client: TestClient):
    assert client.post("/predict/batch", json=[]).status_code == 422
    too_many = [_txn(i, user=f"u_{i}") for i in range(1001)]
    assert client.post("/predict/batch", json=too_many).status_code == 422


def test_feature_state_accumulates_across_calls(client: TestClient, settings: Settings):
    client.post("/predict", json=_txn(1, user="u_hist", minute=0, amount=10.0))
    client.post("/predict", json=_txn(2, user="u_hist", minute=5, amount=30.0, device_id="d_new"))
    first, second = _read_log(settings)
    assert first.features["user_total_txns"] == 0
    assert first.features["is_new_merchant"] == 1
    assert second.features["user_total_txns"] == 1
    assert second.features["user_avg_amount"] == pytest.approx(10.0)
    assert second.features["seconds_since_last_txn"] == pytest.approx(300.0)
    assert second.features["is_new_merchant"] == 0
    assert second.features["is_new_device"] == 1


def test_prediction_log_lines_parse(client: TestClient, settings: Settings):
    for i in range(3):
        client.post("/predict", json=_txn(i, minute=i))
    records = _read_log(settings)
    assert len(records) == 3
    assert all(set(r.features) == set(FEATURE_NAMES) for r in records)
    assert all(r.model_version == MODEL_VERSION for r in records)
    # every line is a standalone JSON object
    for line in settings.prediction_log_path.read_text(encoding="utf-8").splitlines():
        assert isinstance(json.loads(line), dict)


def test_invalid_input_returns_422(client: TestClient):
    assert client.post("/predict", json=_txn(1, amount=-5.0)).status_code == 422
    assert client.post("/predict", json=_txn(1, txn_type="BITCOIN")).status_code == 422
    missing = _txn(1)
    del missing["user_id"]
    assert client.post("/predict", json=missing).status_code == 422


def test_ops_endpoints(client: TestClient):
    assert client.get("/health").json() == {"status": "ok"}
    r = client.get("/ready")
    assert r.status_code == 200 and r.json()["model_loaded"] is True
    info = client.get("/model-info").json()
    assert info["model_version"] == MODEL_VERSION
    assert info["metrics"] == {"pr_auc": 0.5}
    assert info["feature_names"] == FEATURE_NAMES


def test_metrics_endpoint(client: TestClient):
    client.post("/predict", json=_txn(1))
    text = client.get("/metrics").text
    for name in (
        "fraudshield_predictions_total",
        "fraudshield_prediction_latency_seconds_bucket",
        "fraudshield_fraud_probability_bucket",
    ):
        assert name in text
    assert f'fraudshield_model_info{{model_version="{MODEL_VERSION}"}} 1.0' in text
    total = sum(
        float(line.rsplit(" ", 1)[1])
        for line in text.splitlines()
        if line.startswith("fraudshield_predictions_total{")
    )
    assert total == 1.0


def test_no_model_ready_and_predict_return_503(tmp_path: Path):
    s = Settings(artifacts_dir=tmp_path / "empty", prediction_log_path=tmp_path / "p.jsonl")
    with TestClient(create_app(s)) as c:
        assert c.get("/health").status_code == 200
        r = c.get("/ready")
        assert r.status_code == 503 and r.json()["model_loaded"] is False
        r = c.post("/predict", json=_txn(1))
        assert r.status_code == 503
        assert "Model not loaded" in r.json()["detail"]
        assert c.post("/predict/batch", json=[_txn(1)]).status_code == 503
        assert c.get("/model-info").status_code == 503
        assert c.post("/admin/reload-model").status_code == 500
        assert "fraudshield_model_info{" not in c.get("/metrics").text


def test_reload_model_hot_swap(tmp_path: Path, artifacts_dir: Path):
    import shutil

    target = tmp_path / "artifacts"
    s = Settings(artifacts_dir=target, prediction_log_path=tmp_path / "p.jsonl")
    with TestClient(create_app(s)) as c:
        assert c.get("/ready").status_code == 503
        shutil.copytree(artifacts_dir / "model", target / "model")
        r = c.post("/admin/reload-model")
        assert r.status_code == 200 and r.json()["model_version"] == MODEL_VERSION
        assert c.get("/ready").status_code == 200
        assert c.post("/predict", json=_txn(1)).status_code == 200


def test_redis_state_store_path(settings: Settings):
    fakeredis = pytest.importorskip("fakeredis")
    server = fakeredis.FakeServer()
    store = RedisStateStore("redis://fake", client=fakeredis.FakeRedis(server=server))
    with TestClient(create_app(settings, state_store=store)) as c:
        assert c.get("/ready").json()["redis"] is True
        assert c.post("/predict", json=_txn(1, user="u_r")).status_code == 200
        assert c.post("/predict", json=_txn(2, user="u_r", minute=1)).status_code == 200
    # State lives in Redis, so a brand-new app (new process) sees the history.
    store2 = RedisStateStore("redis://fake", client=fakeredis.FakeRedis(server=server))
    assert store2.get("u_r").n_txns == 2
    with TestClient(create_app(settings, state_store=store2)) as c:
        c.post("/predict", json=_txn(3, user="u_r", minute=2))
    assert _read_log(settings)[-1].features["user_total_txns"] == 2


def test_injected_model_service(settings: Settings):
    svc = ModelService(settings)
    svc.reload()
    assert svc.version == MODEL_VERSION and svc.threshold == THRESHOLD
    with TestClient(create_app(settings, model_service=svc)) as c:
        assert c.post("/predict", json=_txn(1)).json()["model_version"] == MODEL_VERSION


def test_module_level_app_imports():
    from fraudshield.serving import app as app_module

    assert app_module.app.title == "FraudShield Scoring API"


def test_latency_p99(client: TestClient):
    n = 300
    rng = np.random.default_rng(0)
    for i in range(20):  # warm-up
        client.post("/predict", json=_txn(10_000 + i, user="u_warm", minute=i % 60))
    wall, server = [], []
    for i in range(n):
        payload = _txn(i, user=f"u_{i % 25}", minute=i % 60, amount=float(rng.uniform(1, 500)))
        t0 = time.perf_counter()
        r = client.post("/predict", json=payload)
        wall.append((time.perf_counter() - t0) * 1000)
        server.append(r.json()["latency_ms"])
    p50, p99 = np.percentile(wall, [50, 99])
    s99 = np.percentile(server, 99)
    print(
        f"\n[latency] in-process /predict over {n} reqs: p50={p50:.2f} ms  p99={p99:.2f} ms "
        f"(server-side features+model p99={s99:.2f} ms)"
    )
    assert p99 < 200
