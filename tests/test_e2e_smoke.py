"""End-to-end smoke test against a running API (docker compose / k8s port-forward).

    FRAUDSHIELD_API_URL=http://localhost:8000 pytest tests/test_e2e_smoke.py --run-integration

Skips cleanly when the flag is absent or no server is reachable.
"""

from __future__ import annotations

import os
import re
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime

import pytest

httpx = pytest.importorskip("httpx")

pytestmark = pytest.mark.integration

API_URL = os.getenv("FRAUDSHIELD_API_URL", "http://localhost:8000").rstrip("/")
N_TXNS = 50
_COUNTER_RE = re.compile(r"^fraudshield_predictions_total\{[^}]*\}\s+([0-9.eE+-]+)", re.M)


@pytest.fixture(scope="module")
def api() -> Iterator[httpx.Client]:
    client = httpx.Client(base_url=API_URL, timeout=10.0)
    try:
        resp = client.get("/health", timeout=2.0)
    except httpx.HTTPError as exc:
        client.close()
        pytest.skip(f"no FraudShield API reachable at {API_URL}: {exc}")
    if resp.status_code != 200:
        client.close()
        pytest.skip(f"{API_URL}/health returned {resp.status_code}")
    yield client
    client.close()


def _predictions_total(client: httpx.Client) -> float:
    resp = client.get("/metrics")
    assert resp.status_code == 200
    return sum(float(v) for v in _COUNTER_RE.findall(resp.text))


def _transactions(n: int) -> list[dict]:
    from fraudshield.data import generate_transactions
    from fraudshield.schemas import RAW_COLUMNS

    df = generate_transactions(n_users=60, days=2, seed=7).head(n)
    now = datetime.now(UTC).isoformat()
    txns = df[RAW_COLUMNS].to_dict(orient="records")
    for t in txns:
        t["transaction_id"] = f"e2e_{uuid.uuid4().hex}"
        t["timestamp"] = now
        t["amount"] = float(t["amount"])
    return txns


def test_ready(api: httpx.Client) -> None:
    resp = api.get("/ready")
    if resp.status_code != 200:
        pytest.skip(f"API up but not ready (model not loaded?): {resp.status_code}")


def test_predict_50_and_metrics_count_them(api: httpx.Client) -> None:
    from fraudshield.schemas import PredictionResponse

    if api.get("/ready").status_code != 200:
        pytest.skip("API not ready")
    before = _predictions_total(api)
    txns = _transactions(N_TXNS)
    assert len(txns) == N_TXNS

    for txn in txns:
        resp = api.post("/predict", json=txn)
        assert resp.status_code == 200, resp.text
        pred = PredictionResponse.model_validate(resp.json())
        assert pred.transaction_id == txn["transaction_id"]
        assert 0.0 <= pred.fraud_probability <= 1.0
        assert 0.0 <= pred.threshold <= 1.0
        assert pred.model_version

    after = _predictions_total(api)
    # >= rather than == : other clients (stream consumer) may be scoring concurrently.
    assert after - before >= N_TXNS
