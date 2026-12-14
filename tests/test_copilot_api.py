"""Endpoint tests for /copilot (async job -> report, feedback, status, metrics). No network."""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from fraudshield.config import PROJECT_ROOT, Settings
from fraudshield.copilot.claude import ClaudeBackend
from fraudshield.copilot.config import CopilotSettings
from fraudshield.copilot.rag import KnowledgeBase
from fraudshield.data import generate_transactions
from fraudshield.features import FEATURE_NAMES, build_offline_features
from fraudshield.model_artifact import ModelMetadata, save_bundle
from fraudshield.serving.app import create_app

UNREACHABLE = "http://127.0.0.1:9"


@pytest.fixture(scope="module")
def artifacts_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    frame = build_offline_features(generate_transactions(n_users=80, days=5, victim_rate=0.3))
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    model.fit(frame[FEATURE_NAMES], frame["is_fraud"])
    root = tmp_path_factory.mktemp("artifacts")
    meta = ModelMetadata(model_version="api-lr-1", threshold=0.5, model_type="logistic_regression")
    save_bundle(model, meta, root / "model")
    return root


@pytest.fixture
def copilot_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> CopilotSettings:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    return CopilotSettings(
        _env_file=None,
        copilot_provider="offline",
        knowledge_dir=PROJECT_ROOT / "knowledge",
        ollama_url=UNREACHABLE,
        copilot_spend_path=tmp_path / "copilot" / "spend.jsonl",
        similar_cases_users=60,
        similar_cases_days=5,
        similar_cases_seed=3,
        copilot_reports_path=tmp_path / "copilot" / "reports.jsonl",
        copilot_feedback_path=tmp_path / "copilot" / "feedback.jsonl",
    )


def _make_app(artifacts_dir: Path, tmp_path: Path, monkeypatch, copilot_settings, backends=None):
    for name in ("MLFLOW_URL", "PROMETHEUS_URL", "GRAFANA_URL", "PREFECT_URL"):
        monkeypatch.setenv(f"FRAUDSHIELD_{name}", UNREACHABLE)
    monkeypatch.setenv("FRAUDSHIELD_KAFKA_HEALTH_ADDR", "127.0.0.1:9")
    settings = Settings(
        artifacts_dir=artifacts_dir,
        prediction_log_path=tmp_path / "logs" / "p.jsonl",
        redis_url=None,
        model_source="local",
    )
    app = create_app(settings)
    app.state.copilot_settings = copilot_settings
    if backends is not None:
        app.state.copilot_backends = backends
    return app


def _score(client: TestClient, n: int = 4) -> list[str]:
    ids = []
    for i in range(n):
        txn = {
            "transaction_id": f"t_api_{i}",
            "user_id": "u_api",
            "merchant_id": f"m_{i}",
            "amount": 25.0 + 400.0 * (i == n - 1),
            "timestamp": f"2026-02-01T10:{i:02d}:00Z",
            "txn_type": "TRANSFER" if i == n - 1 else "PAYMENT",
            "device_id": "d_new" if i == n - 1 else "d_1",
            "country": "BR" if i == n - 1 else "US",
            "home_country": "US",
        }
        assert client.post("/predict", json=txn).status_code == 200
        ids.append(txn["transaction_id"])
    return ids


def _wait_done(client: TestClient, job_id: str, timeout: float = 30.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        body = client.get(f"/copilot/report/{job_id}").json()
        if body["status"] in ("done", "failed"):
            return body  # type: ignore[no-any-return]
        time.sleep(0.05)
    raise AssertionError("copilot job did not finish")


def test_investigate_job_report_and_feedback(
    artifacts_dir, tmp_path, monkeypatch, copilot_settings
) -> None:
    app = _make_app(artifacts_dir, tmp_path, monkeypatch, copilot_settings)
    with TestClient(app) as client:
        tid = _score(client)[-1]
        resp = client.post(f"/copilot/investigate/{tid}")
        assert resp.status_code == 202
        job = resp.json()
        assert (
            job["provider"] == "offline" and job["report_url"] == f"/copilot/report/{job['job_id']}"
        )

        body = _wait_done(client, job["job_id"])
        assert body["status"] == "done", body["error"]
        report = body["report"]
        assert report["transaction_id"] == tid and report["label"] == "offline (no LLM)"
        assert report["recommended_action"] in ("block", "review", "allow")
        assert report["evidence"] and report["policy_citations"]
        assert {
            "summary",
            "confidence",
            "uncertainty_notes",
            "fraud_probability",
            "threshold",
            "tool_calls",
            "guardrail",
            "usage",
            "cost_usd",
        } <= set(report)

        # Same txn + provider -> the existing job is returned (no duplicate LLM spend).
        again = client.post(f"/copilot/investigate/{tid}").json()
        assert again["job_id"] == job["job_id"]
        forced = client.post(f"/copilot/investigate/{tid}", params={"force": "true"}).json()
        assert forced["job_id"] != job["job_id"]

        fb = client.post(
            f"/copilot/feedback/{job['job_id']}",
            json={
                "verdict": "override",
                "action": "allow",
                "analyst": "ana",
                "notes": "customer ok",
            },
        )
        assert fb.status_code == 201 and fb.json()["final_action"] == "allow"
        assert (
            client.post(f"/copilot/feedback/{job['job_id']}", json={"verdict": "approve"}).json()[
                "final_action"
            ]
            == report["recommended_action"]
        )
        assert (
            client.post(
                f"/copilot/feedback/{job['job_id']}", json={"verdict": "override"}
            ).status_code
            == 422
        )
        assert client.post("/copilot/feedback/nope", json={"verdict": "approve"}).status_code == 404

        metrics = client.get("/metrics").text
        assert (
            'fraudshield_copilot_investigations_total{outcome="ok",provider="offline"}' in metrics
        )
        assert 'fraudshield_copilot_feedback_total{verdict="override"} 1.0' in metrics
        assert "fraudshield_copilot_latency_seconds_bucket" in metrics

    lines = copilot_settings.copilot_feedback_path.read_text().splitlines()
    assert [json.loads(x)["verdict"] for x in lines] == ["override", "approve"]
    assert copilot_settings.copilot_reports_path.exists()


def test_errors_and_status(artifacts_dir, tmp_path, monkeypatch, copilot_settings) -> None:
    app = _make_app(artifacts_dir, tmp_path, monkeypatch, copilot_settings)
    with TestClient(app) as client:
        assert client.post("/copilot/investigate/missing").status_code == 404
        assert client.get("/copilot/report/missing").status_code == 404
        tid = _score(client, 1)[0]
        assert client.post(f"/copilot/investigate/{tid}?provider=gpt").status_code == 422
        # Claude is opt-in: refused unless FRAUDSHIELD_COPILOT_PROVIDER=claude.
        denied = client.post(f"/copilot/investigate/{tid}?provider=claude")
        assert denied.status_code == 403 and "opt-in" in denied.json()["detail"]
        st = client.get("/copilot/status").json()
        assert st["enabled"] and st["default_provider"] == "offline"
        assert st["providers"]["claude"]["available"] is False
        assert st["providers"]["claude"]["budget_usd_per_day"] == 0.50
        assert st["providers"]["claude"]["spent_today_usd"] == 0.0
        assert st["providers"]["local"]["available"] is False
        assert st["knowledge"]["sections"] > 10


def test_claude_provider_through_the_api(
    artifacts_dir, tmp_path, monkeypatch, copilot_settings
) -> None:
    requests: list[dict[str, Any]] = []
    holder: dict[str, str] = {}

    def create(**kwargs: Any) -> Any:
        requests.append(kwargs)
        tid = holder["tid"]
        usage = SimpleNamespace(
            input_tokens=50,
            output_tokens=10,
            cache_read_input_tokens=0,
            cache_creation_input_tokens=0,
        )
        if len(requests) == 1:
            block = SimpleNamespace(
                type="tool_use", id="tu0", name="get_transaction", input={"transaction_id": tid}
            )
            return SimpleNamespace(stop_reason="tool_use", content=[block], usage=usage)
        report = {
            "summary": "Transfer abroad from a new device.",
            "suspected_pattern": "account_takeover",
            "evidence": [
                {
                    "claim": "New device",
                    "source_tool": "get_transaction",
                    "feature": "is_new_device",
                    "value": 1.0,
                }
            ],
            "policy_citations": [{"id": "escalation_policy#decision-matrix", "reason": "matrix"}],
            "recommended_action": "review",
            "confidence": 0.7,
            "uncertainty_notes": [],
        }
        text = SimpleNamespace(type="text", text=json.dumps(report))
        return SimpleNamespace(stop_reason="end_turn", content=[text], usage=usage)

    client_stub = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=create)))
    settings = copilot_settings.model_copy(update={"copilot_provider": "claude"})
    kb = KnowledgeBase.from_dir(settings.knowledge_dir)
    backends = {"claude": ClaudeBackend(settings, kb, client=client_stub)}
    app = _make_app(artifacts_dir, tmp_path, monkeypatch, settings, backends)
    with TestClient(app) as client:
        holder["tid"] = _score(client)[-1]
        job = client.post(
            f"/copilot/investigate/{holder['tid']}", params={"provider": "claude"}
        ).json()
        body = _wait_done(client, job["job_id"])
        report = body["report"]
        assert report["produced_by"] == "claude" and report["model"] == "claude-haiku-5-5"
        assert report["usage"]["input_tokens"] == 100 and report["cost_usd"] > 0
        assert all(r["max_tokens"] <= 2048 for r in requests)
        assert "fraudshield_copilot_tokens_total" in client.get("/metrics").text


def test_predict_path_does_not_touch_copilot(
    artifacts_dir, tmp_path, monkeypatch, copilot_settings
) -> None:
    """The LLM is never in /predict: scoring works and no copilot job is created."""
    app = _make_app(artifacts_dir, tmp_path, monkeypatch, copilot_settings)
    with TestClient(app) as client:
        _score(client, 3)
        assert app.state.copilot.jobs.stats() == {}
        frame = pd.read_json(tmp_path / "logs" / "p.jsonl", lines=True)
        assert len(frame) == 3
