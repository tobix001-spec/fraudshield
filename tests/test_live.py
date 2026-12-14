"""Tests for the /live Pipeline Control Room router (tiny LR bundle, temp prediction log)."""

from __future__ import annotations

import json
import random
import socket
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from fraudshield.config import Settings
from fraudshield.data import generate_transactions
from fraudshield.features import FEATURE_NAMES, build_offline_features
from fraudshield.model_artifact import ModelMetadata, save_bundle
from fraudshield.schemas import PredictionLogRecord
from fraudshield.serving.app import create_app
from fraudshield.serving.live import PAGE_PATH, build_attack, explain_frame, histogram_quantile

UNREACHABLE = "http://127.0.0.1:9"  # discard port: nothing listens there


@pytest.fixture(scope="module")
def training_frame() -> pd.DataFrame:
    return build_offline_features(generate_transactions(n_users=100, days=5, victim_rate=0.3))


@pytest.fixture(scope="module")
def artifacts_dir(tmp_path_factory: pytest.TempPathFactory, training_frame: pd.DataFrame) -> Path:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    model.fit(training_frame[FEATURE_NAMES], training_frame["is_fraud"])
    root = tmp_path_factory.mktemp("artifacts")
    meta = ModelMetadata(model_version="live-lr-1", threshold=0.5, model_type="logistic_regression")
    save_bundle(model, meta, root / "model")
    return root


@pytest.fixture
def settings(artifacts_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    for name in ("MLFLOW_URL", "PROMETHEUS_URL", "GRAFANA_URL", "PREFECT_URL"):
        monkeypatch.setenv(f"FRAUDSHIELD_{name}", UNREACHABLE)
    monkeypatch.setenv("FRAUDSHIELD_KAFKA_HEALTH_ADDR", "127.0.0.1:9")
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


def _txn(i: int, user: str = "u_1", minute: int = 0, amount: float = 42.0) -> dict:
    return {
        "transaction_id": f"t_{i}",
        "user_id": user,
        "merchant_id": "m_1",
        "amount": amount,
        "timestamp": f"2026-02-01T10:{minute:02d}:00Z",
        "txn_type": "PAYMENT",
        "device_id": "d_1",
        "country": "US",
        "home_country": "US",
    }


def _wait_for(predicate, timeout: float = 10.0, interval: float = 0.1):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(interval)
    raise AssertionError("condition not met in time")


def _sse_events(lines) -> list[tuple[str, dict]]:
    events, name = [], None
    for line in lines:
        if line.startswith("event: "):
            name = line.removeprefix("event: ")
        elif line.startswith("data: ") and name:
            events.append((name, json.loads(line.removeprefix("data: "))))
            name = None
    return events


# --------------------------------------------------------------------------- page
def test_page_is_served_self_contained(client: TestClient):
    r = client.get("/live/")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    html = r.text
    assert "Pipeline control room" in html
    assert "<script src" not in html and "<link" not in html  # no CDN / external assets
    assert PAGE_PATH.stat().st_size < 1_000_000


def test_probe_tcp_works_on_event_loops_without_happy_eyeballs(monkeypatch: pytest.MonkeyPatch):
    """uvloop (the Docker image's loop) rejects happy_eyeballs_delay; the probe must not 500."""
    import asyncio

    from fraudshield.serving import live as live_mod

    real_open = asyncio.open_connection

    async def uvloop_like(host, port, **kwargs):  # type: ignore[no-untyped-def]
        if "happy_eyeballs_delay" in kwargs:
            raise TypeError("create_connection() got an unexpected keyword argument")
        return await real_open(host, port, **kwargs)

    monkeypatch.setattr(live_mod.asyncio, "open_connection", uvloop_like)
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen()
    try:
        port = server.getsockname()[1]
        result = asyncio.run(live_mod.probe_tcp(f"127.0.0.1:{port}"))
        assert result.ok, result.detail
    finally:
        server.close()


def test_page_case_drawer_uses_the_copilot_contract(client: TestClient):
    """The case drawer's copilot section calls the /copilot routes the router actually serves."""
    html = client.get("/live/").text
    for route in ("/status", "/investigate/", "/feedback/"):
        assert route in html
    assert 'API + "/copilot"' in html and "job.report_url" in html
    paths = set(client.get("/openapi.json").json()["paths"])
    assert {
        "/copilot/status",
        "/copilot/investigate/{transaction_id}",
        "/copilot/report/{job_id}",
        "/copilot/feedback/{job_id}",
    } <= paths


# --------------------------------------------------------------------------- status
def test_status_shape_and_honest_unreachable(client: TestClient):
    body = client.get("/live/status").json()
    comps = body["components"]
    expected = {
        "producer", "kafka", "consumer", "api", "features", "model", "decision", "alerts",
        "simulator", "mlflow", "prometheus", "grafana", "drift", "retrain",
    }  # fmt: skip
    assert set(comps) == expected
    for c in comps.values():
        assert c["status"] in {"up", "idle", "degraded", "down", "not_running"}
        assert {"label", "probe", "detail"} <= set(c)
    assert comps["api"]["status"] == "up"
    assert comps["model"]["status"] == "up" and comps["model"]["model_version"] == "live-lr-1"
    assert comps["decision"]["threshold"] == 0.5
    for name in ("kafka", "producer", "consumer", "alerts", "mlflow", "prometheus", "grafana"):
        assert comps[name]["status"] == "not_running", name  # never a fake green light
    assert body["mode"] == "idle"


def test_status_turns_down_after_being_up(client: TestClient):
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen()
    live = client.app.state.live
    live.targets.kafka_addr = f"127.0.0.1:{server.getsockname()[1]}"
    assert client.get("/live/status").json()["components"]["kafka"]["status"] == "up"
    server.close()
    live._status_cache = None  # skip the 2 s cache
    assert client.get("/live/status").json()["components"]["kafka"]["status"] == "down"


# --------------------------------------------------------------------------- stream
def test_sse_backfill_and_live_batches(client: TestClient, settings: Settings):
    for i in range(3):
        assert client.post("/predict", json=_txn(i, minute=i)).status_code == 200
    _wait_for(lambda: client.get("/live/summary").json()["log"]["records_seen"] >= 3)

    # Another process (e.g. the docker API) appends to the same log while we are connected.
    external = PredictionLogRecord(
        transaction_id="t_external",
        user_id="u_ext",
        txn_timestamp=datetime(2026, 2, 1, 11, tzinfo=UTC),
        scored_at=datetime.now(UTC),
        fraud_probability=0.9,
        is_fraud=True,
        model_version="other",
        features={f: 1.0 for f in FEATURE_NAMES},
    )

    def write_external() -> None:
        with settings.prediction_log_path.open("a", encoding="utf-8") as fh:
            fh.write(external.model_dump_json() + "\n")

    timer = threading.Timer(0.5, write_external)
    timer.start()
    with client.stream("GET", "/live/stream?max_events=2") as resp:
        assert resp.headers["content-type"].startswith("text/event-stream")
        events = _sse_events(resp.iter_lines())
    timer.join()

    (hello_name, hello), (batch_name, batch) = events
    assert hello_name == "hello"
    assert [r["id"] for r in hello["records"]] == ["t_0", "t_1", "t_2"]
    assert all(r["src"] == "stream" and r["type"] == "PAYMENT" for r in hello["records"])
    assert batch_name == "batch"
    rec = batch["records"][0]
    assert rec["id"] == "t_external" and rec["flag"] is True and rec["p"] == 0.9
    assert rec["signals"]["up"], "flagged rows carry model-based risk signals"


# --------------------------------------------------------------------------- explain
def test_explain_returns_sorted_contributions(client: TestClient):
    client.post("/predict", json=_txn(1, amount=900.0))
    _wait_for(lambda: client.get("/live/summary").json()["log"]["records_seen"] >= 1)
    body = client.get("/live/explain/t_1?top_k=5").json()
    assert body["method"].startswith("linear")
    assert body["units"] == "log-odds"
    contribs = [c["contribution"] for c in body["contributions"]]
    assert len(contribs) == 5
    assert [abs(c) for c in contribs] == sorted((abs(c) for c in contribs), reverse=True)
    assert body["contributions"][0]["feature"] in FEATURE_NAMES
    assert client.get("/live/explain/nope").status_code == 404


def test_explain_frame_xgboost_is_additive(training_frame: pd.DataFrame):
    xgb = pytest.importorskip("xgboost")
    x, y = training_frame[FEATURE_NAMES], training_frame["is_fraud"]
    model = xgb.XGBClassifier(n_estimators=8, max_depth=3).fit(x, y)
    frame = x.head(5)
    expl = explain_frame(model, frame)
    assert expl is not None and "TreeSHAP" in expl.method
    margin = model.predict(frame, output_margin=True)
    np.testing.assert_allclose(expl.contributions.sum(axis=1) + expl.base_value, margin, rtol=1e-4)


def test_explain_frame_unknown_model_returns_none():
    class Opaque:
        def predict_proba(self, x):  # pragma: no cover - never called
            return np.zeros((len(x), 2))

    frame = pd.DataFrame([[0.0] * len(FEATURE_NAMES)], columns=FEATURE_NAMES)
    assert explain_frame(Opaque(), frame) is None


# --------------------------------------------------------------------------- simulator
def test_simulate_start_records_scoreboard_stop(client: TestClient, settings: Settings):
    r = client.post("/live/simulate", json={"action": "start", "rate": 200, "victim_rate": 0.3})
    assert r.status_code == 200 and r.json()["running"] is True
    summary = _wait_for(
        lambda: (
            (s := client.get("/live/summary").json())["simulator"]["scoreboard"]["n"] >= 150 and s
        ),
        timeout=20,
    )
    assert summary["mode"] == "simulator"
    stopped = client.post("/live/simulate", json={"action": "stop"}).json()
    assert stopped["running"] is False

    sb = stopped["scoreboard"]
    assert sb["tp"] + sb["fp"] + sb["fn"] + sb["tn"] == sb["n"] == stopped["sent"]
    assert sb["tp"] + sb["fn"] == sum(p["total"] for p in sb["by_pattern"].values())
    assert sb["tp"] == sum(p["caught"] for p in sb["by_pattern"].values())
    assert sb["fraud_amount_caught"] + sb["fraud_amount_missed"] >= 0
    # same code path as /predict: metrics registry and prediction log saw every txn
    traffic = client.get("/live/summary").json()["traffic"]
    assert traffic["total_scored"] == stopped["sent"]
    logged = settings.prediction_log_path.read_text(encoding="utf-8").splitlines()
    assert len(logged) == stopped["sent"]
    assert all(json.loads(line)["transaction_id"].startswith("sim-") for line in logged)

    # Window size derived from what was actually scored, so the test doesn't depend on CPU speed.
    n = stopped["sent"] // 2
    assert n >= 10, f"simulator scored too few txns: {stopped['sent']}"
    # The log-tailing hub ingests asynchronously; wait until it has caught up with the file.
    drift = _wait_for(
        lambda: (
            d
            if (d := client.get(f"/live/drift?n={n}").json())["total_seen"] >= stopped["sent"]
            else None
        )
    )
    assert drift["status"] in {"stable", "drift"}
    assert drift["n_reference"] == drift["n_current"] == n
    assert isinstance(drift["should_retrain"], bool)


def test_simulate_validates_input(client: TestClient):
    assert client.post("/live/simulate", json={"action": "jump"}).status_code == 422
    assert client.post("/live/simulate", json={"action": "start", "rate": 0}).status_code == 422
    assert client.post("/live/simulate", json={"action": "inject"}).status_code == 422
    bad = {"action": "inject", "pattern": "phishing"}
    assert client.post("/live/simulate", json=bad).status_code == 422


@pytest.mark.parametrize("pattern", ["account_takeover", "card_testing", "stealth"])
def test_build_attack_uses_generator_pattern(pattern: str):
    now = pd.Timestamp("2026-12-14T12:00:00Z")
    history, attack = build_attack(pattern, random.Random(7), now)
    assert len(history) >= 3 and (history["is_fraud"] == 0).all()
    assert len(attack) >= 1 and (attack["fraud_pattern"] == pattern).all()
    assert attack["timestamp"].max() == now  # attack ends now, history precedes it
    assert history["timestamp"].max() < attack["timestamp"].min()


def test_inject_attack_is_scored_labelled_and_reported(client: TestClient, settings: Settings):
    r = client.post("/live/simulate", json={"action": "inject", "pattern": "card_testing"})
    assert r.status_code == 200
    body = r.json()
    attack = body["attack"]
    assert attack["pattern"] == "card_testing" and attack["n_txns"] >= 4
    assert body["running"] is False  # injection does not need the background simulator

    done = _wait_for(
        lambda: next(
            (
                a
                for a in client.get("/live/summary").json()["simulator"]["attacks"]
                if a["id"] == attack["id"] and a["done"]
            ),
            None,
        ),
        timeout=20,
    )
    assert done["scored"] == done["n_txns"] and done["error"] is None
    assert done["verdict"] in {"caught", "partly_caught", "missed"}
    assert done["flagged"] == sum(r["flagged"] for r in done["results"])
    assert all(r["latency_ms"] > 0 for r in done["results"])

    # Scored through the /predict path: logged, counted and labelled for the scoreboard.
    logged = [
        json.loads(line)
        for line in settings.prediction_log_path.read_text(encoding="utf-8").splitlines()
    ]
    assert [rec["transaction_id"] for rec in logged] == done["txn_ids"]
    assert all(rec["user_id"] == done["user"] for rec in logged)
    sb = client.get("/live/summary").json()["simulator"]["scoreboard"]
    assert sb["tp"] + sb["fn"] == done["n_txns"] and sb["tp"] == done["flagged"]
    assert sb["by_pattern"]["card_testing"]["total"] == done["n_txns"]

    # The SSE feed carries ground truth for the injected transactions.
    _wait_for(lambda: client.get("/live/summary").json()["log"]["records_seen"] >= len(logged))
    with client.stream("GET", "/live/stream?max_events=1") as resp:
        (_, hello), *_ = _sse_events(resp.iter_lines())
    truths = {rec["id"]: rec.get("truth") for rec in hello["records"]}
    assert truths[done["txn_ids"][0]]["pattern"] == "card_testing"
    # ...and the alert backfill holds every attack txn (all fraudulent), oldest first.
    assert [rec["id"] for rec in hello["alerts"]] == done["txn_ids"]


def test_drift_needs_enough_data(client: TestClient):
    body = client.get("/live/drift?n=50").json()
    assert body["status"] == "insufficient_data"


def test_summary_without_traffic(client: TestClient):
    s = client.get("/live/summary").json()
    assert s["mode"] == "idle"
    assert s["traffic"]["total_scored"] == 0
    assert s["simulator"]["running"] is False and s["simulator"]["scoreboard"]["n"] == 0
    assert len(s["traffic"]["score_histogram"]) > 0


# --------------------------------------------------------------------------- helpers
def test_histogram_quantile_matches_prometheus_semantics():
    buckets = [(0.001, 0.0), (0.01, 50.0), (0.1, 100.0), (float("inf"), 100.0)]
    assert histogram_quantile(0.5, buckets) == pytest.approx(0.01)
    assert histogram_quantile(0.25, buckets) == pytest.approx(0.0055)
    assert histogram_quantile(0.99, buckets) == pytest.approx(0.0982)
    assert histogram_quantile(0.5, [(0.1, 0.0), (float("inf"), 0.0)]) is None


def test_root_redirects_to_dashboard(tmp_path):
    from fastapi.testclient import TestClient

    from fraudshield.serving.app import create_app

    client = TestClient(create_app())
    r = client.get("/", follow_redirects=False)
    assert r.status_code in (302, 307) and r.headers["location"] == "/live/"
    assert client.get("/favicon.ico").status_code == 204
