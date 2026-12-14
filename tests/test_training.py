"""Training pipeline tests on TINY data. MLflow (sqlite) and artifacts live in tmp dirs."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lightgbm")
pytest.importorskip("mlflow")

from mlflow import MlflowClient  # noqa: E402

from fraudshield.config import PROJECT_ROOT, get_settings  # noqa: E402
from fraudshield.data import generate_transactions  # noqa: E402
from fraudshield.features import FEATURE_NAMES, build_offline_features  # noqa: E402
from fraudshield.model_artifact import load_bundle, load_bundle_from_mlflow  # noqa: E402
from fraudshield.training.evaluate import best_business_threshold, evaluate  # noqa: E402
from fraudshield.training.registry import (  # noqa: E402
    get_champion_info,
    logged_model_id,
    register_and_maybe_promote,
    should_promote,
)
from fraudshield.training.train import run_training_pipeline, time_split  # noqa: E402

TINY = {"n_users": 300, "days": 10, "victim_rate": 0.3, "seed": 42}


# --------------------------------------------------------------------------- evaluate


def test_evaluate_business_math_hand_example():
    y = [1, 0, 1, 0, 0]
    s = [0.9, 0.8, 0.7, 0.2, 0.1]
    amt = [100, 50, 30, 10, 10]
    # values per cut: .9->100, .8->95, .7->125, .2->120, .1->115  => best = 0.7
    m = evaluate(y, s, amt, review_cost=5, recovery_rate=1.0)
    assert m["best_threshold"] == pytest.approx(0.7)
    assert m["threshold"] == pytest.approx(0.7)
    assert m["money_saved"] == pytest.approx(125)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(1.0)
    assert m["f1"] == pytest.approx(0.8)
    assert m["n_alerts"] == 3 and m["alert_rate"] == pytest.approx(0.6)
    assert m["fraud_amount_total"] == 130 and m["pct_fraud_amount_caught"] == pytest.approx(1.0)
    assert m["pr_auc"] == pytest.approx((1.0 + 2 / 3) / 2)  # AP = mean precision at each TP
    assert m["roc_auc"] == pytest.approx(5 / 6)

    # Fixed threshold (test-set mode) + recovery rate.
    m2 = evaluate(y, s, amt, review_cost=5, recovery_rate=0.5, threshold=0.85)
    assert m2["threshold"] == 0.85 and m2["n_alerts"] == 1
    assert m2["money_saved"] == pytest.approx(50)
    assert m2["recall"] == pytest.approx(0.5)


def test_threshold_handles_ties_and_flag_nothing():
    # Tied scores must be flagged together: cutting at 0.5 flags both rows.
    t, v = best_business_threshold([1, 0], [0.5, 0.5], [100, 1], review_cost=5, recovery_rate=1)
    assert t == 0.5 and v == pytest.approx(95)
    # Fraud too small to be worth a review -> flag nothing (threshold above every score).
    t, v = best_business_threshold([0, 1], [0.9, 0.1], [10, 1], review_cost=5, recovery_rate=1)
    assert t > 0.9 and v == 0.0


# --------------------------------------------------------------------------- split


@pytest.fixture(scope="module")
def tiny_features() -> pd.DataFrame:
    return build_offline_features(generate_transactions(**TINY))


def test_time_split_is_ordered_and_disjoint(tiny_features):
    sp = time_split(tiny_features)
    assert len(sp.train) + len(sp.val) + len(sp.test) == len(tiny_features)
    assert sp.train["timestamp"].max() < sp.val["timestamp"].min()
    assert sp.val["timestamp"].max() < sp.test["timestamp"].min()
    ids = [set(p["transaction_id"]) for p in (sp.train, sp.val, sp.test)]
    assert not (ids[0] & ids[1] or ids[1] & ids[2] or ids[0] & ids[2])
    n = len(tiny_features)
    assert abs(len(sp.train) / n - 0.70) < 0.02 and abs(len(sp.val) / n - 0.15) < 0.02


# --------------------------------------------------------------------------- end to end


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("train")
    real_artifacts = PROJECT_ROOT / "artifacts" / "model"
    existed_before = real_artifacts.exists()
    uri = f"sqlite:///{(root / 'mlflow.db').as_posix()}"
    result = run_training_pipeline(
        dataset="synthetic",
        n_trials=2,
        tracking_uri=uri,
        artifacts_dir=root / "artifacts",
        **TINY,
    )
    # Guard: tests must never touch the repo's real artifacts.
    assert real_artifacts.exists() == existed_before
    return {"result": result, "uri": uri, "root": root}


def test_pipeline_returns_contract_dict(trained):
    r = trained["result"]
    assert {"run_id", "model_version", "metrics", "promoted"} <= set(r)
    assert r["promoted"] is True and r["model_version"] == "1"
    m = r["metrics"]
    for key in (
        "pr_auc",
        "roc_auc",
        "recall_at_fpr_1pct",
        "precision",
        "recall",
        "f1",
        "best_threshold",
        "money_saved",
        "pct_fraud_amount_caught",
        "alert_rate",
    ):
        assert key in m
    assert 0 < m["pr_auc"] <= 1 and 0 < m["roc_auc"] <= 1
    assert r["model_type"] in {"logreg", "lightgbm", "xgboost", "lightgbm_tuned"}

    client = MlflowClient(tracking_uri=trained["uri"])
    run = client.get_run(r["run_id"])
    assert "test_pr_auc" in run.data.metrics and "n_train" in run.data.metrics
    plots = {Path(a.path).name for a in client.list_artifacts(r["run_id"], "plots")}
    assert {"pr_curve.png", "confusion_matrix.png", "score_distribution.png"} <= plots
    bundle = {Path(a.path).name for a in client.list_artifacts(r["run_id"], "bundle")}
    assert bundle == {"model.joblib", "metadata.json"}
    children = client.search_runs(
        [run.info.experiment_id], f"tags.mlflow.parentRunId = '{r['run_id']}'"
    )
    assert {c.data.tags["mlflow.runName"] for c in children} == {
        "logreg",
        "lightgbm",
        "xgboost",
        "lightgbm_tuned",
    }


def test_bundle_loads_and_predicts(trained, tiny_features):
    r = trained["result"]
    model, meta = load_bundle(trained["root"] / "artifacts" / "model")
    assert meta.model_version == r["model_version"] and meta.mlflow_run_id == r["run_id"]
    assert meta.threshold == pytest.approx(r["threshold"])
    proba = model.predict_proba(tiny_features[FEATURE_NAMES].head(50))[:, 1]
    assert proba.shape == (50,) and np.all((proba >= 0) & (proba <= 1))

    model2, meta2 = load_bundle_from_mlflow(trained["uri"], get_settings().registered_model_name)
    assert meta2.model_version == r["model_version"]
    np.testing.assert_allclose(
        model2.predict_proba(tiny_features[FEATURE_NAMES].head(50))[:, 1], proba
    )


def test_champion_challenger_refuses_worse_model(trained):
    s = get_settings()
    client = MlflowClient(tracking_uri=trained["uri"])
    champ = get_champion_info(client, s.registered_model_name, s.champion_alias)
    assert champ is not None and champ["version"] == trained["result"]["model_version"]
    champ_pr = champ["pr_auc"]
    exp_id = client.get_run(champ["run_id"]).info.experiment_id

    worse_run = client.create_run(exp_id).info.run_id
    out = register_and_maybe_promote(
        worse_run,
        {"pr_auc": champ_pr - 0.05},
        client,
        s.registered_model_name,
        s.champion_alias,
        model_uri=champ["source"],
    )
    assert out["promoted"] is False and out["model_version"] == "2"
    assert get_champion_info(client, s.registered_model_name)["version"] == champ["version"]

    # Within tolerance (-0.001) counts as "not worse" -> promoted.
    tie_run = client.create_run(exp_id).info.run_id
    out = register_and_maybe_promote(
        tie_run,
        {"pr_auc": champ_pr - 0.001},
        client,
        s.registered_model_name,
        s.champion_alias,
        model_uri=champ["source"],
    )
    assert out["promoted"] is True
    new = get_champion_info(client, s.registered_model_name)
    assert new["version"] == out["model_version"] == "3"
    assert new["pr_auc"] == pytest.approx(champ_pr - 0.001, abs=1e-6)


def test_registration_passes_logged_model_id_for_remote_servers():
    """A remote MLflow server rejects a `models:/m-...` source without model_id (compose bug)."""
    assert logged_model_id("models:/m-5391a665") == "m-5391a665"
    assert logged_model_id("runs:/abc/model") is None
    assert logged_model_id("models:/fraudshield-classifier/3") is None
    assert logged_model_id(None) is None

    calls: list[dict] = []

    class FakeClient:
        def get_registered_model(self, name):  # noqa: ANN001, ANN202
            return object()

        def get_model_version_by_alias(self, name, alias):  # noqa: ANN001, ANN202
            from mlflow.exceptions import MlflowException

            raise MlflowException("no alias")

        def create_model_version(self, **kwargs):  # noqa: ANN003, ANN202
            calls.append(kwargs)
            return type("MV", (), {"version": "1"})()

        def set_registered_model_alias(self, *args):  # noqa: ANN002, ANN202
            pass

        def set_model_version_tag(self, *args):  # noqa: ANN002, ANN202
            pass

    out = register_and_maybe_promote(
        "run1",
        {"pr_auc": 0.5},
        FakeClient(),
        "m",
        model_uri="models:/m-abc",  # type: ignore[arg-type]
    )
    assert out["promoted"] is True
    assert calls[0]["model_id"] == "m-abc" and calls[0]["source"] == "models:/m-abc"


def test_empty_registry_does_not_overwrite_stronger_served_model(trained, tmp_path, monkeypatch):
    """Regression (docker incident): a separate, EMPTY registry must not let a weaker challenger
    overwrite the model being served from artifacts/model."""
    import shutil

    from fraudshield.training import train as train_mod

    artifacts = tmp_path / "artifacts"
    shutil.copytree(Path(trained["result"]["bundle_dir"]), artifacts / "model")
    before = (artifacts / "model" / "metadata.json").read_text()
    # Pretend the served model is far better than any challenger on this window.
    monkeypatch.setattr(train_mod, "_score_served_bundle", lambda *_: 0.999)

    result = run_training_pipeline(
        dataset="synthetic",
        n_trials=0,
        tracking_uri=f"sqlite:///{(tmp_path / 'fresh.db').as_posix()}",  # empty registry
        artifacts_dir=artifacts,
        **TINY,
    )
    assert result["promoted"] is False
    assert (artifacts / "model" / "metadata.json").read_text() == before


def test_small_test_window_cannot_replace_served_model(trained, tmp_path, monkeypatch):
    """Regression (docker incident #2): a challenger trained on tiny data beat the served model
    on its own noisy test window. With an existing model, too few test frauds block promotion."""
    import shutil

    from fraudshield.training import train as train_mod

    artifacts = tmp_path / "artifacts"
    shutil.copytree(Path(trained["result"]["bundle_dir"]), artifacts / "model")
    before = (artifacts / "model" / "metadata.json").read_text()
    monkeypatch.setattr(train_mod, "_score_served_bundle", lambda *_: 0.0)  # challenger "wins"
    monkeypatch.setenv("FRAUDSHIELD_MIN_PROMOTION_TEST_POSITIVES", "100000")
    train_mod.get_settings.cache_clear()
    try:
        result = run_training_pipeline(
            dataset="synthetic",
            n_trials=0,
            tracking_uri=f"sqlite:///{(tmp_path / 'fresh.db').as_posix()}",
            artifacts_dir=artifacts,
            **TINY,
        )
    finally:
        train_mod.get_settings.cache_clear()
    assert result["promoted"] is False
    assert (artifacts / "model" / "metadata.json").read_text() == before


def test_promotion_baseline_takes_best_of_registry_and_served():
    from fraudshield.training.train import _promotion_baseline

    assert _promotion_baseline(None, None, None) is None
    assert _promotion_baseline(None, None, 0.9) == 0.9  # empty registry, served model exists
    assert _promotion_baseline({"pr_auc": 0.8}, None, 0.9) == 0.9
    assert _promotion_baseline({"pr_auc": 0.8}, 0.95, 0.9) == 0.95
    assert _promotion_baseline(None, None, float("nan")) is None


def test_should_promote_rule():
    assert should_promote(0.5, None)
    assert should_promote(0.799, 0.80)
    assert not should_promote(0.79, 0.80)
    assert not should_promote(math.nan, 0.1)


def test_training_flow_module_imports():
    path = PROJECT_ROOT / "pipelines" / "training_flow.py"
    spec = importlib.util.spec_from_file_location("training_flow", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert callable(mod.training_flow.fn)
