"""Tests for drift detection (PSI + Evidently) and the Prefect retrain-on-drift flow."""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from fraudshield.data.generator import generate_transactions
from fraudshield.features.compute import FEATURE_NAMES
from fraudshield.features.offline import build_offline_features
from fraudshield.monitoring.drift import (
    PREDICTION_COLUMN,
    compute_psi,
    load_frame,
    load_prediction_log,
    psi_report,
    run_drift_check,
)

ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- fixtures
def _stub_score(feats: pd.DataFrame) -> np.ndarray:
    """Deterministic stand-in for a model score (monotone in amount + risk flags)."""
    logit = (
        -7.0 + 0.9 * feats["log_amount"] + 1.5 * feats["is_new_device"] + 2.0 * feats["is_foreign"]
    )
    return 1.0 / (1.0 + np.exp(-logit.to_numpy()))


def _features(seed: int, **kwargs: Any) -> pd.DataFrame:
    df = build_offline_features(generate_transactions(n_users=200, days=7, seed=seed, **kwargs))
    df[PREDICTION_COLUMN] = _stub_score(df)
    return df


@pytest.fixture(scope="module")
def reference() -> pd.DataFrame:
    return _features(seed=1)


@pytest.fixture(scope="module")
def current_stable() -> pd.DataFrame:
    return _features(seed=2)


@pytest.fixture(scope="module")
def current_drifted() -> pd.DataFrame:
    return _features(seed=3, amount_shift=3.0, fraud_rate_multiplier=5)


# --------------------------------------------------------------------------- PSI
def test_psi_identical_is_zero() -> None:
    x = np.random.default_rng(0).lognormal(3, 1, 5000)
    assert compute_psi(x, x) == pytest.approx(0.0, abs=1e-12)


def test_psi_same_distribution_small_and_shift_large() -> None:
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 5000)
    assert compute_psi(ref, rng.normal(0, 1, 5000)) < 0.02
    assert compute_psi(ref, rng.normal(1.5, 1, 5000)) > 1.0


def test_psi_binary_and_unseen_values() -> None:
    ref = np.array([0.0] * 900 + [1.0] * 100)
    assert compute_psi(ref, ref.copy()) == pytest.approx(0.0, abs=1e-12)
    assert compute_psi(ref, np.array([0.0] * 500 + [1.0] * 500)) > 0.25
    # values never seen in reference land in the "unseen" bin -> large PSI, no crash
    assert compute_psi(ref, np.full(100, 7.0)) > 1.0
    assert np.isnan(compute_psi([], ref))


def test_psi_report_columns(reference: pd.DataFrame, current_drifted: pd.DataFrame) -> None:
    table = psi_report(reference, current_drifted, FEATURE_NAMES)
    assert list(table.columns) == ["feature", "psi", "drifted", "ref_mean", "cur_mean"]
    assert set(table["feature"]) == set(FEATURE_NAMES)
    assert table["psi"].is_monotonic_decreasing
    assert table.loc[table.feature == "amount", "drifted"].item()


# --------------------------------------------------------------------------- decision
def test_no_drift_does_not_retrain(reference: pd.DataFrame, current_stable: pd.DataFrame) -> None:
    result = run_drift_check(reference, current_stable)
    assert not result.should_retrain
    assert result.drift_share == 0.0
    assert result.prediction_psi is not None and result.prediction_psi < 0.1
    assert result.reasons == []


def test_drift_triggers_retrain(reference: pd.DataFrame, current_drifted: pd.DataFrame) -> None:
    result = run_drift_check(reference, current_drifted)
    assert result.should_retrain
    assert {"amount", "log_amount"} <= set(result.drifted_features)
    assert result.prediction_psi is not None and result.prediction_psi > 0.25
    json.dumps(result.to_dict())  # summary must be JSON-serialisable


def test_feature_share_rule_alone(reference: pd.DataFrame, current_drifted: pd.DataFrame) -> None:
    feats_only_ref = reference.drop(columns=[PREDICTION_COLUMN])
    feats_only_cur = current_drifted.drop(columns=[PREDICTION_COLUMN])
    result = run_drift_check(feats_only_ref, feats_only_cur, drift_share_threshold=0.1)
    assert result.prediction_psi is None
    assert result.should_retrain and "drift share" in result.reasons[0]
    strict = run_drift_check(feats_only_ref, feats_only_cur, drift_share_threshold=0.9)
    assert not strict.should_retrain


# --------------------------------------------------------------------------- loading
def _log_line(i: int, prob: float) -> str:
    feats = {name: float(i) for name in FEATURE_NAMES}
    return json.dumps(
        {
            "transaction_id": f"t_{i}",
            "user_id": "u_1",
            "txn_timestamp": "2026-01-01T00:00:00Z",
            "scored_at": "2026-01-01T00:00:01Z",
            "fraud_probability": prob,
            "is_fraud": prob > 0.5,
            "model_version": "3",
            "features": feats,
        }
    )


def test_load_prediction_log(tmp_path: Path) -> None:
    path = tmp_path / "predictions.jsonl"
    path.write_text(
        "\n".join([_log_line(0, 0.1), "", _log_line(1, 0.9), "{not json"]) + "\n", encoding="utf-8"
    )
    df = load_prediction_log(path)
    assert len(df) == 2
    assert set(FEATURE_NAMES) <= set(df.columns)
    assert "features" not in df.columns
    assert df["fraud_probability"].tolist() == [0.1, 0.9]
    assert df["amount"].tolist() == [0.0, 1.0]
    assert str(df["scored_at"].dt.tz) == "UTC"
    assert load_frame(path).shape == df.shape

    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    assert load_prediction_log(empty).empty


def test_load_frame_builds_features_from_raw_parquet(tmp_path: Path) -> None:
    raw = generate_transactions(n_users=20, days=2, seed=5)
    path = tmp_path / "raw.parquet"
    raw.to_parquet(path, index=False)
    df = load_frame(path)
    assert set(FEATURE_NAMES) <= set(df.columns)
    assert len(df) == len(raw)


# --------------------------------------------------------------------------- Evidently
def test_evidently_html_report(
    tmp_path: Path, reference: pd.DataFrame, current_drifted: pd.DataFrame
) -> None:
    pytest.importorskip("evidently")
    out = tmp_path / "reports" / "drift.html"
    result = run_drift_check(reference, current_drifted, out_html=out)
    if result.html_report is None:
        pytest.skip("Evidently failed to render the report in this environment")
    assert out.exists() and out.stat().st_size > 10_000
    assert result.should_retrain  # PSI decision unaffected by report generation


# --------------------------------------------------------------------------- Prefect flow
def _load_flow_module() -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(
        "retrain_on_drift", ROOT / "pipelines" / "retrain_on_drift.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def flow_module() -> types.ModuleType:
    pytest.importorskip("prefect")
    return _load_flow_module()


@pytest.fixture(scope="module")
def prefect_harness():  # type: ignore[no-untyped-def]
    from prefect.testing.utilities import prefect_test_harness

    with prefect_test_harness():
        yield


@pytest.fixture
def mocks(monkeypatch: pytest.MonkeyPatch, flow_module: types.ModuleType) -> dict[str, list]:
    calls: dict[str, list] = {"train": [], "reload": []}

    def fake_training(**kwargs: Any) -> dict[str, Any]:
        calls["train"].append(kwargs)
        return {"run_id": "abc", "model_version": "7", "metrics": {"pr_auc": 0.9}, "promoted": True}

    fake_train_mod = types.ModuleType("fraudshield.training.train")
    fake_train_mod.run_training_pipeline = fake_training  # type: ignore[attr-defined]
    if importlib.util.find_spec("fraudshield.training") is None:
        monkeypatch.setitem(
            sys.modules, "fraudshield.training", types.ModuleType("fraudshield.training")
        )
    monkeypatch.setitem(sys.modules, "fraudshield.training.train", fake_train_mod)

    def fake_reload(api_url: str, timeout: float = 30.0) -> dict[str, Any]:
        calls["reload"].append(api_url)
        return {"status": "reloaded", "model_version": "7"}

    monkeypatch.setattr(flow_module, "post_reload", fake_reload)
    return calls


@pytest.fixture(scope="module")
def frame_paths(
    tmp_path_factory: pytest.TempPathFactory,
    reference: pd.DataFrame,
    current_stable: pd.DataFrame,
    current_drifted: pd.DataFrame,
) -> dict[str, str]:
    d = tmp_path_factory.mktemp("frames")
    paths = {}
    for name, df in [("ref", reference), ("stable", current_stable), ("drift", current_drifted)]:
        paths[name] = str(d / f"{name}.parquet")
        df.to_parquet(paths[name], index=False)
    return paths


def test_flow_retrains_and_reloads_on_drift(
    prefect_harness: None,
    flow_module: types.ModuleType,
    mocks: dict[str, list],
    frame_paths: dict[str, str],
) -> None:
    summary = flow_module.retrain_on_drift(
        frame_paths["ref"],
        frame_paths["drift"],
        api_url="http://api:8000",
        dataset_kwargs={"n_users": 100},
    )
    assert summary["should_retrain"] and summary["retrained"]
    assert summary["promoted"] and summary["reloaded"]
    assert mocks["train"] == [{"promote": True, "n_users": 100}]
    assert mocks["reload"] == ["http://api:8000"]
    json.dumps(summary, default=str)


def test_flow_skips_without_drift(
    prefect_harness: None,
    flow_module: types.ModuleType,
    mocks: dict[str, list],
    frame_paths: dict[str, str],
) -> None:
    summary = flow_module.retrain_on_drift(
        frame_paths["ref"], frame_paths["stable"], api_url="http://api:8000"
    )
    assert not summary["should_retrain"] and not summary["retrained"]
    assert mocks["train"] == [] and mocks["reload"] == []


def test_flow_force_without_api_url(
    prefect_harness: None,
    flow_module: types.ModuleType,
    mocks: dict[str, list],
    frame_paths: dict[str, str],
) -> None:
    summary = flow_module.retrain_on_drift(frame_paths["ref"], frame_paths["stable"], force=True)
    assert summary["retrained"] and summary["promoted"] and not summary["reloaded"]
    assert len(mocks["train"]) == 1 and mocks["reload"] == []
