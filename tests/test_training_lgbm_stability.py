"""Regression test for the "LightGBM collapse" (untuned LightGBM, test PR-AUC 0.0068).

Root cause: LightGBM defaults ``reg_lambda=0`` / ``min_child_weight=1e-3`` combined with the full
neg/pos ``scale_pos_weight`` (~700) let the Newton leaf values ``-G/(H+lambda)`` diverge once
the negatives' hessians underflow: raw scores reach +-1e6 and every probability saturates to
0/1, destroying the ranking. See ``fraudshield.training.tune.lgbm_base_params``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

lgb = pytest.importorskip("lightgbm")

from sklearn.metrics import average_precision_score  # noqa: E402

from fraudshield.training.train import build_candidates  # noqa: E402
from fraudshield.training.tune import lgbm_base_params, tune_lightgbm  # noqa: E402

POS_RATE = 0.002


def _imbalanced(n: int, seed: int) -> tuple[pd.DataFrame, pd.Series]:
    """Rare positives that are learnable but overlap with negatives (like real fraud)."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < POS_RATE).astype(int)
    X = rng.normal(size=(n, 8))
    X[:, 0] += 2.5 * y
    X[:, 1] += 1.5 * y
    X[:, 2] = np.where(rng.random(n) < 0.5, X[:, 2] + y, X[:, 2])  # weak, noisy signal
    return pd.DataFrame(X, columns=[f"f{i}" for i in range(8)]), pd.Series(y)


@pytest.fixture(scope="module")
def data() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    X_tr, y_tr = _imbalanced(60_000, 1)
    X_te, y_te = _imbalanced(30_000, 2)
    return X_tr, y_tr, X_te, y_te


_UNTUNED = dict(
    n_estimators=400,
    learning_rate=0.05,
    num_leaves=31,
    min_child_samples=20,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
)


def _check_stable(model, X_te, y_te) -> float:
    raw = model.predict(X_te, raw_score=True)
    proba = model.predict_proba(X_te)[:, 1]
    assert np.abs(raw).max() < 100, f"leaf values diverged: max |raw score| = {np.abs(raw).max()}"
    assert len(np.unique(proba)) > 1000, "probabilities saturated (ranking destroyed)"
    return float(average_precision_score(y_te, proba))


def test_old_params_reproduce_the_collapse(data):
    """Guard that the test data actually exercises the failure mode."""
    X_tr, y_tr, X_te, _ = data
    n_pos = int(y_tr.sum())
    old = lgb.LGBMClassifier(
        objective="binary",
        scale_pos_weight=(len(y_tr) - n_pos) / n_pos,
        random_state=42,
        verbose=-1,
        **_UNTUNED,
    ).fit(X_tr, y_tr)
    assert np.abs(old.predict(X_te, raw_score=True)).max() > 1_000


def test_untuned_lightgbm_candidate_is_stable(data):
    X_tr, y_tr, X_te, y_te = data
    model = build_candidates(y_tr)["lightgbm"].fit(X_tr, y_tr)
    pr_auc = _check_stable(model, X_te, y_te)
    assert pr_auc > 10 * POS_RATE  # far better than random ranking


def test_base_params_have_regularisation_floor(data):
    _, y_tr, _, _ = data
    p = lgbm_base_params(y_tr)
    assert p["reg_lambda"] >= 1.0 and p["min_child_weight"] >= 1.0
    assert 1.0 <= p["scale_pos_weight"] < (len(y_tr) - y_tr.sum()) / y_tr.sum()


def test_tuned_lightgbm_is_stable(data):
    X_tr, y_tr, X_te, y_te = data
    params, best = tune_lightgbm(X_tr, y_tr, X_te, y_te, n_trials=3, seed=0, log_to_mlflow=False)
    assert params["reg_lambda"] >= 0.1 and params["min_child_weight"] >= 0.5
    _check_stable(lgb.LGBMClassifier(**params).fit(X_tr, y_tr), X_te, y_te)
