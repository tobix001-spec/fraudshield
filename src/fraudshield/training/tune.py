"""Optuna (TPE) hyper-parameter search for LightGBM, optimising validation PR-AUC."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

logger = logging.getLogger(__name__)


def neg_pos_ratio(y_train: pd.Series | np.ndarray) -> float:
    y = np.asarray(y_train)
    n_pos = max(int(y.sum()), 1)
    return max((len(y) - n_pos) / n_pos, 1.0)


def lgbm_base_params(y_train: pd.Series | np.ndarray, seed: int = 42) -> dict[str, Any]:
    """Defaults shared by the untuned and tuned LightGBM models.

    Why these values (the "LightGBM collapse", test PR-AUC 0.0068): LightGBM's leaf value is
    the Newton step ``-G / (H + reg_lambda)``. Its defaults are ``reg_lambda=0`` and
    ``min_child_weight=1e-3``; with the full neg/pos ``scale_pos_weight`` (~725 at 0.14% fraud)
    the positives' gradients are huge while, after a few trees, the confident negatives'
    hessians ``p(1-p)`` underflow to ~0. Leaves then get values in the millions, raw scores
    reach +-1e6 and every probability saturates to exactly 0 or 1 (16 distinct test scores),
    so the ranking - and PR-AUC - is destroyed. XGBoost was immune only because its defaults
    are ``reg_lambda=1`` and ``min_child_weight=1``.

    Fix: an L2 floor on the denominator (``reg_lambda``), a minimum hessian per leaf, and a
    dampened (sqrt) class weight. PR-AUC is a ranking metric and the decision threshold is
    chosen on validation, so heavy re-weighting buys nothing but instability.
    """
    return {
        "objective": "binary",
        "scale_pos_weight": float(np.sqrt(neg_pos_ratio(y_train))),
        "reg_lambda": 1.0,
        "min_child_weight": 1.0,
        "random_state": seed,
        "n_jobs": -1,
        "verbose": -1,
    }


def tune_lightgbm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    n_trials: int = 30,
    timeout: float | None = 600,
    seed: int = 42,
    log_to_mlflow: bool = True,
) -> tuple[dict[str, Any], float]:
    """Search LightGBM hyper-parameters with TPE; return ``(best_params, best_val_pr_auc)``.

    ``best_params`` is a complete kwargs dict for ``lightgbm.LGBMClassifier`` (base params
    included). If an MLflow run is active and ``log_to_mlflow`` is set, the best params are
    logged with a ``tuned_`` prefix together with ``tune_best_val_pr_auc``.
    """
    import lightgbm as lgb
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    base = lgbm_base_params(y_train, seed)
    max_pos_weight = max(neg_pos_ratio(y_train), 1.0 + 1e-6)

    def objective(trial: optuna.Trial) -> float:
        params: dict[str, Any] = {
            **base,
            "n_estimators": trial.suggest_int("n_estimators", 100, 800, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
            "max_depth": trial.suggest_int("max_depth", -1, 12),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 200, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            # Keep an L2 floor: reg_lambda ~ 0 lets leaf values diverge (see lgbm_base_params).
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 10.0, log=True),
            "min_child_weight": trial.suggest_float("min_child_weight", 0.5, 20.0, log=True),
            # Class weight between none (1) and the full neg/pos ratio, on a log scale.
            "scale_pos_weight": trial.suggest_float(
                "scale_pos_weight", 1.0, max_pos_weight, log=True
            ),
        }
        model = lgb.LGBMClassifier(**params).fit(X_train, y_train)
        proba = np.asarray(model.predict_proba(X_val))  # stubs type it as ndarray | list
        return float(average_precision_score(y_val, proba[:, 1]))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, timeout=timeout, show_progress_bar=False)

    params: dict[str, Any] = {**base, **study.best_params, "subsample_freq": 1}
    logger.info("Optuna: %d trials, best val PR-AUC=%.4f", len(study.trials), study.best_value)

    if log_to_mlflow:
        import mlflow

        if mlflow.active_run() is not None:
            mlflow.log_params({f"tuned_{k}": v for k, v in params.items()})
            mlflow.log_metrics(
                {
                    "tune_best_val_pr_auc": float(study.best_value),
                    "tune_n_trials": float(len(study.trials)),
                }
            )
    return params, float(study.best_value)
