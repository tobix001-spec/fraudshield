"""Optuna (TPE) hyper-parameter search for LightGBM, optimising validation PR-AUC."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

logger = logging.getLogger(__name__)


def lgbm_base_params(y_train: pd.Series | np.ndarray, seed: int = 42) -> dict[str, Any]:
    """Defaults shared by the untuned and tuned LightGBM models."""
    y = np.asarray(y_train)
    n_pos = max(int(y.sum()), 1)
    return {
        "objective": "binary",
        "scale_pos_weight": (len(y) - n_pos) / n_pos,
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

    def objective(trial: optuna.Trial) -> float:
        params = {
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
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
            # Dampen the imbalance weight: full neg/pos often over-weights positives.
            "scale_pos_weight": base["scale_pos_weight"]
            * trial.suggest_float("pos_weight_factor", 0.1, 1.0, log=True),
        }
        model = lgb.LGBMClassifier(**params).fit(X_train, y_train)
        return float(average_precision_score(y_val, model.predict_proba(X_val)[:, 1]))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, timeout=timeout, show_progress_bar=False)

    best = dict(study.best_params)
    factor = best.pop("pos_weight_factor")
    params = {
        **base,
        **best,
        "subsample_freq": 1,
        "scale_pos_weight": base["scale_pos_weight"] * factor,
    }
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
