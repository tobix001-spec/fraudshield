"""End-to-end training pipeline.

load_dataset -> validate -> build_offline_features -> time split (70/15/15)
-> train LogReg baseline / LightGBM / XGBoost (+ Optuna-tuned LightGBM)
-> select on validation PR-AUC -> business-optimal threshold on validation
-> final metrics on test -> MLflow (params, metrics, plots, model, bundle)
-> register version -> champion/challenger promotion.

CLI (real run, needs user approval - see MEMORY.md section 7):
    python -m fraudshield.training.train --dataset synthetic --n-users 5000 --days 60 --n-trials 30
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import shutil
import tempfile
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fraudshield.config import get_settings
from fraudshield.data import load_dataset, validate_transactions
from fraudshield.features import FEATURE_NAMES, build_offline_features
from fraudshield.model_artifact import BUNDLE_ARTIFACT_PATH, ModelMetadata, load_bundle, save_bundle
from fraudshield.schemas import LABEL_COLUMN
from fraudshield.training.evaluate import (
    evaluate,
    plot_confusion_matrix,
    plot_pr_curve,
    plot_score_distribution,
    plot_shap_summary,
)
from fraudshield.training.registry import get_champion_info, register_and_maybe_promote
from fraudshield.training.tune import lgbm_base_params, neg_pos_ratio, tune_lightgbm

logger = logging.getLogger(__name__)

BASELINE_NAME = "logreg"
MODEL_ARTIFACT_NAME = "model"


# --------------------------------------------------------------------------- data


@dataclass
class TimeSplit:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame

    def stats(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name, df in (("train", self.train), ("val", self.val), ("test", self.test)):
            out[f"n_{name}"] = int(len(df))
            out[f"n_fraud_{name}"] = int(df[LABEL_COLUMN].sum())
            out[f"fraud_rate_{name}"] = float(df[LABEL_COLUMN].mean())
            out[f"start_{name}"] = str(df["timestamp"].min())
            out[f"end_{name}"] = str(df["timestamp"].max())
        return out


def load_validated_data(
    dataset: str = "synthetic", data_path: str | Path | None = None, **dataset_kwargs: Any
) -> pd.DataFrame:
    """Load raw transactions and run the data-quality gate; raises ValueError on failure."""
    df = load_dataset(dataset, path=data_path, **dataset_kwargs)
    report = validate_transactions(df)
    for w in report.warnings:
        logger.warning("data validation: %s", w)
    if not report.ok:
        raise ValueError(f"data validation failed: {report.errors}")
    return df


def time_split(
    features: pd.DataFrame, train_frac: float = 0.70, val_frac: float = 0.15
) -> TimeSplit:
    """Chronological split. Boundaries are timestamps, so no timestamp spans two splits
    (train.max < val.min <= val.max < test.min). Never shuffles."""
    if not 0 < train_frac < train_frac + val_frac < 1:
        raise ValueError("need 0 < train_frac < train_frac + val_frac < 1")
    df = features.sort_values(["timestamp", "transaction_id"], kind="stable").reset_index(drop=True)
    ts = df["timestamp"]
    n = len(df)
    t_val = ts.iloc[int(n * train_frac)]
    t_test = ts.iloc[int(n * (train_frac + val_frac))]
    split = TimeSplit(
        train=df[ts < t_val].reset_index(drop=True),
        val=df[(ts >= t_val) & (ts < t_test)].reset_index(drop=True),
        test=df[ts >= t_test].reset_index(drop=True),
    )
    for name, part in (("train", split.train), ("val", split.val), ("test", split.test)):
        if part.empty or part[LABEL_COLUMN].nunique() < 2:
            raise ValueError(f"{name} split is empty or has a single class; use more data")
    return split


def xy(df: pd.DataFrame, feature_names: list[str] | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """(X, y). `feature_names` defaults to the served FEATURE_NAMES (A/B runs pass a subset)."""
    cols = FEATURE_NAMES if feature_names is None else feature_names
    return df[cols].astype("float64"), df[LABEL_COLUMN].astype(int)


# --------------------------------------------------------------------------- models


def build_candidates(y_train: pd.Series, seed: int = 42) -> dict[str, Any]:
    """Untrained candidate estimators. All accept DataFrame[FEATURE_NAMES] in predict_proba."""
    import lightgbm as lgb
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBClassifier

    base = lgbm_base_params(y_train, seed)
    return {
        BASELINE_NAME: Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(class_weight="balanced", max_iter=2000, random_state=seed),
                ),
            ]
        ),
        "lightgbm": lgb.LGBMClassifier(
            **base,
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=20,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
        ),
        "xgboost": XGBClassifier(
            n_estimators=400,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            # Full neg/pos weight is stable here: XGBoost's defaults reg_lambda=1 and
            # min_child_weight=1 bound the leaf values (unlike LightGBM's, see tune.py).
            scale_pos_weight=neg_pos_ratio(y_train),
            eval_metric="aucpr",
            tree_method="hist",
            n_jobs=-1,
            random_state=seed,
        ),
    }


def _loggable_params(model: Any) -> dict[str, Any]:
    est = model.steps[-1][1] if hasattr(model, "steps") else model
    return {
        k: v
        for k, v in est.get_params().items()
        if v is None or isinstance(v, (bool, int, float, str))
    }


def _finite(metrics: dict[str, float], prefix: str = "") -> dict[str, float]:
    return {
        f"{prefix}{k}": float(v)
        for k, v in metrics.items()
        if isinstance(v, (int, float)) and math.isfinite(v)
    }


def _pip_requirements() -> list[str]:
    reqs = []
    for pkg in ("scikit-learn", "lightgbm", "xgboost", "pandas", "numpy"):
        try:
            reqs.append(f"{pkg}=={version(pkg)}")
        except PackageNotFoundError:
            reqs.append(pkg)
    return reqs


# --------------------------------------------------------------------------- mlflow setup


def configure_mlflow(tracking_uri: str, experiment: str, artifacts_dir: Path) -> Any:
    """Point MLflow at ``tracking_uri`` and select ``experiment``; returns an MlflowClient.

    MLflow >= 3.x refuses the ``file:`` backend unless MLFLOW_ALLOW_FILE_STORE is set, so we
    opt in for file URIs (the project default). For database backends a new experiment stores
    its artifacts under ``artifacts_dir/mlartifacts`` instead of the CWD.
    """
    import mlflow
    from mlflow import MlflowClient

    if tracking_uri.startswith("file:") or "://" not in tracking_uri:
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    if client.get_experiment_by_name(experiment) is None:
        location = None
        if tracking_uri.split(":", 1)[0] in {"sqlite", "postgresql", "mysql", "mssql"}:
            location = (Path(artifacts_dir).resolve() / "mlartifacts").as_uri()
        client.create_experiment(experiment, artifact_location=location)
    mlflow.set_experiment(experiment)
    return client


def _score_champion_on(
    client: Any, tracking_uri: str, model_name: str, alias: str, X: pd.DataFrame, y: pd.Series
) -> tuple[dict[str, Any] | None, float | None]:
    """Re-score the current champion on the challenger's test window (fair comparison)."""
    import mlflow
    from sklearn.metrics import average_precision_score

    info = get_champion_info(client, model_name, alias)
    if info is None:
        return None, None
    try:
        local = mlflow.artifacts.download_artifacts(
            run_id=info["run_id"],
            artifact_path=BUNDLE_ARTIFACT_PATH,
            tracking_uri=tracking_uri,
        )
        model, _ = load_bundle(local)
        return info, float(average_precision_score(y, model.predict_proba(X)[:, 1]))
    except Exception as exc:  # e.g. feature set changed -> fall back to stored tag
        logger.warning(
            "could not re-score champion v%s (%s); using its pr_auc tag", info["version"], exc
        )
        return info, None


def _score_served_bundle(bundle_dir: Path, X: pd.DataFrame, y: pd.Series) -> float | None:
    """Re-score the bundle currently SERVED from ``bundle_dir`` on the challenger's test window.

    The registry champion is not always the model in production: a separate MLflow registry
    (e.g. the docker-compose server) can be empty while ``./artifacts/model`` holds a strong
    model. Without this check an empty registry promotes any challenger and overwrites it.
    """
    from sklearn.metrics import average_precision_score

    if not (bundle_dir / "model.joblib").exists():
        return None
    try:
        model, _ = load_bundle(bundle_dir)
        return float(average_precision_score(y, model.predict_proba(X)[:, 1]))
    except Exception as exc:  # different feature set / unreadable -> cannot compare fairly
        logger.warning("could not re-score served bundle in %s (%s)", bundle_dir, exc)
        return None


def _promotion_baseline(
    champ: dict[str, Any] | None, champ_pr: float | None, served_pr: float | None
) -> float | None:
    """The score a challenger must beat: the best of registry champion and served model."""
    registry_pr = champ_pr if champ_pr is not None else (champ or {}).get("pr_auc")
    scores = [
        float(v) for v in (registry_pr, served_pr) if v is not None and not math.isnan(float(v))
    ]
    return max(scores) if scores else None


# --------------------------------------------------------------------------- training


def train_evaluate_register(
    features: pd.DataFrame,
    *,
    n_trials: int = 0,
    promote: bool = True,
    tracking_uri: str | None = None,
    artifacts_dir: str | Path | None = None,
    tune_timeout: float | None = 600,
    dataset_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Everything after feature building: split, train, select, evaluate, log, register."""
    import mlflow
    from mlflow.models import infer_signature

    s = get_settings()
    tracking_uri = tracking_uri or s.mlflow_tracking_uri
    artifacts_dir = Path(artifacts_dir or s.artifacts_dir)
    client = configure_mlflow(tracking_uri, s.mlflow_experiment, artifacts_dir)
    cost, recovery = s.review_cost_per_alert, s.fraud_recovery_rate

    split = time_split(features)
    X_tr, y_tr = xy(split.train)
    X_va, y_va = xy(split.val)
    X_te, y_te = xy(split.test)
    stats = split.stats()
    logger.info(
        "split sizes train/val/test = %d/%d/%d", stats["n_train"], stats["n_val"], stats["n_test"]
    )

    with mlflow.start_run(run_name="training-pipeline") as parent:
        run_id = parent.info.run_id
        mlflow.set_tags({"pipeline": "fraudshield-training", "stage": "train"})
        mlflow.log_params(
            {
                **{f"data_{k}": v for k, v in (dataset_info or {}).items()},
                "n_features": len(FEATURE_NAMES),
                "n_trials": n_trials,
                "review_cost_per_alert": cost,
                "fraud_recovery_rate": recovery,
                "split": "time 70/15/15",
                **{k: v for k, v in stats.items() if k.startswith(("start_", "end_"))},
            }
        )
        mlflow.log_metrics(
            {k: float(v) for k, v in stats.items() if not k.startswith(("start_", "end_"))}
        )
        mlflow.log_dict({**stats, "dataset": dataset_info or {}}, "dataset_stats.json")

        # ---- candidates
        candidates = build_candidates(y_tr, s.random_seed)
        results: dict[str, dict[str, Any]] = {}
        for name, model in candidates.items():
            with mlflow.start_run(run_name=name, nested=True):
                model.fit(X_tr, y_tr)
                results[name] = _evaluate_candidate(
                    name, model, X_va, y_va, X_te, y_te, cost, recovery
                )

        if n_trials > 0:
            import lightgbm as lgb

            with mlflow.start_run(run_name="lightgbm_tuned", nested=True):
                params, _ = tune_lightgbm(
                    X_tr,
                    y_tr,
                    X_va,
                    y_va,
                    n_trials=n_trials,
                    timeout=tune_timeout,
                    seed=s.random_seed,
                )
                model = lgb.LGBMClassifier(**params).fit(X_tr, y_tr)
                results["lightgbm_tuned"] = _evaluate_candidate(
                    "lightgbm_tuned",
                    model,
                    X_va,
                    y_va,
                    X_te,
                    y_te,
                    cost,
                    recovery,
                    log_params=False,
                )

        # ---- selection on validation PR-AUC
        def val_score(name: str) -> float:
            v = results[name]["val"]["pr_auc"]
            return v if math.isfinite(v) else -math.inf

        best_name = max(results, key=val_score)
        best = results[best_name]
        model, val_m, test_m = best["model"], best["val"], best["test"]
        threshold = float(val_m["best_threshold"])
        base_pr = results[BASELINE_NAME]["test"]["pr_auc"]

        comparison = pd.DataFrame(
            {
                n: {
                    "val_pr_auc": r["val"]["pr_auc"],
                    "test_pr_auc": r["test"]["pr_auc"],
                    "test_recall_at_fpr_1pct": r["test"]["recall_at_fpr_1pct"],
                    "test_money_saved": r["test"]["money_saved"],
                }
                for n, r in results.items()
            }
        ).T
        logger.info("model comparison:\n%s", comparison.round(4).to_string())
        mlflow.log_text(comparison.to_csv(), "model_comparison.csv")
        mlflow.set_tag("best_model", best_name)
        mlflow.log_params({"best_model": best_name, "threshold": threshold})
        mlflow.log_metrics(
            {
                **_finite(val_m, "val_"),
                **_finite(test_m, "test_"),
                "baseline_test_pr_auc": base_pr,
                "pr_auc_lift_vs_baseline": (test_m["pr_auc"] / base_pr - 1) if base_pr else 0.0,
            }
        )

        # ---- plots (test window, validation threshold)
        with tempfile.TemporaryDirectory() as tmp:
            p_test = model.predict_proba(X_te)[:, 1]
            plot_pr_curve(y_te, p_test, Path(tmp, "pr_curve.png"), label=best_name)
            plot_confusion_matrix(y_te, p_test, threshold, Path(tmp, "confusion_matrix.png"))
            plot_score_distribution(y_te, p_test, Path(tmp, "score_distribution.png"), threshold)
            plot_shap_summary(model, X_te, Path(tmp, "shap_summary.png"), seed=s.random_seed)
            mlflow.log_artifacts(tmp, "plots")

        # ---- MLflow model (signature + example)
        example = X_va.head(5)
        model_info = mlflow.sklearn.log_model(
            model,
            name=MODEL_ARTIFACT_NAME,
            signature=infer_signature(example, model.predict_proba(example)),
            input_example=example,
            pip_requirements=_pip_requirements(),
            # MLflow 3 defaults to skops, which rejects LightGBM/XGBoost types; the serving
            # bundle is joblib (pickle) anyway, so stay consistent.
            serialization_format="cloudpickle",
        )

        # ---- champion/challenger on the same test window
        champ, champ_pr = _score_champion_on(
            client, tracking_uri, s.registered_model_name, s.champion_alias, X_te, y_te
        )
        if champ_pr is not None:
            mlflow.log_metric("champion_test_pr_auc_same_window", champ_pr)
        served_pr = _score_served_bundle(artifacts_dir / "model", X_te, y_te)
        if served_pr is not None:
            mlflow.log_metric("served_model_test_pr_auc_same_window", served_pr)
        champ_pr = _promotion_baseline(champ, champ_pr, served_pr)
        n_test_pos = int(y_te.sum())
        mlflow.log_metric("test_fraud_cases", n_test_pos)
        if champ_pr is not None and n_test_pos < s.min_promotion_test_positives:
            logger.warning(
                "not promoting: only %d fraud cases in the test window (< %d) - too little "
                "evidence to replace the current model (baseline PR-AUC %.4f)",
                n_test_pos,
                s.min_promotion_test_positives,
                champ_pr,
            )
            mlflow.set_tag("promotion_blocked", "insufficient_test_positives")
            promote = False

        bundle_tmp = Path(tempfile.mkdtemp(prefix="fraudshield_bundle_"))
        try:

            def log_bundle(model_version: str) -> None:
                meta = ModelMetadata(
                    model_version=model_version,
                    threshold=threshold,
                    model_type=best_name,
                    metrics=_finite(test_m),
                    mlflow_run_id=run_id,
                )
                save_bundle(model, meta, bundle_tmp)
                mlflow.log_artifacts(str(bundle_tmp), BUNDLE_ARTIFACT_PATH)

            reg = register_and_maybe_promote(
                run_id,
                test_m,
                client,
                s.registered_model_name,
                s.champion_alias,
                model_uri=model_info.model_uri,
                promote=promote,
                champion_pr_auc=champ_pr,
                before_promote=log_bundle,
            )
            mlflow.set_tags(
                {"model_version": reg["model_version"], "promoted": str(reg["promoted"]).lower()}
            )

            # Local bundle (serving "local" mode) always mirrors the champion.
            local_dir = artifacts_dir / "model"
            if reg["promoted"] or not (local_dir / "model.joblib").exists():
                _replace_dir(bundle_tmp, local_dir)
        finally:
            shutil.rmtree(bundle_tmp, ignore_errors=True)

    return {
        "run_id": run_id,
        "model_version": reg["model_version"],
        "metrics": test_m,
        "promoted": reg["promoted"],
        "model_type": best_name,
        "threshold": threshold,
        "val_metrics": val_m,
        "baseline_test_pr_auc": base_pr,
        "champion_version": reg["champion_version"],
        "bundle_dir": str(artifacts_dir / "model"),
    }


def _evaluate_candidate(
    name: str,
    model: Any,
    X_va: pd.DataFrame,
    y_va: pd.Series,
    X_te: pd.DataFrame,
    y_te: pd.Series,
    cost: float,
    recovery: float,
    log_params: bool = True,
) -> dict[str, Any]:
    """Score a fitted candidate on val (choose threshold) and test (at that threshold)."""
    import mlflow

    p_va = model.predict_proba(X_va)[:, 1]
    p_te = model.predict_proba(X_te)[:, 1]
    val_m = evaluate(y_va, p_va, X_va["amount"], cost, recovery)
    test_m = evaluate(y_te, p_te, X_te["amount"], cost, recovery, threshold=val_m["best_threshold"])
    mlflow.set_tag("model_type", name)
    if log_params:
        mlflow.log_params(_loggable_params(model))
    mlflow.log_metrics({**_finite(val_m, "val_"), **_finite(test_m, "test_")})
    logger.info("%-15s val PR-AUC=%.4f  test PR-AUC=%.4f", name, val_m["pr_auc"], test_m["pr_auc"])
    return {"model": model, "val": val_m, "test": test_m}


def _replace_dir(src: Path, dst: Path) -> None:
    staging = dst.with_name(dst.name + ".staging")
    shutil.rmtree(staging, ignore_errors=True)
    shutil.copytree(src, staging)
    shutil.rmtree(dst, ignore_errors=True)
    staging.rename(dst)


# --------------------------------------------------------------------------- entrypoint


def run_training_pipeline(
    dataset: str = "synthetic",
    data_path: str | Path | None = None,
    n_trials: int = 0,
    promote: bool = True,
    tracking_uri: str | None = None,
    artifacts_dir: str | Path | None = None,
    tune_timeout: float | None = 600,
    **dataset_kwargs: Any,
) -> dict[str, Any]:
    """Run the full pipeline. Returns at least ``{run_id, model_version, metrics, promoted}``.

    ``tracking_uri`` / ``artifacts_dir`` override settings (tests use tmp dirs).
    ``dataset_kwargs`` go to the loader (e.g. n_users, days, seed, victim_rate for synthetic).
    """
    raw = load_validated_data(dataset, data_path, **dataset_kwargs)
    features = build_offline_features(raw)
    info = {
        "name": dataset,
        "path": str(data_path) if data_path else None,
        "n_rows": len(raw),
        **dataset_kwargs,
    }
    return train_evaluate_register(
        features,
        n_trials=n_trials,
        promote=promote,
        tracking_uri=tracking_uri,
        artifacts_dir=artifacts_dir,
        tune_timeout=tune_timeout,
        dataset_info=info,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train, evaluate and register the FraudShield model")
    p.add_argument("--dataset", default="synthetic", choices=["synthetic", "paysim", "parquet"])
    p.add_argument("--data-path", default=None, help="CSV/parquet path for paysim/parquet")
    p.add_argument("--n-users", type=int, default=5000, help="synthetic only")
    p.add_argument("--days", type=int, default=60, help="synthetic only")
    p.add_argument("--victim-rate", type=float, default=None, help="synthetic only")
    p.add_argument("--seed", type=int, default=None, help="synthetic only")
    p.add_argument("--n-trials", type=int, default=0, help="Optuna trials (0 = no tuning)")
    p.add_argument("--tune-timeout", type=float, default=600, help="Optuna timeout, seconds")
    p.add_argument("--no-promote", action="store_true", help="register but never promote")
    p.add_argument("--tracking-uri", default=None)
    p.add_argument("--artifacts-dir", default=None)
    return p


def dataset_kwargs_from_args(args: argparse.Namespace) -> dict[str, Any]:
    if args.dataset != "synthetic":
        return {}
    kw: dict[str, Any] = {"n_users": args.n_users, "days": args.days}
    if args.victim_rate is not None:
        kw["victim_rate"] = args.victim_rate
    if args.seed is not None:
        kw["seed"] = args.seed
    return kw


def main(argv: list[str] | None = None) -> dict[str, Any]:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    args = build_arg_parser().parse_args(argv)
    result = run_training_pipeline(
        dataset=args.dataset,
        data_path=args.data_path,
        n_trials=args.n_trials,
        promote=not args.no_promote,
        tracking_uri=args.tracking_uri,
        artifacts_dir=args.artifacts_dir,
        tune_timeout=args.tune_timeout,
        **dataset_kwargs_from_args(args),
    )
    summary = {
        k: result[k]
        for k in (
            "run_id",
            "model_version",
            "promoted",
            "model_type",
            "threshold",
            "baseline_test_pr_auc",
        )
    }
    summary["test_metrics"] = {
        k: round(v, 4)
        for k, v in result["metrics"].items()
        if isinstance(v, float) and np.isfinite(v)
    }
    print(json.dumps(summary, indent=2, default=str))
    return result


if __name__ == "__main__":
    main()
