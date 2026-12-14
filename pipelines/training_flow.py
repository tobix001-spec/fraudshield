"""Prefect 3 flow wrapping the FraudShield training pipeline.

Steps mirror ``run_training_pipeline``: load+validate -> features -> train/evaluate/register.
DataFrames are passed in-process; caching is disabled because hashing large frames is costly
and every training run must be fresh.

Run (real training, needs user approval):
    python pipelines/training_flow.py --dataset synthetic --n-users 5000 --days 60 --n-trials 30
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from prefect import flow, get_run_logger, task
from prefect.cache_policies import NONE

from fraudshield.features import build_offline_features
from fraudshield.training.train import (
    build_arg_parser,
    dataset_kwargs_from_args,
    load_validated_data,
    train_evaluate_register,
)


@task(name="load-and-validate", cache_policy=NONE, retries=1)
def load_and_validate_task(
    dataset: str, data_path: str | None, dataset_kwargs: dict[str, Any]
) -> pd.DataFrame:
    return load_validated_data(dataset, data_path, **dataset_kwargs)


@task(name="build-features", cache_policy=NONE)
def build_features_task(raw: pd.DataFrame) -> pd.DataFrame:
    return build_offline_features(raw)


@task(name="train-evaluate-register", cache_policy=NONE)
def train_task(
    features: pd.DataFrame,
    n_trials: int,
    promote: bool,
    tracking_uri: str | None,
    artifacts_dir: str | None,
    tune_timeout: float | None,
    dataset_info: dict[str, Any],
) -> dict[str, Any]:
    return train_evaluate_register(
        features,
        n_trials=n_trials,
        promote=promote,
        tracking_uri=tracking_uri,
        artifacts_dir=artifacts_dir,
        tune_timeout=tune_timeout,
        dataset_info=dataset_info,
    )


@flow(name="fraudshield-training", log_prints=True)
def training_flow(
    dataset: str = "synthetic",
    data_path: str | None = None,
    n_trials: int = 0,
    promote: bool = True,
    tracking_uri: str | None = None,
    artifacts_dir: str | None = None,
    tune_timeout: float | None = 600,
    dataset_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return ``{run_id, model_version, metrics, promoted, ...}`` like run_training_pipeline."""
    log = get_run_logger()
    kw = dataset_kwargs or {}
    raw = load_and_validate_task(dataset, data_path, kw)
    features = build_features_task(raw)
    info = {"name": dataset, "path": data_path, "n_rows": len(raw), **kw}
    result = train_task(
        features, n_trials, promote, tracking_uri, artifacts_dir, tune_timeout, info
    )
    log.info(
        "run=%s version=%s promoted=%s test PR-AUC=%.4f",
        result["run_id"],
        result["model_version"],
        result["promoted"],
        result["metrics"]["pr_auc"],
    )
    return result


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    training_flow(
        dataset=args.dataset,
        data_path=str(Path(args.data_path)) if args.data_path else None,
        n_trials=args.n_trials,
        promote=not args.no_promote,
        tracking_uri=args.tracking_uri,
        artifacts_dir=args.artifacts_dir,
        tune_timeout=args.tune_timeout,
        dataset_kwargs=dataset_kwargs_from_args(args),
    )
