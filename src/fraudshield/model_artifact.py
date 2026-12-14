"""Model bundle contract between training (producer) and serving (consumer).

A bundle is a directory:
    model.joblib     sklearn-compatible estimator; predict_proba(DataFrame[FEATURE_NAMES])[:, 1]
    metadata.json    ModelMetadata

Training saves a bundle locally (settings.artifacts_dir / "model") and logs the same directory
to MLflow as run artifact path "bundle". The registered model version points at that run, so
serving in "mlflow" mode resolves  models:/<name>@<alias> -> run_id -> download "bundle".
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib

from fraudshield.features import FEATURE_NAMES

BUNDLE_ARTIFACT_PATH = "bundle"


@dataclass
class ModelMetadata:
    model_version: str
    threshold: float
    model_type: str
    feature_names: list[str] = field(default_factory=lambda: list(FEATURE_NAMES))
    trained_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    metrics: dict[str, float] = field(default_factory=dict)
    mlflow_run_id: str | None = None


def save_bundle(model: Any, metadata: ModelMetadata, directory: str | Path) -> Path:
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, d / "model.joblib")
    (d / "metadata.json").write_text(json.dumps(asdict(metadata), indent=2))
    return d


def load_bundle(directory: str | Path) -> tuple[Any, ModelMetadata]:
    d = Path(directory)
    model = joblib.load(d / "model.joblib")
    meta = ModelMetadata(**json.loads((d / "metadata.json").read_text()))
    if meta.feature_names != FEATURE_NAMES:
        raise ValueError("model was trained on a different feature set than the current code")
    return model, meta


def load_bundle_from_mlflow(
    tracking_uri: str, model_name: str, alias: str = "champion"
) -> tuple[Any, ModelMetadata]:
    import mlflow
    from mlflow import MlflowClient

    mlflow.set_tracking_uri(tracking_uri)
    mv = MlflowClient().get_model_version_by_alias(model_name, alias)
    local = mlflow.artifacts.download_artifacts(
        run_id=mv.run_id, artifact_path=BUNDLE_ARTIFACT_PATH
    )
    return load_bundle(local)
