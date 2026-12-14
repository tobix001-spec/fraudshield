"""Loads the model bundle once and serves predictions; supports hot-swap via `reload()`."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import asdict
from typing import Any

import numpy as np
import pandas as pd

from fraudshield.config import Settings, get_settings
from fraudshield.model_artifact import ModelMetadata, load_bundle, load_bundle_from_mlflow

logger = logging.getLogger(__name__)

BundleLoader = Callable[[], tuple[Any, ModelMetadata]]


class ModelNotLoadedError(RuntimeError):
    pass


class ModelService:
    """Holds the live (model, metadata) pair.

    The pair is swapped atomically as a single tuple, so in-flight requests always use a
    consistent model + threshold + version even while `reload()` runs.
    """

    def __init__(
        self, settings: Settings | None = None, loader: BundleLoader | None = None
    ) -> None:
        self.settings = settings or get_settings()
        self._loader: BundleLoader = loader or self._default_loader
        self._bundle: tuple[Any, ModelMetadata] | None = None
        self._reload_lock = threading.Lock()
        self.last_error: str | None = None

    # ------------------------------------------------------------------ loading
    def _default_loader(self) -> tuple[Any, ModelMetadata]:
        s = self.settings
        if s.model_source == "local":
            return load_bundle(s.artifacts_dir / "model")
        if s.model_source == "mlflow":
            return load_bundle_from_mlflow(
                s.mlflow_tracking_uri, s.registered_model_name, s.champion_alias
            )
        raise ValueError(f"unknown model_source {s.model_source!r} (expected 'local' or 'mlflow')")

    @property
    def source_description(self) -> str:
        s = self.settings
        if s.model_source == "mlflow":
            return f"mlflow:models:/{s.registered_model_name}@{s.champion_alias}"
        return f"local:{(s.artifacts_dir / 'model').as_posix()}"

    def reload(self) -> ModelMetadata:
        """Load a fresh bundle and swap it in. On failure the current model keeps serving."""
        with self._reload_lock:
            try:
                model, meta = self._loader()
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
                raise
            self._bundle = (model, meta)
            self.last_error = None
            logger.info(
                "model loaded",
                extra={
                    "model_version": meta.model_version,
                    "model_type": meta.model_type,
                    "threshold": meta.threshold,
                    "source": self.source_description,
                },
            )
            return meta

    def try_load(self) -> bool:
        """Non-raising load used at startup: the API must come up even without a model."""
        try:
            self.reload()
            return True
        except Exception:
            logger.warning(
                "model not available; serving will return 503 until a model is loaded",
                extra={"source": self.source_description, "error": self.last_error},
            )
            return False

    # ------------------------------------------------------------------ access
    @property
    def is_loaded(self) -> bool:
        return self._bundle is not None

    def snapshot(self) -> tuple[Any, ModelMetadata]:
        bundle = self._bundle
        if bundle is None:
            reason = self.last_error or "no model has been loaded"
            raise ModelNotLoadedError(
                f"Model not loaded ({reason}). Train a model or set FRAUDSHIELD_MODEL_SOURCE / "
                "FRAUDSHIELD_ARTIFACTS_DIR, then POST /admin/reload-model."
            )
        return bundle

    @property
    def metadata(self) -> ModelMetadata:
        return self.snapshot()[1]

    @property
    def threshold(self) -> float:
        return float(self.metadata.threshold)

    @property
    def version(self) -> str:
        return self.metadata.model_version

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        """Return P(fraud) for each row of a DataFrame with columns FEATURE_NAMES."""
        return self.score(features)[0]

    def score(self, features: pd.DataFrame) -> tuple[np.ndarray, ModelMetadata]:
        """Like `predict_proba`, but also returns the metadata of the exact model used."""
        model, meta = self.snapshot()
        return np.asarray(model.predict_proba(features))[:, 1], meta

    def info(self) -> dict[str, Any]:
        _, meta = self.snapshot()
        return {**asdict(meta), "source": self.source_description}
