"""Central configuration. Every value can be overridden with a FRAUDSHIELD_* env var."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="FRAUDSHIELD_", env_file=".env", extra="ignore")

    # Paths
    data_dir: Path = PROJECT_ROOT / "data"
    artifacts_dir: Path = PROJECT_ROOT / "artifacts"

    # MLflow
    # MLflow 3.x refuses file: stores by default -> sqlite backend (artifacts under ./mlruns)
    mlflow_tracking_uri: str = f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
    mlflow_experiment: str = "fraudshield"
    registered_model_name: str = "fraudshield-classifier"
    champion_alias: str = "champion"

    # Serving
    model_source: str = "local"  # "local" (artifacts_dir/model) or "mlflow" (registry alias)
    redis_url: str | None = None  # None -> in-memory online state
    prediction_log_path: Path = PROJECT_ROOT / "data" / "predictions.jsonl"

    # Streaming
    kafka_bootstrap_servers: str = "localhost:9092"
    kafka_transactions_topic: str = "transactions"
    kafka_alerts_topic: str = "fraud-alerts"
    api_url: str = "http://localhost:8000"

    # Business economics (used for threshold selection & $ impact)
    review_cost_per_alert: float = 5.0  # analyst cost to review one flagged transaction
    fraud_recovery_rate: float = 1.0  # fraction of caught fraud amount that is saved

    # Monitoring
    # Retrain if >= 4 features drift: > 12% of the 27 features (4/27 = 0.148, 3/27 = 0.111).
    # Many features are scale-free ratios/flags (incl. the per-user z-score / max ratio), so a
    # 3x amount shift moves only 4 of them; 30% (old default) never triggered, and 15% (set for
    # 22 features, also ">= 4") stopped triggering when the feature set grew to 27.
    drift_share_threshold: float = 0.12

    # Champion/challenger evidence gate: a challenger may REPLACE an existing champion/served
    # model only if its test window holds at least this many fraud cases (small windows make
    # PR-AUC comparisons noise). A first-ever model is promoted regardless.
    min_promotion_test_positives: int = 100

    random_seed: int = 42


@lru_cache
def get_settings() -> Settings:
    return Settings()
