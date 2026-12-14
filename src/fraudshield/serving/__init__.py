"""Real-time scoring API (FastAPI). Entry point: `fraudshield.serving.app:app`."""

from fraudshield.serving.metrics import ServingMetrics
from fraudshield.serving.model_loader import ModelNotLoadedError, ModelService
from fraudshield.serving.prediction_logger import PredictionLogger

__all__ = ["ModelNotLoadedError", "ModelService", "PredictionLogger", "ServingMetrics"]
