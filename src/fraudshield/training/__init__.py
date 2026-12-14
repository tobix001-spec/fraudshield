"""Offline training: time-split, model selection, evaluation, MLflow tracking & registry.

Heavy dependencies (lightgbm, xgboost, mlflow, shap) are imported by the submodules, so
``import fraudshield.training`` itself stays cheap. Entry point:
``fraudshield.training.train.run_training_pipeline``.
"""

__all__ = ["evaluate", "registry", "train", "tune"]
