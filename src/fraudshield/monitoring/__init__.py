"""Monitoring: feature / prediction drift detection (PSI + Evidently reports).

Exports are resolved lazily so `python -m fraudshield.monitoring.drift` does not import
the module twice (avoids runpy's "found in sys.modules" warning).
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from fraudshield.monitoring.drift import (
        FEATURE_PSI_THRESHOLD,
        PREDICTION_PSI_THRESHOLD,
        DriftResult,
        compute_psi,
        load_frame,
        load_prediction_log,
        psi_report,
        run_drift_check,
    )

__all__ = [
    "FEATURE_PSI_THRESHOLD",
    "PREDICTION_PSI_THRESHOLD",
    "DriftResult",
    "compute_psi",
    "load_frame",
    "load_prediction_log",
    "psi_report",
    "run_drift_check",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        return getattr(importlib.import_module("fraudshield.monitoring.drift"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
