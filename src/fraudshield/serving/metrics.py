"""Prometheus metrics for the scoring API.

Metric names are a shared contract with the MLOps agent (Grafana dashboards / alert rules):

    fraudshield_predictions_total{outcome="fraud"|"legit"}   Counter
    fraudshield_prediction_latency_seconds                   Histogram (features + model)
    fraudshield_fraud_probability                            Histogram (0..1)
    fraudshield_model_info{model_version}                    Gauge = 1 for the live model

Each `ServingMetrics` owns its own `CollectorRegistry`, so several apps (e.g. in tests) can
coexist in one process without "Duplicated timeseries" errors.
"""

from __future__ import annotations

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

# Fine-grained around the 1-100 ms SLO range (p99 target < 50 ms).
LATENCY_BUCKETS: tuple[float, ...] = (
    0.001,
    0.0025,
    0.005,
    0.0075,
    0.01,
    0.015,
    0.02,
    0.025,
    0.03,
    0.04,
    0.05,
    0.075,
    0.1,
    0.25,
    0.5,
    1.0,
)
PROBABILITY_BUCKETS: tuple[float, ...] = (
    0.01,
    0.02,
    0.05,
    0.1,
    0.2,
    0.3,
    0.4,
    0.5,
    0.6,
    0.7,
    0.8,
    0.9,
    0.95,
    0.98,
    0.99,
    1.0,
)

METRICS_CONTENT_TYPE = CONTENT_TYPE_LATEST


class ServingMetrics:
    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry if registry is not None else CollectorRegistry()
        self.predictions_total = Counter(
            "fraudshield_predictions_total",
            "Number of scored transactions by predicted outcome.",
            labelnames=("outcome",),
            registry=self.registry,
        )
        self.prediction_latency = Histogram(
            "fraudshield_prediction_latency_seconds",
            "Per-transaction scoring latency (feature computation + model inference).",
            buckets=LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.fraud_probability = Histogram(
            "fraudshield_fraud_probability",
            "Distribution of predicted fraud probabilities.",
            buckets=PROBABILITY_BUCKETS,
            registry=self.registry,
        )
        self.model_info = Gauge(
            "fraudshield_model_info",
            "Currently served model version (value is always 1).",
            labelnames=("model_version",),
            registry=self.registry,
        )
        # Pre-create label children so both series are exported (as 0) from the start.
        for outcome in ("fraud", "legit"):
            self.predictions_total.labels(outcome=outcome)

    def observe_prediction(
        self, probability: float, is_fraud: bool, latency_seconds: float
    ) -> None:
        self.predictions_total.labels(outcome="fraud" if is_fraud else "legit").inc()
        self.prediction_latency.observe(latency_seconds)
        self.fraud_probability.observe(probability)

    def set_model_version(self, version: str | None) -> None:
        """Expose exactly one model_info series: the live model (none if no model)."""
        self.model_info.clear()
        if version is not None:
            self.model_info.labels(model_version=version).set(1)

    def render(self) -> bytes:
        return generate_latest(self.registry)
