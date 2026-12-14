"""Prometheus metrics for the copilot, registered on the scoring API's own registry:

fraudshield_copilot_investigations_total{provider, outcome}  outcome: ok|fallback|error
fraudshield_copilot_latency_seconds{provider}                  end-to-end report latency
fraudshield_copilot_tokens_total{provider, kind}               input|output|cache_read|cache_write
fraudshield_copilot_cost_usd_total{provider}                   estimated from token usage
fraudshield_copilot_guardrail_rejections_total{provider}
fraudshield_copilot_tool_calls_total{tool, ok}
fraudshield_copilot_feedback_total{verdict}                     approve|override
fraudshield_copilot_jobs_in_flight
"""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

from fraudshield.copilot.schemas import CaseReport

LATENCY_BUCKETS = (0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 20, 30, 60, 120, 300)


class CopilotMetrics:
    def __init__(self, registry: CollectorRegistry) -> None:
        self.investigations = Counter(
            "fraudshield_copilot_investigations_total",
            "Copilot investigations by requested provider and outcome.",
            labelnames=("provider", "outcome"),
            registry=registry,
        )
        self.latency = Histogram(
            "fraudshield_copilot_latency_seconds",
            "End-to-end copilot report latency.",
            labelnames=("provider",),
            buckets=LATENCY_BUCKETS,
            registry=registry,
        )
        self.tokens = Counter(
            "fraudshield_copilot_tokens_total",
            "LLM tokens used by the copilot.",
            labelnames=("provider", "kind"),
            registry=registry,
        )
        self.cost = Counter(
            "fraudshield_copilot_cost_usd_total",
            "Estimated LLM cost of copilot reports (USD, list prices).",
            labelnames=("provider",),
            registry=registry,
        )
        self.guardrail_rejections = Counter(
            "fraudshield_copilot_guardrail_rejections_total",
            "Reports rejected by the grounding guardrail.",
            labelnames=("provider",),
            registry=registry,
        )
        self.tool_calls = Counter(
            "fraudshield_copilot_tool_calls_total",
            "Copilot tool calls.",
            labelnames=("tool", "ok"),
            registry=registry,
        )
        self.feedback = Counter(
            "fraudshield_copilot_feedback_total",
            "Analyst feedback on copilot reports.",
            labelnames=("verdict",),
            registry=registry,
        )
        self.jobs_in_flight = Gauge(
            "fraudshield_copilot_jobs_in_flight",
            "Copilot jobs queued or running.",
            registry=registry,
        )

    def observe_report(self, report: CaseReport) -> None:
        p = report.provider
        outcome = "fallback" if report.guardrail.fallback_reason else "ok"
        self.investigations.labels(provider=p, outcome=outcome).inc()
        self.latency.labels(provider=p).observe(report.latency_ms / 1000.0)
        u = report.usage
        for kind, n in (
            ("input", u.input_tokens),
            ("output", u.output_tokens),
            ("cache_read", u.cache_read_input_tokens),
            ("cache_write", u.cache_creation_input_tokens),
        ):
            if n:
                self.tokens.labels(provider=p, kind=kind).inc(n)
        if report.cost_usd:
            self.cost.labels(provider=p).inc(report.cost_usd)
        if report.guardrail.rejections:
            self.guardrail_rejections.labels(provider=p).inc(report.guardrail.rejections)
        for call in report.tool_calls:
            self.tool_calls.labels(tool=call.tool, ok=str(call.ok).lower()).inc()

    def observe_error(self, provider: str) -> None:
        self.investigations.labels(provider=provider, outcome="error").inc()
