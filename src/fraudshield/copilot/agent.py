"""The copilot: provider selection, guardrail retries and the fallback chain.

    report = Copilot(settings, resources).investigate("t_123")          # configured provider
    report = Copilot(settings, resources).investigate("t_123", "local")

Fallback chain: ``claude -> local -> offline`` and ``local -> offline``. For an LLM provider:
run the tool loop -> validate the report against the tool facts -> on rejection send the errors
back and retry (claude: at most 1 retry, local: ``copilot_max_retries``) -> if still rejected,
or the provider fails (API error, budget exceeded, Ollama down), try the next provider. The
offline rules always produce a report. Nothing here is on the /predict path.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import UTC, datetime

from fraudshield.copilot.budget import BudgetGuard
from fraudshield.copilot.config import CopilotSettings
from fraudshield.copilot.guardrail import validate_report
from fraudshield.copilot.llm import LLMBackend, LLMError, LLMSession
from fraudshield.copilot.metrics import CopilotMetrics
from fraudshield.copilot.offline import OFFLINE_LABEL, offline_report
from fraudshield.copilot.prompts import PROMPT_VERSION
from fraudshield.copilot.schemas import CaseReport, CaseReportBody, GuardrailInfo, UsageStats
from fraudshield.copilot.tools import CopilotResources, ToolBox

FALLBACK_CHAIN: dict[str, list[str]] = {
    "claude": ["claude", "local"],
    "local": ["local"],
    "offline": [],
}


class CaseNotFoundError(LookupError):
    """The transaction is not in the prediction log (or the eval case store)."""


@dataclass
class Investigation:
    report: CaseReport
    toolbox: ToolBox


class Copilot:
    def __init__(
        self,
        settings: CopilotSettings,
        resources: CopilotResources,
        backends: dict[str, LLMBackend] | None = None,
        metrics: CopilotMetrics | None = None,
    ) -> None:
        self.settings = settings
        self.resources = resources
        self._backends: dict[str, LLMBackend] = dict(backends or {})
        self.metrics = metrics
        self.budget = BudgetGuard(settings.copilot_spend_path, settings.copilot_max_usd_per_day)

    def backend(self, provider: str) -> LLMBackend:
        if provider not in self._backends:
            if provider == "claude":
                from fraudshield.copilot.claude import ClaudeBackend

                self._backends[provider] = ClaudeBackend(
                    self.settings, self.resources.knowledge, budget=self.budget
                )
            elif provider == "local":
                from fraudshield.copilot.local import OllamaBackend

                self._backends[provider] = OllamaBackend(self.settings, self.resources.knowledge)
            else:
                raise ValueError(f"no LLM backend for provider {provider!r}")
        return self._backends[provider]

    def investigate(self, transaction_id: str, provider: str | None = None) -> CaseReport:
        return self.run(transaction_id, provider).report

    def run(self, transaction_id: str, provider: str | None = None) -> Investigation:
        requested = self.settings.resolve_provider(provider)
        try:
            return self._run(transaction_id, requested)
        except Exception:
            if self.metrics is not None:
                self.metrics.observe_error(requested)
            raise

    def _run(self, transaction_id: str, provider: str) -> Investigation:
        t0 = time.perf_counter()
        record = self.resources.store.get(transaction_id)
        if record is None:
            raise CaseNotFoundError(f"transaction {transaction_id!r} is not in the prediction log")
        _, meta = self.resources.model_getter()  # raises if no scoring model is loaded
        toolbox = ToolBox(self.resources)
        guard = GuardrailInfo()
        usage = UsageStats()
        turns = 0
        cost = 0.0
        failures: list[str] = []
        body: CaseReportBody | None = None
        produced_by, model, label = "offline", None, OFFLINE_LABEL

        for name in FALLBACK_CHAIN[provider]:
            backend = self.backend(name)
            session: LLMSession | None = None
            try:
                session = backend.start(toolbox, transaction_id)
                body = self._llm_report(session, toolbox, guard, name)
            except LLMError as exc:
                failures.append(f"{name}: {exc}")
            finally:
                if session is not None:
                    usage.add(session.usage)
                    turns += session.turns
                    cost += backend.cost_usd(session.usage)
            if body is not None:
                produced_by, model, label = name, backend.model, backend.label
                break

        if body is None:
            body = offline_report(toolbox, transaction_id)
            if provider != "offline":
                label = f"{OFFLINE_LABEL}; fallback from {provider}"
        if failures or produced_by != provider:
            guard.fallback_reason = "; ".join(failures) or None

        report = CaseReport(
            **body.model_dump(),
            transaction_id=transaction_id,
            provider=provider,
            produced_by=produced_by,
            label=label,
            model=model,
            scoring_model_version=str(meta.model_version),
            fraud_probability=record.fraud_probability,
            threshold=float(meta.threshold),
            flagged=record.is_fraud,
            generated_at=datetime.now(UTC),
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            llm_turns=turns,
            usage=usage,
            cost_usd=round(cost, 6),
            guardrail=guard,
            tool_calls=toolbox.calls,
            prompt_version=PROMPT_VERSION if produced_by != "offline" else "offline-rules-v1",
        )
        if self.metrics is not None:
            self.metrics.observe_report(report)
        return Investigation(report, toolbox)

    def _llm_report(
        self, session: LLMSession, toolbox: ToolBox, guard: GuardrailInfo, provider: str
    ) -> CaseReportBody:
        """Report from one provider, or LLMError once its retries are used up."""
        max_retries = self.settings.max_retries_for(provider)
        feedback: list[str] | None = None
        attempts = 0
        while True:
            raw = session.next_report(feedback)
            attempts += 1
            guard.attempts += 1
            result = validate_report(raw, toolbox, self.resources.knowledge)
            if result.ok and result.report is not None:
                return result.report
            guard.rejections += 1
            guard.schema_failures += int(result.schema_failure)
            guard.errors = result.errors
            if attempts > max_retries:
                raise LLMError(f"guardrail rejected {attempts} report(s)")
            feedback = result.errors
