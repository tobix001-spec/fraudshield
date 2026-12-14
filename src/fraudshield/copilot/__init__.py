"""AI investigation copilot: tool-using case reports for flagged transactions.

Providers: ``claude`` (Anthropic API), ``local`` (Ollama) and ``offline`` (deterministic rules,
no LLM). Every report is grounded in the same deterministic tools and checked by a guardrail.
The copilot runs asynchronously and is never on the real-time /predict path.
"""

from fraudshield.copilot.agent import CaseNotFoundError, Copilot, Investigation
from fraudshield.copilot.config import CopilotSettings
from fraudshield.copilot.schemas import CaseReport, CaseReportBody, EvidenceItem

__all__ = [
    "CaseNotFoundError",
    "CaseReport",
    "CaseReportBody",
    "Copilot",
    "CopilotSettings",
    "EvidenceItem",
    "Investigation",
]
