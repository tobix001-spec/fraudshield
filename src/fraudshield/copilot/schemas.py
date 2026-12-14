"""Copilot data contracts: the structured case report and its JSON schema for LLM output."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

Action = Literal["block", "review", "allow"]
Pattern = Literal["account_takeover", "card_testing", "stealth", "none", "unknown"]
ToolName = Literal[
    "get_transaction",
    "get_user_history",
    "explain_prediction",
    "find_similar_cases",
    "search_policies",
]
TOOL_NAMES: tuple[str, ...] = (
    "get_transaction",
    "get_user_history",
    "explain_prediction",
    "find_similar_cases",
    "search_policies",
)
ACTIONS: tuple[str, ...] = ("block", "review", "allow")
PATTERNS: tuple[str, ...] = ("account_takeover", "card_testing", "stealth", "none", "unknown")


class EvidenceItem(BaseModel):
    claim: str = Field(min_length=1)
    source_tool: ToolName
    feature: str | None = None
    value: float | None = None


class PolicyCitation(BaseModel):
    id: str = Field(min_length=1, description="section id, e.g. escalation_policy#decision-matrix")
    reason: str = ""


class CaseReportBody(BaseModel):
    """The part of the report the provider (LLM or rules) writes."""

    summary: str = Field(min_length=1)
    suspected_pattern: Pattern
    evidence: list[EvidenceItem] = Field(min_length=1)
    policy_citations: list[PolicyCitation]
    recommended_action: Action
    confidence: float = Field(ge=0.0, le=1.0)
    uncertainty_notes: list[str]


class UsageStats(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0

    def add(self, other: UsageStats) -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cache_read_input_tokens += other.cache_read_input_tokens
        self.cache_creation_input_tokens += other.cache_creation_input_tokens

    @property
    def total(self) -> int:
        return (
            self.input_tokens
            + self.output_tokens
            + self.cache_read_input_tokens
            + self.cache_creation_input_tokens
        )


class ToolCallRecord(BaseModel):
    tool: str
    arguments: dict[str, Any]
    ok: bool
    error: str | None = None
    duration_ms: float


class GuardrailInfo(BaseModel):
    attempts: int = 0  # reports produced by the provider (first try + retries)
    rejections: int = 0  # reports rejected by the guardrail
    schema_failures: int = 0  # rejections because the output was not a valid report
    errors: list[str] = Field(default_factory=list)  # last rejection's reasons
    fallback_reason: str | None = None  # set when the offline report replaced the LLM's


class CaseReport(CaseReportBody):
    """What the API returns and the dashboard case drawer renders."""

    transaction_id: str
    provider: str  # requested provider: claude | local | offline
    produced_by: str  # provider that wrote the final report (offline after a fallback)
    label: str  # human label, e.g. "offline (no LLM)"
    model: str | None  # LLM id, None for offline
    scoring_model_version: str
    fraud_probability: float
    threshold: float
    flagged: bool
    generated_at: datetime
    latency_ms: float
    llm_turns: int = 0
    usage: UsageStats = Field(default_factory=UsageStats)
    cost_usd: float = 0.0
    guardrail: GuardrailInfo = Field(default_factory=GuardrailInfo)
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    prompt_version: str


def _nullable(schema: dict[str, Any]) -> dict[str, Any]:
    return {"anyOf": [schema, {"type": "null"}]}


# JSON schema for structured outputs (Anthropic output_config.format / Ollama `format`).
# Kept hand-written: strict-mode schemas need additionalProperties=false and every key required.
REPORT_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "suspected_pattern": {"type": "string", "enum": list(PATTERNS)},
        "evidence": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    "source_tool": {"type": "string", "enum": list(TOOL_NAMES)},
                    "feature": _nullable({"type": "string"}),
                    "value": _nullable({"type": "number"}),
                },
                "required": ["claim", "source_tool", "feature", "value"],
                "additionalProperties": False,
            },
        },
        "policy_citations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"id": {"type": "string"}, "reason": {"type": "string"}},
                "required": ["id", "reason"],
                "additionalProperties": False,
            },
        },
        "recommended_action": {"type": "string", "enum": list(ACTIONS)},
        "confidence": {"type": "number"},
        "uncertainty_notes": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "summary",
        "suspected_pattern",
        "evidence",
        "policy_citations",
        "recommended_action",
        "confidence",
        "uncertainty_notes",
    ],
    "additionalProperties": False,
}
