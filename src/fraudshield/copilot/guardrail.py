"""Grounding guardrail: a report may only state what the tools returned.

Checks, in order:
1. The output parses as JSON and validates as `CaseReportBody` (else: schema failure).
2. Every evidence item's ``source_tool`` was actually called (successfully) in this run.
3. If an item names a ``feature``, that tool returned a fact with that name (an unknown or
   invented feature is rejected), and if it states a ``value``, the value matches one the tool
   returned (1% relative / 1e-3 absolute tolerance). A value without a feature is rejected.
4. Every policy citation id exists in the knowledge base.

A rejected report is sent back to the provider with these errors; after the retries run out
the offline report is used instead.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from fraudshield.copilot.rag import KnowledgeBase
from fraudshield.copilot.schemas import CaseReportBody, EvidenceItem
from fraudshield.copilot.tools import ToolBox

REL_TOL = 0.01
ABS_TOL = 1e-3


@dataclass
class GuardrailResult:
    report: CaseReportBody | None
    errors: list[str] = field(default_factory=list)
    schema_failure: bool = False

    @property
    def ok(self) -> bool:
        return self.report is not None and not self.errors


def extract_json(text: str) -> Any:
    """Parse a JSON object from model text (tolerates code fences / surrounding prose)."""
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            return json.loads(text[start : end + 1])
        raise


def value_matches(value: float, allowed: list[float]) -> bool:
    return any(abs(value - a) <= max(ABS_TOL, REL_TOL * abs(a)) for a in allowed)


def check_evidence(item: EvidenceItem, toolbox: ToolBox) -> str | None:
    """None if the item is grounded, else the reason it is not."""
    if item.source_tool not in toolbox.tools_used:
        return f"evidence cites tool {item.source_tool!r}, which was not called successfully"
    if item.feature is None:
        if item.value is not None:
            return f"evidence states value {item.value} without naming the feature/field"
        return None
    facts = toolbox.facts.get(item.source_tool, {})
    if item.feature not in facts:
        known = ", ".join(sorted(facts)[:40]) or "none"
        return (
            f"feature {item.feature!r} was not returned by {item.source_tool} "
            f"(fields it returned: {known})"
        )
    if item.value is not None and not value_matches(item.value, facts[item.feature]):
        return (
            f"value {item.value} for {item.feature!r} does not match {item.source_tool} "
            f"(returned {facts[item.feature][:3]})"
        )
    return None


def validate_report(raw: Any, toolbox: ToolBox, knowledge: KnowledgeBase) -> GuardrailResult:
    """Validate provider output (a JSON string or an already-parsed dict)."""
    try:
        data = extract_json(raw) if isinstance(raw, str) else raw
        report = CaseReportBody.model_validate(data)
    except (json.JSONDecodeError, ValidationError, TypeError, ValueError) as exc:
        msg = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
        if isinstance(exc, ValidationError):
            msg = "; ".join(
                f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()[:6]
            )
        return GuardrailResult(None, [f"output is not a valid report: {msg}"], True)

    errors = []
    for i, item in enumerate(report.evidence):
        reason = check_evidence(item, toolbox)
        if reason:
            errors.append(f"evidence[{i}]: {reason}")
    for c in report.policy_citations:
        if c.id not in knowledge:
            errors.append(f"policy citation {c.id!r} does not exist in the knowledge base")
    return GuardrailResult(report, errors)


def faithfulness(report: CaseReportBody, toolbox: ToolBox) -> tuple[float, int]:
    """(share of grounded evidence items, number of invented features) for a final report."""
    invented = 0
    grounded = 0
    for item in report.evidence:
        reason = check_evidence(item, toolbox)
        if reason is None:
            grounded += 1
        elif "was not returned by" in reason:
            invented += 1
    return (grounded / len(report.evidence) if report.evidence else 0.0), invented
