"""Interfaces shared by the LLM providers (claude, local)."""

from __future__ import annotations

from typing import Protocol

from fraudshield.copilot.schemas import UsageStats
from fraudshield.copilot.tools import ToolBox


class LLMError(RuntimeError):
    """The provider could not produce a report (API/network error, refusal, loop limit)."""


class LLMSession(Protocol):
    """One investigation's conversation. `next_report` runs the tool loop until the model
    returns a report; `feedback` (guardrail errors) continues the same conversation."""

    usage: UsageStats
    turns: int

    def next_report(self, feedback: list[str] | None) -> str: ...


class LLMBackend(Protocol):
    name: str
    model: str

    @property
    def label(self) -> str: ...

    def start(self, toolbox: ToolBox, transaction_id: str) -> LLMSession: ...

    def cost_usd(self, usage: UsageStats) -> float: ...
