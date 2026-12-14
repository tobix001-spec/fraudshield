"""Claude provider: a manual tool-use loop on the Anthropic Messages API.

* Opt-in only (``FRAUDSHIELD_COPILOT_PROVIDER=claude``). Model from settings, default the
  cheapest current model (``claude-haiku-5-5``); ``output_config.effort`` from settings
  (default low); thinking off for Haiku-class models, the model default otherwise.
* Cost guards: ``max_tokens`` per request (default 2048), at most ``copilot_max_tool_turns``
  requests per attempt, 1 guardrail retry, and a daily budget (`BudgetGuard`) checked before
  every request; over budget the copilot falls back to local/offline.
* Structured output: ``output_config.format`` = the report JSON schema, plus ``strict`` tools.
* Prompt caching: the static system prompt (instructions + full knowledge base) carries a
  cache breakpoint, and top-level automatic caching moves a second breakpoint along the
  growing conversation, so tool-loop turns and later cases reuse the cached prefix.
* Server-side refusal fallback (``fallbacks="default"``) is sent for models that support it; a
  final ``refusal`` is treated as an error and the copilot falls back to local/offline.
* The conversation is append-only (thinking blocks are passed back unchanged).
"""

from __future__ import annotations

import json
from typing import Any

from fraudshield.copilot.budget import BudgetGuard
from fraudshield.copilot.config import CopilotSettings
from fraudshield.copilot.llm import LLMError
from fraudshield.copilot.prompts import retry_prompt, system_prompt, user_prompt
from fraudshield.copilot.rag import KnowledgeBase
from fraudshield.copilot.schemas import REPORT_JSON_SCHEMA, UsageStats
from fraudshield.copilot.tools import TOOL_SPECS, ToolBox

FALLBACK_BETA = "server-side-fallback-2026-07-01"
# Models that accept the server-side refusal fallback (Haiku has none).
FALLBACK_MODELS = {
    "claude-opus-5-5",
    "claude-opus-5",
    "claude-sonnet-5-5",
    "claude-fable-5-1",
    "claude-fable-5-2",
}
CHARS_PER_TOKEN = 3.0  # conservative (over-estimates tokens) for the budget projection

# USD per 1M tokens: (input, output, cache read, cache write 5 min). Published list prices at
# the time of writing; cost figures are estimates computed from measured token usage.
PRICING: dict[str, tuple[float, float, float, float]] = {
    "claude-opus-5-5": (4.00, 20.00, 0.20, 5.00),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10, 2.50),
    "claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125),
}


def cost_usd(model: str, usage: UsageStats) -> float:
    price = PRICING.get(model)
    if price is None:
        return 0.0
    p_in, p_out, p_read, p_write = price
    total = (
        usage.input_tokens * p_in
        + usage.output_tokens * p_out
        + usage.cache_read_input_tokens * p_read
        + usage.cache_creation_input_tokens * p_write
    )
    return round(total / 1_000_000, 6)


def usage_of(response: Any) -> UsageStats:
    u = getattr(response, "usage", None)
    return UsageStats(
        input_tokens=int(getattr(u, "input_tokens", 0) or 0),
        output_tokens=int(getattr(u, "output_tokens", 0) or 0),
        cache_read_input_tokens=int(getattr(u, "cache_read_input_tokens", 0) or 0),
        cache_creation_input_tokens=int(getattr(u, "cache_creation_input_tokens", 0) or 0),
    )


def make_client(settings: CopilotSettings) -> Any:
    """Anthropic client. The key comes from settings (env or .env); without one the SDK's own
    credential chain (e.g. an `ant auth login` profile) is used."""
    import anthropic

    secret = settings.anthropic_api_key
    key = secret.get_secret_value() if secret is not None and settings.has_anthropic_key else None
    return anthropic.Anthropic(
        api_key=key, timeout=settings.copilot_request_timeout_s, max_retries=2
    )


def describe_api_error(exc: Exception) -> str:
    """`ClassName: message` for an SDK error (the SDK never includes the API key)."""
    message = getattr(exc, "message", None) or str(exc)
    status = getattr(exc, "status_code", None)
    prefix = f"{type(exc).__name__}" + (f" (HTTP {status})" if status else "")
    return f"{prefix}: {message}"[:500]


class ClaudeBackend:
    name = "claude"

    def __init__(
        self,
        settings: CopilotSettings,
        knowledge: KnowledgeBase,
        client: Any | None = None,
        budget: BudgetGuard | None = None,
    ) -> None:
        self.settings = settings
        self.model = settings.copilot_claude_model
        self._client = client
        self.budget = budget or BudgetGuard(
            settings.copilot_spend_path, settings.copilot_max_usd_per_day
        )
        self.system = system_prompt(knowledge, include_full_knowledge=True)
        self.tools = [{**spec, "strict": True} for spec in TOOL_SPECS]
        self._static_chars = len(self.system) + len(json.dumps(self.tools))

    def _thinking(self) -> dict[str, Any] | None:
        mode = self.settings.copilot_thinking
        if mode == "auto":
            mode = "disabled" if "haiku" in self.model else "adaptive"
        return {"type": mode}

    def projected_cost(self, messages: list[dict[str, Any]]) -> float:
        """Worst case for one request: whole prompt uncached + max_tokens of output."""
        chars = self._static_chars + len(json.dumps(messages, default=str))
        usage = UsageStats(
            input_tokens=int(chars / CHARS_PER_TOKEN),
            output_tokens=self.settings.copilot_max_tokens,
        )
        return cost_usd(self.model, usage)

    @property
    def client(self) -> Any:
        if self._client is None:
            self._client = make_client(self.settings)
        return self._client

    @property
    def label(self) -> str:
        return f"claude ({self.model})"

    def start(self, toolbox: ToolBox, transaction_id: str) -> ClaudeSession:
        return ClaudeSession(self, toolbox, transaction_id)

    def cost_usd(self, usage: UsageStats) -> float:
        return cost_usd(self.model, usage)

    def create(self, messages: list[dict[str, Any]], allow_tools: bool) -> Any:
        """One Messages API request (errors are mapped to LLMError)."""
        import anthropic

        self.budget.check(self.projected_cost(messages))  # raises BudgetExceededError
        extra: dict[str, Any] = {}
        if self.model in FALLBACK_MODELS:
            extra = {"betas": [FALLBACK_BETA], "fallbacks": "default"}
        try:
            response = self.client.beta.messages.create(
                model=self.model,
                max_tokens=self.settings.copilot_max_tokens,
                thinking=self._thinking(),
                system=[
                    {"type": "text", "text": self.system, "cache_control": {"type": "ephemeral"}}
                ],
                tools=self.tools,
                tool_choice={"type": "auto"} if allow_tools else {"type": "none"},
                messages=messages,
                output_config={
                    "effort": self.settings.copilot_effort,
                    "format": {"type": "json_schema", "schema": REPORT_JSON_SCHEMA},
                },
                cache_control={"type": "ephemeral"},
                **extra,
            )
        except anthropic.APIError as exc:
            raise LLMError(describe_api_error(exc)) from exc
        self.budget.record(cost_usd(self.model, usage_of(response)), self.model)
        return response


class ClaudeSession:
    def __init__(self, backend: ClaudeBackend, toolbox: ToolBox, transaction_id: str) -> None:
        self.backend = backend
        self.toolbox = toolbox
        self.messages: list[dict[str, Any]] = [
            {"role": "user", "content": user_prompt(transaction_id)}
        ]
        self.usage = UsageStats()
        self.turns = 0

    def next_report(self, feedback: list[str] | None) -> str:
        if feedback:
            self.messages.append({"role": "user", "content": retry_prompt(feedback)})
        max_turns = self.backend.settings.copilot_max_tool_turns
        for turn in range(max_turns):  # hard cap on requests per attempt
            response = self.backend.create(self.messages, allow_tools=turn < max_turns - 1)
            self.turns += 1
            self.usage.add(usage_of(response))
            stop = response.stop_reason
            if stop == "refusal":
                details = getattr(response, "stop_details", None)
                category = getattr(details, "category", None)
                raise LLMError(f"model refused the request (category: {category})")
            if stop == "max_tokens":
                raise LLMError("response hit max_tokens before the report was complete")
            self.messages.append({"role": "assistant", "content": response.content})
            if stop == "pause_turn":
                continue
            tool_uses = [b for b in response.content if getattr(b, "type", None) == "tool_use"]
            if stop == "tool_use" and tool_uses:
                results = []
                for block in tool_uses:
                    text, is_error = self.toolbox.call_json(block.name, dict(block.input or {}))
                    results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": text,
                            "is_error": is_error,
                        }
                    )
                # All results of one turn go back in a single user message.
                self.messages.append({"role": "user", "content": results})
                continue
            texts = [b.text for b in response.content if getattr(b, "type", None) == "text"]
            if not texts:
                raise LLMError(f"no report text in the response (stop_reason={stop})")
            return str(texts[-1])
        raise LLMError(f"no report after {max_turns} model turns")
