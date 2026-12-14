"""Local provider: an Ollama-served open model, fully on the user's machine.

Uses Ollama's native ``POST /api/chat`` in two phases per attempt:

1. **Tool phase**: the conversation with the five tools; the model calls tools until it
   replies without a tool call (bounded by ``copilot_max_tool_turns``).
2. **Report phase**: one more request *without tools* and with ``format`` set to the report
   JSON schema, so Ollama constrains decoding to schema-valid JSON (small models often
   drift from free-form JSON instructions). Tools and ``format`` are not combined because a
   grammar-constrained reply cannot also call tools.

Guardrail rejections continue the same conversation (repair retry). Cost is $0 (local GPU;
electricity is not counted).
"""

from __future__ import annotations

import json
from typing import Any

import httpx

from fraudshield.copilot.config import CopilotSettings
from fraudshield.copilot.llm import LLMError
from fraudshield.copilot.prompts import retry_prompt, system_prompt, user_prompt
from fraudshield.copilot.rag import KnowledgeBase
from fraudshield.copilot.schemas import REPORT_JSON_SCHEMA, UsageStats
from fraudshield.copilot.tools import TOOL_SPECS, ToolBox

REPORT_REQUEST = (
    "Now write the case report as one JSON object with exactly these keys: summary, "
    "suspected_pattern, evidence (items: claim, source_tool, feature, value), "
    "policy_citations (items: id, reason), recommended_action, confidence, uncertainty_notes. "
    "Use only fields and values the tools returned."
)


def ollama_tools() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": spec["name"],
                "description": spec["description"],
                "parameters": spec["input_schema"],
            },
        }
        for spec in TOOL_SPECS
    ]


class OllamaBackend:
    name = "local"

    def __init__(
        self,
        settings: CopilotSettings,
        knowledge: KnowledgeBase,
        http: httpx.Client | None = None,
    ) -> None:
        self.settings = settings
        self.model = settings.local_model
        self.url = settings.ollama_url.rstrip("/")
        self._http = http
        self.system = system_prompt(knowledge, include_full_knowledge=False)
        self.tools = ollama_tools()

    @property
    def http(self) -> httpx.Client:
        if self._http is None:
            self._http = httpx.Client(timeout=self.settings.local_request_timeout_s)
        return self._http

    @property
    def label(self) -> str:
        return f"local ({self.model} via Ollama)"

    def start(self, toolbox: ToolBox, transaction_id: str) -> OllamaSession:
        return OllamaSession(self, toolbox, transaction_id)

    def cost_usd(self, usage: UsageStats) -> float:
        return 0.0

    def chat(self, messages: list[dict[str, Any]], *, tools: bool, schema: bool) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "think": False,  # qwen3-style reasoning off: tool calls + JSON, lower latency
            "options": {"temperature": 0, "seed": 0, "num_ctx": self.settings.local_num_ctx},
        }
        if tools:
            body["tools"] = self.tools
        if schema:
            body["format"] = REPORT_JSON_SCHEMA
        try:
            resp = self.http.post(f"{self.url}/api/chat", json=body)
        except httpx.HTTPError as exc:
            raise LLMError(f"Ollama unreachable at {self.url}: {type(exc).__name__}") from exc
        if resp.status_code == 400 and "think" in resp.text:
            body.pop("think")  # model without a thinking switch
            resp = self.http.post(f"{self.url}/api/chat", json=body)
        if resp.status_code >= 400:
            raise LLMError(f"Ollama HTTP {resp.status_code}: {resp.text[:300]}")
        data: dict[str, Any] = resp.json()
        return data


class OllamaSession:
    def __init__(self, backend: OllamaBackend, toolbox: ToolBox, transaction_id: str) -> None:
        self.backend = backend
        self.toolbox = toolbox
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": backend.system},
            {"role": "user", "content": user_prompt(transaction_id)},
        ]
        self.usage = UsageStats()
        self.turns = 0

    def _chat(self, *, tools: bool, schema: bool) -> dict[str, Any]:
        data = self.backend.chat(self.messages, tools=tools, schema=schema)
        self.turns += 1
        self.usage.add(
            UsageStats(
                input_tokens=int(data.get("prompt_eval_count") or 0),
                output_tokens=int(data.get("eval_count") or 0),
            )
        )
        msg = data.get("message") or {}
        return dict(msg)

    def next_report(self, feedback: list[str] | None) -> str:
        if feedback:
            self.messages.append({"role": "user", "content": retry_prompt(feedback)})
        for _ in range(self.backend.settings.copilot_max_tool_turns):
            msg = self._chat(tools=True, schema=False)
            calls = msg.get("tool_calls") or []
            self.messages.append(
                {"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls}
            )
            if not calls:
                break
            for call in calls:
                fn = call.get("function") or {}
                args = fn.get("arguments") or {}
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = {}
                name = str(fn.get("name", ""))
                text, _ = self.toolbox.call_json(name, args if isinstance(args, dict) else {})
                self.messages.append({"role": "tool", "content": text, "tool_name": name})
        self.messages.append({"role": "user", "content": REPORT_REQUEST})
        final = self._chat(tools=False, schema=True)
        content = str(final.get("content") or "")
        self.messages.append({"role": "assistant", "content": content})
        if not content.strip():
            raise LLMError("local model returned an empty report")
        return content
