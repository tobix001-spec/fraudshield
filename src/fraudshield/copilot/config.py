"""Copilot settings (separate from the shared `fraudshield.config.Settings` contract).

Every field can be set with an env var or in the repo's ``.env`` file:

    FRAUDSHIELD_COPILOT_PROVIDER      local | claude | offline | auto   (default local)
                                      local = Ollama; if Ollama is unreachable the offline
                                      report is used. auto = local. Claude is used ONLY when
                                      this is set to "claude": a key in .env alone never
                                      enables it.
    ANTHROPIC_API_KEY                 key for the claude provider (read from .env; no prefix)
    FRAUDSHIELD_COPILOT_CLAUDE_MODEL  default claude-haiku-5-5 (cheapest current Claude);
                                      e.g. claude-sonnet-5-5 / claude-opus-5-5 for more quality
    FRAUDSHIELD_COPILOT_MAX_USD_PER_DAY  budget guard for Claude spend (default 0.50 USD/day,
                                      estimated from token usage; over budget -> local/offline)
    FRAUDSHIELD_COPILOT_EFFORT        low | medium | high | xhigh | max (default low)
    FRAUDSHIELD_COPILOT_MAX_TOKENS    per-request output cap (default 2048; 1024 truncated
                                      70% of Haiku's structured reports in the 50-case eval)
    FRAUDSHIELD_COPILOT_JUDGE_PROVIDER  local | claude (LLM-as-judge in evals; default local)
    FRAUDSHIELD_LOCAL_MODEL           Ollama model for the local provider (default qwen3:8b)
    FRAUDSHIELD_OLLAMA_URL            default http://127.0.0.1:11434
                                      (from docker-compose: http://host.docker.internal:11434)

The API key is a ``SecretStr``: it is never logged, printed or written to reports/MLflow.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from fraudshield.config import PROJECT_ROOT

ProviderName = Literal["claude", "local", "offline"]
ProviderChoice = Literal["auto", "claude", "local", "offline"]


class CopilotSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="FRAUDSHIELD_",
        env_file=(PROJECT_ROOT / ".env", ".env"),
        extra="ignore",
        populate_by_name=True,
    )

    copilot_provider: ProviderChoice = "local"

    # Claude (Anthropic API): opt-in only, cheapest model by default, hard cost guards
    anthropic_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("ANTHROPIC_API_KEY", "anthropic_api_key")
    )
    copilot_claude_model: str = "claude-haiku-5-5"
    copilot_effort: Literal["low", "medium", "high", "xhigh", "max"] = "low"
    # auto: thinking off for Haiku-class models (cheaper, fits the output cap), the model's
    # default (adaptive) for models that cannot disable it (Opus 5.5, Sonnet 5.5, Fable).
    copilot_thinking: Literal["auto", "adaptive", "disabled"] = "auto"
    copilot_max_tokens: int = Field(default=2048, ge=256, le=4096)
    copilot_claude_max_retries: int = Field(default=1, ge=0, le=1)
    copilot_max_usd_per_day: float = Field(default=0.50, ge=0.0)
    copilot_spend_path: Path = PROJECT_ROOT / "data" / "copilot" / "spend.jsonl"
    copilot_request_timeout_s: float = 120.0

    # LLM-as-judge (evals only)
    copilot_judge_provider: Literal["local", "claude"] = "local"
    copilot_judge_model: str = "claude-haiku-5-5"

    # Local LLM (Ollama)
    local_model: str = "qwen3:8b"
    ollama_url: str = "http://127.0.0.1:11434"
    local_num_ctx: int = 16384
    local_request_timeout_s: float = 300.0

    # Agent loop / guardrail
    copilot_max_tool_turns: int = Field(default=6, ge=1, le=6)
    copilot_max_retries: int = Field(default=2, ge=0, le=3)  # local provider guardrail retries

    # Retrieval and similar cases
    knowledge_dir: Path = PROJECT_ROOT / "knowledge"
    similar_cases_seed: int = 1234  # simulator seed of the labelled case library
    similar_cases_users: int = 800
    similar_cases_days: int = 21

    # Jobs, reports and analyst feedback
    copilot_max_concurrent_jobs: int = 2
    copilot_reports_path: Path = PROJECT_ROOT / "data" / "copilot" / "reports.jsonl"
    copilot_feedback_path: Path = PROJECT_ROOT / "data" / "copilot" / "feedback.jsonl"

    @property
    def has_anthropic_key(self) -> bool:
        return self.anthropic_api_key is not None and bool(
            self.anthropic_api_key.get_secret_value().strip()
        )

    @property
    def claude_enabled(self) -> bool:
        """Claude runs only when explicitly selected in settings (never because a key exists)."""
        return self.copilot_provider == "claude"

    def resolve_provider(self, requested: str | None = None) -> ProviderName:
        """None -> the configured provider; `auto` -> local (offline if Ollama is down)."""
        choice = requested or self.copilot_provider
        if choice == "auto":
            return "local"
        if choice not in ("claude", "local", "offline"):
            raise ValueError(f"unknown copilot provider {choice!r}")
        return choice  # type: ignore[return-value]

    def max_retries_for(self, provider: str) -> int:
        return self.copilot_claude_max_retries if provider == "claude" else self.copilot_max_retries
