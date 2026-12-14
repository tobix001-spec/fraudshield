"""Daily spend guard for paid LLM calls (Claude).

Every Claude response's estimated cost (from its token usage at list prices) is appended to a
JSONL ledger, so the budget survives restarts and also counts eval runs. Before each request the
guard projects the request's worst-case cost and refuses it (`BudgetExceededError`, an
`LLMError`, so the copilot falls back to local/offline) if today's spend (UTC) would exceed
``copilot_max_usd_per_day``.
"""

from __future__ import annotations

import json
import logging
import threading
from datetime import UTC, datetime
from pathlib import Path

from fraudshield.copilot.llm import LLMError

logger = logging.getLogger("fraudshield.copilot")


class BudgetExceededError(LLMError):
    """The daily Claude budget would be exceeded."""


class BudgetGuard:
    def __init__(self, ledger_path: Path, max_usd_per_day: float) -> None:
        self.path = Path(ledger_path)
        self.max_usd_per_day = float(max_usd_per_day)
        self._lock = threading.Lock()
        self._day = self._today()
        self._spent = self._load(self._day)

    @staticmethod
    def _today() -> str:
        return datetime.now(UTC).date().isoformat()

    def _load(self, day: str) -> float:
        if not self.path.exists():
            return 0.0
        total = 0.0
        with self.path.open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("day") == day:
                    total += float(row.get("usd", 0.0))
        return total

    def _roll(self) -> None:
        today = self._today()
        if today != self._day:
            self._day, self._spent = today, self._load(today)

    def spent_today(self) -> float:
        with self._lock:
            self._roll()
            return round(self._spent, 6)

    def remaining(self) -> float:
        return max(0.0, self.max_usd_per_day - self.spent_today())

    def check(self, projected_usd: float) -> None:
        """Raise if today's spend plus this request's worst case would exceed the budget."""
        with self._lock:
            self._roll()
            if self._spent + projected_usd > self.max_usd_per_day:
                raise BudgetExceededError(
                    f"daily Claude budget reached: spent ${self._spent:.4f} of "
                    f"${self.max_usd_per_day:.2f}, next request up to ${projected_usd:.4f}"
                )

    def record(self, usd: float, model: str) -> None:
        if usd <= 0:
            return
        with self._lock:
            self._roll()
            self._spent += usd
            row = {
                "day": self._day,
                "at": datetime.now(UTC).isoformat(),
                "model": model,
                "usd": round(usd, 6),
            }
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row) + "\n")
            except OSError:
                logger.exception("could not write the copilot spend ledger")
