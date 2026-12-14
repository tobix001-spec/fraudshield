"""Append-only JSONL prediction log consumed by drift monitoring.

One `PredictionLogRecord` per line at `settings.prediction_log_path`.
"""

from __future__ import annotations

import contextlib
import logging
import threading
from collections.abc import Iterable
from pathlib import Path
from typing import TextIO

from fraudshield.schemas import PredictionLogRecord

logger = logging.getLogger(__name__)


class PredictionLogger:
    """Thread-safe JSONL writer. The file handle is opened lazily and flushed per batch."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self._fh: TextIO | None = None

    def _handle(self) -> TextIO:
        if self._fh is None or self._fh.closed:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = self.path.open("a", encoding="utf-8")
        return self._fh

    def log(self, record: PredictionLogRecord) -> None:
        self.log_many((record,))

    def log_many(self, records: Iterable[PredictionLogRecord]) -> None:
        payload = "".join(r.model_dump_json() + "\n" for r in records)
        if not payload:
            return
        with self._lock:
            try:
                fh = self._handle()
                fh.write(payload)
                fh.flush()
            except OSError:
                # Never fail a scoring request because the audit log is unavailable.
                logger.exception("failed to write prediction log", extra={"path": str(self.path)})
                self._close_unlocked()

    def _close_unlocked(self) -> None:
        if self._fh is not None:
            with contextlib.suppress(OSError):
                self._fh.close()
            self._fh = None

    def close(self) -> None:
        with self._lock:
            self._close_unlocked()
