"""Asynchronous copilot jobs and analyst feedback storage.

Investigations run in a small thread pool, separate from the request threads that serve
/predict, so a slow LLM call never delays scoring. Finished reports are appended to a JSONL
audit file; analyst feedback (approve / override) is appended to another JSONL file and becomes
evaluation data.
"""

from __future__ import annotations

import logging
import threading
import uuid
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from fraudshield.copilot.schemas import Action, CaseReport

logger = logging.getLogger("fraudshield.copilot")

JobStatus = Literal["queued", "running", "done", "failed"]
JOBS_KEPT = 500


class Job(BaseModel):
    job_id: str
    transaction_id: str
    provider: str
    status: JobStatus = "queued"
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    report: CaseReport | None = None
    error: str | None = None


class FeedbackRequest(BaseModel):
    verdict: Literal["approve", "override"]
    action: Action | None = Field(None, description="the analyst's action (required for override)")
    analyst: str | None = Field(None, max_length=100)
    notes: str | None = Field(None, max_length=2000)

    @model_validator(mode="after")
    def _override_needs_action(self) -> FeedbackRequest:
        if self.verdict == "override" and self.action is None:
            raise ValueError("an override needs the analyst's action (block, review or allow)")
        return self


class FeedbackRecord(BaseModel):
    job_id: str
    transaction_id: str
    provider: str
    produced_by: str
    copilot_action: Action
    final_action: Action
    verdict: Literal["approve", "override"]
    analyst: str | None
    notes: str | None
    fraud_probability: float
    scoring_model_version: str
    prompt_version: str
    recorded_at: datetime


class JsonlWriter:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def append(self, model: BaseModel) -> None:
        line = model.model_dump_json() + "\n"
        with self._lock:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write(line)
            except OSError:
                logger.exception("copilot jsonl write failed", extra={"path": str(self.path)})


class JobManager:
    def __init__(
        self,
        run: Callable[[str, str], CaseReport],
        reports_path: Path,
        feedback_path: Path,
        max_workers: int = 2,
        on_change: Callable[[int], None] | None = None,
    ) -> None:
        self._run = run
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="copilot")
        self._jobs: OrderedDict[str, Job] = OrderedDict()
        self._lock = threading.Lock()
        self._reports = JsonlWriter(reports_path)
        self._feedback = JsonlWriter(feedback_path)
        self._on_change = on_change or (lambda n: None)

    def _in_flight(self) -> int:
        return sum(1 for j in self._jobs.values() if j.status in ("queued", "running"))

    def submit(self, transaction_id: str, provider: str, force: bool = False) -> Job:
        """New job, or the existing queued/running/done job for the same (txn, provider)."""
        with self._lock:
            if not force:
                for job in reversed(self._jobs.values()):
                    same = job.transaction_id == transaction_id and job.provider == provider
                    if same and job.status != "failed":
                        return job.model_copy()
            job = Job(
                job_id=uuid.uuid4().hex[:16],
                transaction_id=transaction_id,
                provider=provider,
                created_at=datetime.now(UTC),
            )
            self._jobs[job.job_id] = job
            while len(self._jobs) > JOBS_KEPT:
                self._jobs.popitem(last=False)
            self._on_change(self._in_flight())
        self._pool.submit(self._execute, job.job_id)
        return job.model_copy()

    def _execute(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            job.status, job.started_at = "running", datetime.now(UTC)
        try:
            report = self._run(job.transaction_id, job.provider)
        except Exception as exc:
            logger.exception("copilot job failed", extra={"job_id": job_id})
            with self._lock:
                job.status, job.error = "failed", f"{type(exc).__name__}: {exc}"
                job.finished_at = datetime.now(UTC)
                self._on_change(self._in_flight())
            return
        with self._lock:
            job.status, job.report, job.finished_at = "done", report, datetime.now(UTC)
            self._on_change(self._in_flight())
        self._reports.append(job)

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return None if job is None else job.model_copy()

    def feedback(self, job_id: str, body: FeedbackRequest) -> FeedbackRecord:
        job = self.get(job_id)
        if job is None or job.report is None:
            raise LookupError(f"no finished report for job {job_id!r}")
        report = job.report
        record = FeedbackRecord(
            job_id=job_id,
            transaction_id=job.transaction_id,
            provider=report.provider,
            produced_by=report.produced_by,
            copilot_action=report.recommended_action,
            final_action=body.action
            if body.verdict == "override" and body.action
            else report.recommended_action,
            verdict=body.verdict,
            analyst=body.analyst,
            notes=body.notes,
            fraud_probability=report.fraud_probability,
            scoring_model_version=report.scoring_model_version,
            prompt_version=report.prompt_version,
            recorded_at=datetime.now(UTC),
        )
        self._feedback.append(record)
        return record

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            counts: dict[str, int] = {}
            for j in self._jobs.values():
                counts[j.status] = counts.get(j.status, 0) + 1
        return counts
