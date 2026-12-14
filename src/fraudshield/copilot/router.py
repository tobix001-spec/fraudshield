"""HTTP API of the investigation copilot, mounted on the scoring API under ``/copilot``.

    POST /copilot/investigate/{transaction_id}?provider=local|offline|claude&force=false
         -> 202 {job_id, status, transaction_id, provider, report_url}
            (403 for provider=claude unless FRAUDSHIELD_COPILOT_PROVIDER=claude; one job per
            explicit request, deduplicated per txn+provider; nothing is investigated in bulk)
    GET  /copilot/report/{job_id}
         -> {job_id, status: queued|running|done|failed, transaction_id, provider,
             created_at, started_at, finished_at, report: CaseReport | null, error}
    POST /copilot/feedback/{job_id}   {verdict: approve|override, action?, analyst?, notes?}
         -> 201 FeedbackRecord (appended to the feedback JSONL)
    GET  /copilot/status
         -> default provider, which providers are available, knowledge-base size, job counts

Tests can pre-set ``app.state.copilot_settings`` (a CopilotSettings) and
``app.state.copilot_backends`` ({"claude": backend, ...}) before the app starts.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Annotated, Any

import httpx
from fastapi import APIRouter, FastAPI, HTTPException, Query, Request, status

from fraudshield.copilot.agent import Copilot
from fraudshield.copilot.config import CopilotSettings, ProviderChoice
from fraudshield.copilot.jobs import FeedbackRecord, FeedbackRequest, Job, JobManager
from fraudshield.copilot.metrics import CopilotMetrics
from fraudshield.copilot.rag import KnowledgeBase
from fraudshield.copilot.tools import (
    CopilotResources,
    PredictionLogCaseStore,
    SimilarCaseIndex,
)

logger = logging.getLogger("fraudshield.copilot")


class CopilotState:
    def __init__(self, app: FastAPI) -> None:
        self.app = app
        services = app.state.services
        self.settings: CopilotSettings = (
            getattr(app.state, "copilot_settings", None) or CopilotSettings()
        )
        s = self.settings
        self.metrics = CopilotMetrics(services.metrics.registry)
        self.error: str | None = None
        self.copilot: Copilot | None = None
        self.jobs: JobManager | None = None
        try:
            knowledge = KnowledgeBase.from_dir(s.knowledge_dir)
        except (OSError, ValueError) as exc:
            self.error = f"knowledge base unavailable at {s.knowledge_dir}: {exc}"
            logger.warning("copilot disabled", extra={"reason": self.error})
            return
        resources = CopilotResources(
            store=PredictionLogCaseStore(
                services.settings.prediction_log_path,
                hub_getter=lambda: getattr(getattr(app.state, "live", None), "hub", None),
            ),
            model_getter=lambda: app.state.services.model.snapshot(),
            knowledge=knowledge,
            similar_factory=lambda: SimilarCaseIndex.from_simulator(
                s.similar_cases_users, s.similar_cases_days, s.similar_cases_seed
            ),
        )
        self.copilot = Copilot(
            s, resources, getattr(app.state, "copilot_backends", None), self.metrics
        )
        self.jobs = JobManager(
            lambda tid, provider: self._require().investigate(tid, provider),
            s.copilot_reports_path,
            s.copilot_feedback_path,
            max_workers=s.copilot_max_concurrent_jobs,
            on_change=self.metrics.jobs_in_flight.set,
        )

    def _require(self) -> Copilot:
        if self.copilot is None:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail=self.error)
        return self.copilot

    def require_jobs(self) -> JobManager:
        self._require()
        assert self.jobs is not None
        return self.jobs

    async def local_available(self) -> tuple[bool, str]:
        url = self.settings.ollama_url.rstrip("/")
        try:
            async with httpx.AsyncClient(timeout=0.5) as client:
                resp = await client.get(f"{url}/api/version")
            return resp.status_code == 200, f"Ollama at {url}"
        except httpx.HTTPError as exc:
            return False, f"Ollama not reachable at {url} ({type(exc).__name__})"


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    state = CopilotState(app)
    app.state.copilot = state
    try:
        yield
    finally:
        if state.jobs is not None:
            state.jobs.shutdown()


router = APIRouter(prefix="/copilot", tags=["copilot"], lifespan=_lifespan)


def _state(request: Request) -> CopilotState:
    return request.app.state.copilot  # type: ignore[no-any-return]


def _job_body(job: Job) -> dict[str, Any]:
    return job.model_dump(mode="json")


@router.post("/investigate/{transaction_id}", status_code=status.HTTP_202_ACCEPTED)
async def investigate(
    transaction_id: str,
    request: Request,
    provider: Annotated[
        ProviderChoice | None, Query(description="default: settings (auto)")
    ] = None,
    force: Annotated[
        bool, Query(description="start a new job even if one exists for this txn")
    ] = False,
) -> dict[str, Any]:
    """Queue an investigation of a logged transaction; poll the returned report_url."""
    st = _state(request)
    jobs = st.require_jobs()
    copilot = st._require()
    resolved = st.settings.resolve_provider(provider)
    if resolved == "claude" and not st.settings.claude_enabled:
        raise HTTPException(
            status.HTTP_403_FORBIDDEN,
            detail="Claude is opt-in: set FRAUDSHIELD_COPILOT_PROVIDER=claude to enable it",
        )
    if not request.app.state.services.model.is_loaded:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail="no scoring model loaded")
    record = await asyncio.to_thread(copilot.resources.store.get, transaction_id)
    if record is None:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND,
            detail=f"transaction {transaction_id!r} is not in the prediction log",
        )
    job = jobs.submit(transaction_id, resolved, force=force)
    return {
        "job_id": job.job_id,
        "status": job.status,
        "transaction_id": transaction_id,
        "provider": resolved,
        "report_url": f"/copilot/report/{job.job_id}",
    }


@router.get("/report/{job_id}")
async def report(job_id: str, request: Request) -> dict[str, Any]:
    job = _state(request).require_jobs().get(job_id)
    if job is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail=f"unknown job {job_id!r}")
    return _job_body(job)


@router.post("/feedback/{job_id}", status_code=status.HTTP_201_CREATED)
async def feedback(job_id: str, body: FeedbackRequest, request: Request) -> FeedbackRecord:
    st = _state(request)
    try:
        record = st.require_jobs().feedback(job_id, body)
    except LookupError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    st.metrics.feedback.labels(verdict=body.verdict).inc()
    return record


@router.get("/status")
async def copilot_status(request: Request) -> dict[str, Any]:
    st = _state(request)
    s = st.settings
    local_ok, local_detail = await st.local_available()
    kb = st.copilot.resources.knowledge if st.copilot else None
    return {
        "enabled": st.copilot is not None,
        "error": st.error,
        "default_provider": s.resolve_provider(None),
        "providers": {
            "offline": {"available": True, "label": "offline (no LLM)", "model": None},
            "claude": {
                "available": s.claude_enabled and s.has_anthropic_key,
                "label": f"claude ({s.copilot_claude_model})",
                "model": s.copilot_claude_model,
                "detail": (
                    "enabled"
                    if s.claude_enabled and s.has_anthropic_key
                    else "opt-in: set FRAUDSHIELD_COPILOT_PROVIDER=claude and ANTHROPIC_API_KEY"
                ),
                "budget_usd_per_day": s.copilot_max_usd_per_day,
                "spent_today_usd": st.copilot.budget.spent_today() if st.copilot else None,
            },
            "local": {
                "available": local_ok,
                "label": f"local ({s.local_model} via Ollama)",
                "model": s.local_model,
                "detail": local_detail,
            },
        },
        "knowledge": {
            "documents": len(kb.documents) if kb else 0,
            "sections": len(kb.chunks) if kb else 0,
        },
        "jobs": st.jobs.stats() if st.jobs else {},
    }
