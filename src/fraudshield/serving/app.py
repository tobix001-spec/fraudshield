"""FastAPI real-time scoring service.

Run locally:
    uvicorn fraudshield.serving.app:app --host 0.0.0.0 --port 8000

Configuration comes from `fraudshield.config.Settings` (FRAUDSHIELD_* env vars), e.g.
FRAUDSHIELD_MODEL_SOURCE=local|mlflow, FRAUDSHIELD_ARTIFACTS_DIR, FRAUDSHIELD_REDIS_URL,
FRAUDSHIELD_PREDICTION_LOG_PATH. Extra serving-only env vars:
    FRAUDSHIELD_LOG_LEVEL     (default INFO)
    FRAUDSHIELD_ADMIN_TOKEN   if set, POST /admin/reload-model requires header X-Admin-Token
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Annotated, Any

import pandas as pd
from fastapi import Body, FastAPI, Header, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse, RedirectResponse

from fraudshield.config import Settings, get_settings
from fraudshield.features import (
    FEATURE_NAMES,
    FeatureComputer,
    InMemoryStateStore,
    RedisStateStore,
    StateLockError,
    StateStore,
    user_lock,
)
from fraudshield.schemas import PredictionLogRecord, PredictionResponse, Transaction
from fraudshield.serving.live import router as live_router
from fraudshield.serving.metrics import METRICS_CONTENT_TYPE, ServingMetrics
from fraudshield.serving.model_loader import ModelNotLoadedError, ModelService
from fraudshield.serving.prediction_logger import PredictionLogger

MAX_BATCH_SIZE = 1000
logger = logging.getLogger("fraudshield.serving")


# --------------------------------------------------------------------------- logging
_STD_LOG_ATTRS = frozenset(
    vars(logging.LogRecord("", 0, "", 0, "", None, None)).keys() | {"message", "asctime"}
)


class JsonFormatter(logging.Formatter):
    """One JSON object per line; `extra={...}` fields are merged into the object."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in _STD_LOG_ATTRS and not key.startswith("_"):
                payload[key] = value
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(level: str | None = None) -> None:
    """Attach a JSON stdout handler to the `fraudshield` logger (idempotent)."""
    root = logging.getLogger("fraudshield")
    root.setLevel((level or os.getenv("FRAUDSHIELD_LOG_LEVEL") or "INFO").upper())
    if not any(getattr(h, "_fraudshield_json", False) for h in root.handlers):
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonFormatter())
        handler._fraudshield_json = True  # type: ignore[attr-defined]
        root.addHandler(handler)
    root.propagate = False


# --------------------------------------------------------------------------- helpers
def build_state_store(settings: Settings) -> StateStore:
    if settings.redis_url:
        return RedisStateStore(settings.redis_url)
    return InMemoryStateStore()


class _Services:
    """Everything a request handler needs, attached to `app.state.services`."""

    def __init__(
        self,
        settings: Settings,
        model: ModelService,
        store: StateStore,
        metrics: ServingMetrics,
        prediction_log: PredictionLogger,
    ) -> None:
        self.settings = settings
        self.model = model
        self.store = store
        self.metrics = metrics
        self.prediction_log = prediction_log

    def compute_features(self, txn: Transaction) -> dict[str, float]:
        # Per-user lock held by the store (Redis-side for RedisStateStore), so the
        # get -> compute -> put cycle is atomic across threads, workers and replicas.
        with user_lock(self.store, txn.user_id):
            return FeatureComputer.compute_and_update(txn, self.store)

    def score(self, txns: Sequence[Transaction]) -> list[PredictionResponse]:
        """Score txns in the given order (state is updated sequentially)."""
        t0 = time.perf_counter()
        feats = [self.compute_features(t) for t in txns]
        frame = pd.DataFrame([FeatureComputer.to_vector(f) for f in feats], columns=FEATURE_NAMES)
        probs, meta = self.model.score(frame)
        per_txn_seconds = (time.perf_counter() - t0) / max(len(txns), 1)

        threshold = float(meta.threshold)
        scored_at = datetime.now(UTC)
        responses: list[PredictionResponse] = []
        records: list[PredictionLogRecord] = []
        for txn, f, p in zip(txns, feats, probs, strict=True):
            prob = min(max(float(p), 0.0), 1.0)
            is_fraud = prob >= threshold
            responses.append(
                PredictionResponse(
                    transaction_id=txn.transaction_id,
                    fraud_probability=prob,
                    is_fraud=is_fraud,
                    threshold=threshold,
                    model_version=meta.model_version,
                    latency_ms=per_txn_seconds * 1000.0,
                )
            )
            records.append(
                PredictionLogRecord(
                    transaction_id=txn.transaction_id,
                    user_id=txn.user_id,
                    txn_timestamp=txn.timestamp,
                    scored_at=scored_at,
                    fraud_probability=prob,
                    is_fraud=is_fraud,
                    model_version=meta.model_version,
                    features=f,
                )
            )
            self.metrics.observe_prediction(prob, is_fraud, per_txn_seconds)
        self.prediction_log.log_many(records)
        return responses


def _services(request: Request) -> _Services:
    return request.app.state.services  # type: ignore[no-any-return]


def _require_model(svc: _Services) -> None:
    """Fail fast (503) *before* touching feature state when no model is loaded."""
    try:
        svc.model.snapshot()
    except ModelNotLoadedError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc


# --------------------------------------------------------------------------- app factory
def create_app(
    settings: Settings | None = None,
    model_service: ModelService | None = None,
    state_store: StateStore | None = None,
) -> FastAPI:
    """Build the API. Heavy work (model load, store connection) happens in the lifespan."""
    configure_logging()
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        model = model_service or ModelService(settings)
        if not model.is_loaded:
            model.try_load()
        store = state_store if state_store is not None else build_state_store(settings)
        metrics = ServingMetrics()
        metrics.set_model_version(model.version if model.is_loaded else None)
        plog = PredictionLogger(settings.prediction_log_path)
        app.state.services = _Services(settings, model, store, metrics, plog)
        logger.info(
            "api started",
            extra={
                "model_loaded": model.is_loaded,
                "model_source": settings.model_source,
                "state_store": type(store).__name__,
                "prediction_log": str(settings.prediction_log_path),
            },
        )
        try:
            yield
        finally:
            plog.close()
            logger.info("api stopped")

    app = FastAPI(
        title="FraudShield Scoring API",
        version="0.1.0",
        description="Real-time transaction fraud scoring with online behavioural features.",
        lifespan=lifespan,
    )

    @app.exception_handler(ModelNotLoadedError)
    async def _model_not_loaded(_: Request, exc: ModelNotLoadedError) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.exception_handler(StateLockError)
    async def _state_lock_error(_: Request, exc: StateLockError) -> JSONResponse:
        # Heavy contention on one user (or an expired lock): nothing was written, retry is safe.
        logger.warning("state lock error", extra={"error": str(exc)})
        return JSONResponse(
            status_code=503, content={"detail": str(exc)}, headers={"Retry-After": "1"}
        )

    # ---------------------------------------------------------------- scoring
    @app.post("/predict", response_model=PredictionResponse, tags=["scoring"])
    def predict(txn: Transaction, request: Request) -> PredictionResponse:
        svc = _services(request)
        _require_model(svc)
        return svc.score([txn])[0]

    @app.post("/predict/batch", response_model=list[PredictionResponse], tags=["scoring"])
    def predict_batch(
        txns: Annotated[list[Transaction], Body(min_length=1, max_length=MAX_BATCH_SIZE)],
        request: Request,
    ) -> list[PredictionResponse]:
        """Scores up to 1000 txns. Features are computed in timestamp order (so earlier txns
        in the batch form history for later ones); responses are returned in input order."""
        svc = _services(request)
        _require_model(svc)
        order = sorted(range(len(txns)), key=lambda i: (txns[i].timestamp, txns[i].transaction_id))
        scored = svc.score([txns[i] for i in order])
        out: list[PredictionResponse | None] = [None] * len(txns)
        for pos, resp in zip(order, scored, strict=True):
            out[pos] = resp
        return [r for r in out if r is not None]

    # ---------------------------------------------------------------- ops
    @app.get("/health", tags=["ops"])
    def health() -> dict[str, str]:
        """Liveness: the process is up and serving HTTP."""
        return {"status": "ok"}

    @app.get("/ready", tags=["ops"])
    def ready(request: Request) -> JSONResponse:
        """Readiness: model loaded and (if configured) Redis reachable."""
        svc = _services(request)
        checks: dict[str, Any] = {"model_loaded": svc.model.is_loaded}
        if not svc.model.is_loaded:
            checks["model_error"] = svc.model.last_error
        ping = getattr(svc.store, "ping", None)
        if callable(ping):
            try:
                checks["redis"] = bool(ping())
            except Exception as exc:  # connection errors etc.
                checks["redis"] = False
                checks["redis_error"] = f"{type(exc).__name__}: {exc}"
        ok = checks["model_loaded"] and checks.get("redis", True)
        return JSONResponse(
            status_code=200 if ok else 503,
            content={"status": "ready" if ok else "not_ready", **checks},
        )

    @app.get("/model-info", tags=["ops"])
    def model_info(request: Request) -> dict[str, Any]:
        return _services(request).model.info()

    @app.get("/metrics", tags=["ops"])
    def metrics(request: Request) -> Response:
        return Response(_services(request).metrics.render(), media_type=METRICS_CONTENT_TYPE)

    @app.post("/admin/reload-model", tags=["admin"])
    def reload_model(
        request: Request,
        x_admin_token: Annotated[str | None, Header()] = None,
    ) -> dict[str, Any]:
        """Hot-swap the model (e.g. after a new champion is promoted). On failure the
        previous model keeps serving."""
        expected = os.getenv("FRAUDSHIELD_ADMIN_TOKEN")
        if expected and x_admin_token != expected:
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="invalid admin token")
        svc = _services(request)
        previous = svc.model.version if svc.model.is_loaded else None
        try:
            svc.model.reload()
        except Exception as exc:
            logger.exception("model reload failed")
            raise HTTPException(
                status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"reload failed, previous model kept: {type(exc).__name__}: {exc}",
            ) from exc
        svc.metrics.set_model_version(svc.model.version)
        logger.info(
            "model reloaded",
            extra={"previous_version": previous, "model_version": svc.model.version},
        )
        return {"status": "reloaded", "previous_version": previous, **svc.model.info()}

    app.include_router(live_router)  # /live: Pipeline Control Room dashboard
    from fraudshield.copilot.router import router as copilot_router

    app.include_router(copilot_router)  # /copilot: AI investigation copilot (async, off /predict)

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse(url="/live/")

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon() -> Response:
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    return app


app = create_app()
