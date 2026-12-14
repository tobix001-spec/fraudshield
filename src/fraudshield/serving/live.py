"""Live "Pipeline Control Room": a real-time view of the whole FraudShield pipeline.

Mounted on the scoring API as ``/live`` (see ``serving/app.py``)::

    GET  /live/                 the dashboard page (static/live.html, self-contained)
    GET  /live/stream           Server-Sent Events: batches of newly scored transactions,
                                tailed from the JSONL prediction log, plus heartbeats
    GET  /live/status           health of every pipeline component (real probes, <= 1 s each)
    GET  /live/explain/{id}     per-feature contributions for one logged prediction
    GET  /live/drift            PSI of the latest N logged predictions vs the first N
    POST /live/simulate         start/stop in-process synthetic traffic (labels kept in memory),
                                or inject one attack of a chosen pattern on a fresh victim
    GET  /live/summary          scoreboard: throughput, latency, alert rate, confusion counts

Honesty rules: every number comes from the prediction log, the Prometheus registry of this
API, a live probe, or the simulator's hidden labels. A component that cannot be reached is
reported as ``not_running`` (never seen up) or ``down`` (was up earlier), never as healthy.

Extra environment variables (not in ``Settings`` yet; defaults are the docker-compose host
ports, so a host-run API sees the compose stack):

    FRAUDSHIELD_KAFKA_HEALTH_ADDR   host:port for the Kafka TCP probe
                                    (default: first entry of kafka_bootstrap_servers)
    FRAUDSHIELD_MLFLOW_URL          default http://localhost:5000   (probe GET /health)
    FRAUDSHIELD_PROMETHEUS_URL      default http://localhost:9090   (probe GET /-/ready)
    FRAUDSHIELD_GRAFANA_URL         default http://localhost:3000   (probe GET /api/health)
    FRAUDSHIELD_PREFECT_URL         default http://localhost:4200   (probe GET /api/health)
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import os
import random
import time
from collections import OrderedDict, deque
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import httpx
import numpy as np
import pandas as pd
from fastapi import APIRouter, FastAPI, HTTPException, Query, Request, status
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field, model_validator

from fraudshield.config import Settings
from fraudshield.data.generator import generate_transactions
from fraudshield.features import FEATURE_NAMES, FeatureComputer
from fraudshield.monitoring.drift import PREDICTION_PSI_THRESHOLD, run_drift_check
from fraudshield.schemas import RAW_COLUMNS, PredictionLogRecord, Transaction

logger = logging.getLogger("fraudshield.serving.live")

STATIC_DIR = Path(__file__).resolve().parent / "static"
PAGE_PATH = STATIC_DIR / "live.html"

# Tailing / streaming
TAIL_INTERVAL_S = 0.25  # <= 4 SSE batches per second per client
HEARTBEAT_S = 5.0
RECENT_MAX = 5000  # records kept in memory for /explain and /drift
BASELINE_MAX = 2000  # first N records of the log = drift reference window
BACKFILL_BYTES = 2_000_000  # history read from the end of the log at startup
SSE_BACKFILL = 60  # records sent to a client when it connects
SSE_ALERT_BACKFILL = 30  # recent flagged / fraudulent records also sent on connect
SSE_BATCH_MAX = 200  # rows per SSE batch (the feed shows at most 200 rows)
SUBSCRIBER_QUEUE = 64
STREAM_ACTIVE_S = 15.0  # stream traffic seen within this window -> producer/consumer up
SIGNAL_MIN_PROB = 0.05  # attach risk signals to rows at/above this score (or flagged/fraud)

# Metrics sampling (for rps / latency quantiles over a sliding window)
SAMPLE_INTERVAL_S = 1.0
WINDOW_S = 30.0

# Simulator
SIM_PREFIX = "sim-"
SIM_TICK_S = 0.1
SIM_USERS_PER_CHUNK = 150
SIM_DAYS_PER_CHUNK = 9
SIM_WARMUP_DAYS = 3  # history pre-loaded into the feature store, not scored
SIM_MAX_BATCH = 200
SIM_LABELS_MAX = 200_000

# Attack injection (POST /live/simulate {"action": "inject", "pattern": ...})
ATTACK_HISTORY_DAYS = 14  # normal activity generated for the victim before the attack
ATTACK_MIN_HISTORY = 3  # victims need some history, or every feature looks "new"
ATTACK_MAX_SEEDS = 300  # generator draws tried until it picks the requested pattern
ATTACK_STEP_S = 0.45  # replay spacing, so the attack can be watched on the map
ATTACKS_KEPT = 12

# Probes
PROBE_TIMEOUT_S = 1.0
STATUS_CACHE_S = 2.0

ComponentStatus = Literal["up", "idle", "degraded", "down", "not_running"]

FEATURE_LABELS: dict[str, str] = {
    "amount": "Amount",
    "log_amount": "Amount (log scale)",
    "hour_of_day": "Hour of day (UTC)",
    "is_night": "Night-time (00-06 UTC)",
    "type_PAYMENT": "Type is PAYMENT",
    "type_TRANSFER": "Type is TRANSFER",
    "type_CASH_OUT": "Type is CASH_OUT",
    "type_DEBIT": "Type is DEBIT",
    "type_CASH_IN": "Type is CASH_IN",
    "user_total_txns": "Account history length",
    "user_avg_amount": "User's average amount",
    "amount_to_avg_ratio": "Amount vs user's average",
    "seconds_since_last_txn": "Time since previous txn",
    "user_txn_count_1h": "Txns in the last hour",
    "user_txn_count_24h": "Txns in the last 24 h",
    "user_amount_sum_1h": "Spend in the last hour",
    "user_amount_sum_24h": "Spend in the last 24 h",
    "is_new_merchant": "New merchant for user",
    "is_new_device": "New device for user",
    "user_n_devices": "Devices on the account",
    "is_foreign": "Abroad (country is not home)",
    "is_new_country": "First txn from this country",
    "amount_log_zscore": "Amount vs user's usual (z-score)",
    "amount_to_max_ratio": "Amount vs user's largest",
    "merchant_txn_share": "User's share at this merchant",
    "txn_type_share": "User's share of this txn type",
    "merchant_global_share": "Merchant popularity",
}
TXN_TYPE_FEATURES = [f for f in FEATURE_NAMES if f.startswith("type_")]


def _env(name: str, default: str) -> str:
    return os.getenv(name) or default


def _now() -> float:
    return time.time()


# =========================================================================== explanations
@dataclass
class Explanation:
    """Additive per-feature contributions in log-odds space (sum + base = logit)."""

    method: str
    base_value: float
    contributions: np.ndarray  # shape (n_rows, n_features)


def explain_frame(model: Any, frame: pd.DataFrame) -> Explanation | None:
    """Per-row feature contributions for `frame` (columns = FEATURE_NAMES).

    * XGBoost: exact TreeSHAP via ``Booster.predict(pred_contribs=True)``.
    * LightGBM: exact TreeSHAP via ``predict(pred_contrib=True)``.
    * Linear model (optionally at the end of an sklearn Pipeline): coef x transformed value.
    * Anything else: None (the UI then shows no risk signals instead of inventing them).
    """
    get_booster = getattr(model, "get_booster", None)
    if callable(get_booster):
        import xgboost as xgb

        raw = get_booster().predict(xgb.DMatrix(frame), pred_contribs=True)
        raw = np.asarray(raw, dtype=float)
        return Explanation("xgboost TreeSHAP (pred_contribs)", float(raw[0, -1]), raw[:, :-1])

    if type(model).__name__.startswith("LGBM"):
        raw = np.asarray(model.predict(frame, pred_contrib=True), dtype=float)
        return Explanation("lightgbm TreeSHAP (pred_contrib)", float(raw[0, -1]), raw[:, :-1])

    final, transformed = model, frame.to_numpy(dtype=float)
    steps = getattr(model, "steps", None)
    if steps:
        final = steps[-1][1]
        if len(steps) > 1:
            transformed = np.asarray(model[:-1].transform(frame), dtype=float)
    coef = getattr(final, "coef_", None)
    if coef is not None and np.asarray(coef).shape[-1] == transformed.shape[1]:
        coef_row = np.asarray(coef, dtype=float).reshape(-1, transformed.shape[1])[0]
        intercept = float(np.ravel(getattr(final, "intercept_", [0.0]))[0])
        return Explanation("linear (coefficient x scaled value)", intercept, transformed * coef_row)
    return None


def _signal(feature: str, value: float, contribution: float) -> dict[str, Any]:
    return {
        "feature": feature,
        "label": FEATURE_LABELS.get(feature, feature),
        "value": value,
        "contribution": round(float(contribution), 4),
    }


# =========================================================================== records
def _record_to_event(rec: PredictionLogRecord) -> dict[str, Any]:
    """Compact, UI-friendly view of one prediction-log line (all fields are real)."""
    f = rec.features
    txn_type = next((t.removeprefix("type_") for t in TXN_TYPE_FEATURES if f.get(t)), "?")
    return {
        "id": rec.transaction_id,
        "user": rec.user_id,
        "scored_at": rec.scored_at.isoformat(),
        "txn_ts": rec.txn_timestamp.isoformat(),
        "p": rec.fraud_probability,
        "flag": rec.is_fraud,
        "v": rec.model_version,
        "src": "sim" if rec.transaction_id.startswith(SIM_PREFIX) else "stream",
        "amount": f.get("amount"),
        "type": txn_type,
        "ratio": f.get("amount_to_avg_ratio"),
        "flags": {
            "foreign": bool(f.get("is_foreign")),
            "new_device": bool(f.get("is_new_device")),
            "new_merchant": bool(f.get("is_new_merchant")),
            "new_country": bool(f.get("is_new_country")),
            "night": bool(f.get("is_night")),
        },
    }


@dataclass
class _Entry:
    record: PredictionLogRecord
    event: dict[str, Any]
    seen_at: float


class LogHub:
    """Tails the JSONL prediction log and fans batches out to SSE subscribers.

    Runs as one asyncio task; file reads happen in a worker thread, so `/predict` (which only
    appends to the file) is never blocked or locked by the dashboard.
    """

    def __init__(self, path: Path, model_getter: Callable[[], tuple[Any, Any]]) -> None:
        self.path = path
        self._model_getter = model_getter
        self.labels: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._recent: deque[_Entry] = deque(maxlen=RECENT_MAX)
        self._index: dict[str, _Entry] = {}
        self.baseline: list[PredictionLogRecord] = []
        self._baseline_full = False
        self._offset = 0
        self._partial = b""
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self.total_seen = 0
        self.stream_seen = 0
        self.stream_flagged = 0
        self.last_event_at: float | None = None
        self.last_stream_at: float | None = None
        self._stream_times: deque[float] = deque(maxlen=20_000)

    # ------------------------------------------------------------------ reading
    def _read_initial(self) -> list[PredictionLogRecord]:
        """Baseline = first lines of the log; history = last BACKFILL_BYTES of it."""
        if not self.path.exists():
            return []
        size = self.path.stat().st_size
        with self.path.open("rb") as fh:
            for raw in fh:
                rec = _parse(raw)
                if rec is not None:
                    self.baseline.append(rec)
                    if len(self.baseline) >= BASELINE_MAX:
                        self._baseline_full = True
                        break
            start = max(0, size - BACKFILL_BYTES)
            fh.seek(start)
            chunk = fh.read(size - start)
        self._offset = size
        lines = chunk.split(b"\n")
        if start > 0:
            lines = lines[1:]  # first line is probably cut in half
        if chunk and not chunk.endswith(b"\n"):
            self._partial = lines.pop()
        return [r for r in (_parse(line) for line in lines) if r is not None]

    def _read_new(self) -> list[PredictionLogRecord]:
        try:
            size = self.path.stat().st_size
        except FileNotFoundError:
            return []
        if size < self._offset:  # truncated / rotated: start over
            self._offset, self._partial = 0, b""
        if size == self._offset:
            return []
        with self.path.open("rb") as fh:
            fh.seek(self._offset)
            data = fh.read(size - self._offset)
        self._offset += len(data)
        data = self._partial + data
        lines = data.split(b"\n")
        self._partial = lines.pop()  # b"" when data ends with a newline
        records = [r for r in (_parse(line) for line in lines) if r is not None]
        if not self._baseline_full:
            room = BASELINE_MAX - len(self.baseline)
            self.baseline.extend(records[:room])
            self._baseline_full = len(self.baseline) >= BASELINE_MAX
        return records

    # ------------------------------------------------------------------ ingest
    def _ingest(self, records: list[PredictionLogRecord], live: bool) -> list[dict[str, Any]]:
        now = _now()
        events: list[dict[str, Any]] = []
        for rec in records:
            event = _record_to_event(rec)
            truth = self.labels.get(rec.transaction_id)
            if truth is not None:
                event["truth"] = truth
            entry = _Entry(rec, event, now)
            if len(self._recent) == self._recent.maxlen:
                old = self._recent[0]
                self._index.pop(old.record.transaction_id, None)
            self._recent.append(entry)
            self._index[rec.transaction_id] = entry
            events.append(event)
            self.total_seen += 1
            if event["src"] == "stream":
                self.stream_seen += 1
                self.stream_flagged += int(rec.is_fraud)
                if live:
                    self.last_stream_at = now
                    self._stream_times.append(now)
        if events and live:
            self.last_event_at = now
        return events

    def _attach_signals(self, events: list[dict[str, Any]], records: list[PredictionLogRecord]):
        """Top contributions for rows worth explaining (one vectorised model call)."""
        rows = [
            i
            for i, (e, r) in enumerate(zip(events, records, strict=True))
            if r.is_fraud
            or r.fraud_probability >= SIGNAL_MIN_PROB
            or e.get("truth", {}).get("fraud")
        ]
        if not rows:
            return
        try:
            model, _meta = self._model_getter()
        except Exception:  # no model loaded: no explanations, rows still stream
            return
        frame = pd.DataFrame(
            [FeatureComputer.to_vector(records[i].features) for i in rows], columns=FEATURE_NAMES
        )
        try:
            expl = explain_frame(model, frame)
        except Exception:
            logger.exception("risk-signal computation failed")
            return
        if expl is None:
            return
        for row_pos, i in enumerate(rows):
            contrib = expl.contributions[row_pos]
            order = np.argsort(contrib)
            feats = records[i].features
            up = [
                _signal(FEATURE_NAMES[j], feats.get(FEATURE_NAMES[j], 0.0), contrib[j])
                for j in order[::-1][:3]
                if contrib[j] > 0
            ]
            down = [
                _signal(FEATURE_NAMES[j], feats.get(FEATURE_NAMES[j], 0.0), contrib[j])
                for j in order[:2]
                if contrib[j] < 0
            ]
            events[i]["signals"] = {"up": up, "down": down}

    # ------------------------------------------------------------------ public
    async def start(self) -> None:
        initial = await asyncio.to_thread(self._read_initial)
        self._ingest(initial, live=False)

    async def run(self) -> None:
        while True:
            try:
                records = await asyncio.to_thread(self._read_new)
                if records:
                    events = self._ingest(records, live=True)
                    tail_events, tail_records = events[-SSE_BATCH_MAX:], records[-SSE_BATCH_MAX:]
                    await asyncio.to_thread(self._attach_signals, tail_events, tail_records)
                    self._broadcast(
                        {"type": "batch", "n_total": len(events), "records": tail_events}
                    )
            except Exception:
                logger.exception("prediction-log tail failed")
            await asyncio.sleep(TAIL_INTERVAL_S)

    def _broadcast(self, payload: dict[str, Any]) -> None:
        for q in list(self._subscribers):
            if q.full():  # slow client: drop its oldest batch rather than block the hub
                with contextlib.suppress(asyncio.QueueEmpty):
                    q.get_nowait()
            q.put_nowait(payload)

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=SUBSCRIBER_QUEUE)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        self._subscribers.discard(q)

    @property
    def n_subscribers(self) -> int:
        return len(self._subscribers)

    def backfill(self, n: int = SSE_BACKFILL) -> list[dict[str, Any]]:
        return [e.event for e in list(self._recent)[-n:]]

    def backfill_alerts(self, n: int = SSE_ALERT_BACKFILL) -> list[dict[str, Any]]:
        """Latest flagged or (known) fraudulent records, oldest first, so a page that opens
        mid-session starts with a populated alert list rather than an empty one."""
        out: list[dict[str, Any]] = []
        for entry in reversed(self._recent):
            ev = entry.event
            if ev["flag"] or ev.get("truth", {}).get("fraud"):
                out.append(ev)
                if len(out) >= n:
                    break
        return out[::-1]

    def get(self, transaction_id: str) -> PredictionLogRecord | None:
        entry = self._index.get(transaction_id)
        return entry.record if entry else None

    def recent_records(self, n: int) -> list[PredictionLogRecord]:
        return [e.record for e in list(self._recent)[-n:]]

    def stream_rate(self, window: float = 10.0) -> float:
        cutoff = _now() - window
        return sum(1 for t in self._stream_times if t >= cutoff) / window

    def stream_active(self) -> bool:
        return self.last_stream_at is not None and _now() - self.last_stream_at < STREAM_ACTIVE_S


def _parse(raw: bytes) -> PredictionLogRecord | None:
    raw = raw.strip()
    if not raw:
        return None
    try:
        return PredictionLogRecord.model_validate_json(raw)
    except ValueError:
        return None


# =========================================================================== metrics sampler
@dataclass
class _MetricSample:
    t: float
    latency_buckets: list[tuple[float, float]]  # (upper bound, cumulative count)
    latency_count: float
    fraud: float
    legit: float


def _read_metrics(metrics: Any) -> tuple[_MetricSample, list[tuple[float, float]]]:
    """Snapshot the Prometheus registry of this API process."""
    lat: list[tuple[float, float]] = []
    lat_count = 0.0
    for m in metrics.prediction_latency.collect():
        for s in m.samples:
            if s.name.endswith("_bucket"):
                lat.append((float(s.labels["le"]), s.value))
            elif s.name.endswith("_count"):
                lat_count = s.value
    prob: list[tuple[float, float]] = []
    for m in metrics.fraud_probability.collect():
        for s in m.samples:
            if s.name.endswith("_bucket"):
                prob.append((float(s.labels["le"]), s.value))
    outcomes = {"fraud": 0.0, "legit": 0.0}
    for m in metrics.predictions_total.collect():
        for s in m.samples:
            if s.name.endswith("_total"):
                outcomes[s.labels["outcome"]] = s.value
    sample = _MetricSample(_now(), lat, lat_count, outcomes["fraud"], outcomes["legit"])
    return sample, prob


def histogram_quantile(q: float, buckets: list[tuple[float, float]]) -> float | None:
    """Prometheus `histogram_quantile` on cumulative (le, count) buckets."""
    if not buckets:
        return None
    buckets = sorted(buckets)
    total = buckets[-1][1]
    if total <= 0:
        return None
    rank = q * total
    prev_le, prev_count = 0.0, 0.0
    for le, count in buckets:
        if count >= rank:
            if math.isinf(le):
                return prev_le
            if count == prev_count:
                return le
            return prev_le + (le - prev_le) * (rank - prev_count) / (count - prev_count)
        prev_le, prev_count = le, count
    return prev_le


class MetricsSampler:
    """Samples the registry once a second so rates and quantiles cover a sliding window."""

    def __init__(self, metrics_getter: Callable[[], Any]) -> None:
        self._metrics_getter = metrics_getter
        self.samples: deque[_MetricSample] = deque(maxlen=int(WINDOW_S / SAMPLE_INTERVAL_S) + 2)

    def sample(self) -> None:
        self.samples.append(_read_metrics(self._metrics_getter())[0])

    async def run(self) -> None:
        while True:
            try:
                self.sample()
            except Exception:
                logger.exception("metrics sampling failed")
            await asyncio.sleep(SAMPLE_INTERVAL_S)

    def summary(self) -> dict[str, Any]:
        now_sample, prob = _read_metrics(self._metrics_getter())
        old = self.samples[0] if self.samples else None
        out: dict[str, Any] = {
            "total_scored": now_sample.fraud + now_sample.legit,
            "total_flagged": now_sample.fraud,
            "latency_p50_ms_lifetime": _ms(histogram_quantile(0.5, now_sample.latency_buckets)),
            "latency_p99_ms_lifetime": _ms(histogram_quantile(0.99, now_sample.latency_buckets)),
        }
        if old is not None and now_sample.t - old.t >= 0.5:
            dt = now_sample.t - old.t
            d_total = (now_sample.fraud + now_sample.legit) - (old.fraud + old.legit)
            d_fraud = now_sample.fraud - old.fraud
            window = [
                (le, c - oc)
                for (le, c), (_, oc) in zip(
                    now_sample.latency_buckets, old.latency_buckets, strict=False
                )
            ]
            out.update(
                window_s=round(dt, 1),
                rps=d_total / dt,
                alert_rate=(d_fraud / d_total) if d_total else None,
                latency_p50_ms=_ms(histogram_quantile(0.5, window)),
                latency_p99_ms=_ms(histogram_quantile(0.99, window)),
            )
        else:
            out.update(
                window_s=0.0, rps=None, alert_rate=None, latency_p50_ms=None, latency_p99_ms=None
            )
        prev = 0.0
        hist = []
        lo = 0.0
        for le, cum in sorted(prob):
            hist.append({"lo": lo, "hi": min(le, 1.0), "count": cum - prev})
            prev, lo = cum, le
            if le >= 1.0:
                break
        out["score_histogram"] = hist
        return out


def _ms(seconds: float | None) -> float | None:
    return None if seconds is None else seconds * 1000.0


# =========================================================================== simulator
AttackPattern = Literal["account_takeover", "card_testing", "stealth"]


class SimulateRequest(BaseModel):
    action: Literal["start", "stop", "inject"]
    rate: float = Field(20.0, ge=1.0, le=200.0, description="transactions per second")
    victim_rate: float = Field(
        0.12, ge=0.0, le=0.5, description="share of simulated users attacked by a fraudster"
    )
    amount_shift: float = Field(
        1.0, ge=0.2, le=5.0, description="multiply all amounts (>1 simulates data drift)"
    )
    pattern: AttackPattern | None = Field(
        None, description="inject only: which of the generator's fraud patterns to launch"
    )

    @model_validator(mode="after")
    def _inject_needs_pattern(self) -> SimulateRequest:
        if self.action == "inject" and self.pattern is None:
            raise ValueError("action 'inject' requires a pattern")
        return self


@dataclass
class Scoreboard:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0
    fraud_amount_caught: float = 0.0
    fraud_amount_missed: float = 0.0
    by_pattern: dict[str, dict[str, int]] = field(default_factory=dict)

    def update(self, truth: dict[str, Any], flagged: bool) -> None:
        if truth["fraud"]:
            pat = self.by_pattern.setdefault(truth["pattern"], {"total": 0, "caught": 0})
            pat["total"] += 1
            if flagged:
                self.tp += 1
                pat["caught"] += 1
                self.fraud_amount_caught += truth["amount"]
            else:
                self.fn += 1
                self.fraud_amount_missed += truth["amount"]
        elif flagged:
            self.fp += 1
        else:
            self.tn += 1

    def to_dict(self, review_cost: float) -> dict[str, Any]:
        n_alerts = self.tp + self.fp
        n_fraud = self.tp + self.fn
        return {
            **asdict(self),
            "n": self.tp + self.fp + self.fn + self.tn,
            "precision": self.tp / n_alerts if n_alerts else None,
            "recall": self.tp / n_fraud if n_fraud else None,
            "review_cost": self.fp * review_cost,
            "review_cost_per_alert": review_cost,
            "net_saved": self.fraud_amount_caught - n_alerts * review_cost,
        }


def _to_transaction(rec: dict[str, Any]) -> Transaction:
    data = {k: rec[k] for k in RAW_COLUMNS}
    data["timestamp"] = pd.Timestamp(data["timestamp"]).to_pydatetime()
    return Transaction.model_validate(data)


def build_attack(
    pattern: str, rng: random.Random, now: pd.Timestamp
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One fresh victim with `pattern`: ``(normal history, attack txns)``, oldest first.

    Uses the project's generator unchanged: a one-user population with ``victim_rate=1`` is
    drawn with new seeds until the generator itself picks `pattern` for the victim (and the
    victim has some normal activity before the attack). Everything is then shifted in time so
    the attack's last transaction happens at `now`; the generator's spacing between attack
    transactions (seconds to hours) is kept in the event timestamps.
    """
    for _ in range(ATTACK_MAX_SEEDS):
        df = generate_transactions(
            n_users=1, days=ATTACK_HISTORY_DAYS, seed=rng.randrange(1, 2**31), victim_rate=1.0
        )
        fraud_mask = df["is_fraud"] == 1
        if not fraud_mask.any() or df.loc[fraud_mask, "fraud_pattern"].iloc[0] != pattern:
            continue
        ts = pd.to_datetime(df["timestamp"], utc=True)
        history_mask = ~fraud_mask & (ts < ts[fraud_mask].min())
        if history_mask.sum() < ATTACK_MIN_HISTORY:
            continue
        df["timestamp"] = ts + (now - ts[fraud_mask].max())
        return df.loc[history_mask].copy(), df.loc[fraud_mask].copy()
    raise RuntimeError(
        f"generator did not produce a {pattern!r} attack in {ATTACK_MAX_SEEDS} tries"
    )


@dataclass
class Attack:
    """One injected attack and what the model did with each of its transactions."""

    id: str
    pattern: str
    user: str
    txn_ids: list[str]
    amounts: list[float]
    started_at: float
    results: list[dict[str, Any]] = field(default_factory=list)
    finished_at: float | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        flagged = [r for r in self.results if r["flagged"]]
        done = self.finished_at is not None
        n_flagged, n = len(flagged), len(self.txn_ids)
        if not done:
            verdict = "running"
        elif self.error is not None:
            verdict = "error"
        elif n_flagged == 0:
            verdict = "missed"
        else:
            verdict = "caught" if n_flagged == n else "partly_caught"
        latencies = [r["latency_ms"] for r in self.results]
        return {
            "id": self.id,
            "pattern": self.pattern,
            "user": self.user,
            "n_txns": n,
            "txn_ids": self.txn_ids,
            "scored": len(self.results),
            "flagged": n_flagged,
            "first_flag_at": next(
                (i + 1 for i, r in enumerate(self.results) if r["flagged"]), None
            ),
            "amount_total": round(sum(self.amounts), 2),
            "amount_caught": round(sum(r["amount"] for r in flagged), 2),
            "max_p": max((r["p"] for r in self.results), default=None),
            "mean_latency_ms": sum(latencies) / len(latencies) if latencies else None,
            "done": done,
            "verdict": verdict,
            "error": self.error,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "results": self.results,
        }


class Simulator:
    """Background producer of synthetic traffic that is scored in-process.

    Transactions come from the project's own generator (with an elevated attack rate so
    detection is visible in minutes), are shifted by whole days so the first event lands in
    the last 24 h (whole days keep hour-of-day features intact). Each user's first
    SIM_WARMUP_DAYS of legit activity is written to the feature store as history (not
    scored, not counted), the way a production Redis already holds it. The rest is scored
    through
    `_Services.score`, the exact code path behind `/predict` (features, model, metrics,
    prediction log). Ground-truth labels stay in memory only, for the scoreboard.
    """

    def __init__(self, services_getter: Callable[[], Any], labels: OrderedDict) -> None:
        self._services_getter = services_getter
        self.labels: OrderedDict[str, dict[str, Any]] = labels
        self.config = SimulateRequest(action="stop")
        self.task: asyncio.Task[None] | None = None
        self.scoreboard = Scoreboard()
        self.sent = 0
        self.chunks = 0
        self.started_at: float | None = None
        self.last_error: str | None = None
        self._pending: deque[Transaction] = deque()
        self._stopping = False
        self.attacks: deque[Attack] = deque(maxlen=ATTACKS_KEPT)
        self._attack_seq = 0
        self._attack_tasks: set[asyncio.Task[None]] = set()

    @property
    def running(self) -> bool:
        return self.task is not None and not self.task.done()

    def _make_chunk(self) -> list[Transaction]:
        cfg = self.config
        self.chunks += 1
        tag = f"{int(time.time()) % 100000:05d}{self.chunks:03d}"
        df = generate_transactions(
            n_users=SIM_USERS_PER_CHUNK,
            days=SIM_DAYS_PER_CHUNK,
            seed=random.randrange(1, 2**31),
            victim_rate=cfg.victim_rate,
            amount_shift=cfg.amount_shift,
        )
        ts = pd.to_datetime(df["timestamp"], utc=True)
        days = math.floor((pd.Timestamp.now(tz="UTC") - ts.min()) / pd.Timedelta(1, unit="D"))
        df["timestamp"] = ts + pd.Timedelta(days, unit="D")
        df["transaction_id"] = SIM_PREFIX + tag + "-" + df["transaction_id"].astype(str)
        df["user_id"] = "sim" + tag + "-" + df["user_id"].astype(str)

        # Pre-load each simulated user's first days of (legit) activity into the feature store,
        # as production Redis would already hold it; otherwise every user starts cold.
        warm_mask = df["timestamp"] < df["timestamp"].min() + pd.Timedelta(
            SIM_WARMUP_DAYS, unit="D"
        )
        svc = self._services_getter()
        for row in df.loc[warm_mask & (df["is_fraud"] == 0), RAW_COLUMNS].itertuples(index=False):
            svc.compute_features(_to_transaction(row._asdict()))
        df = df.loc[~warm_mask]

        txns: list[Transaction] = []
        for row in df[[*RAW_COLUMNS, "is_fraud", "fraud_pattern"]].itertuples(index=False):
            rec = row._asdict()
            self.labels[rec["transaction_id"]] = {
                "fraud": bool(rec["is_fraud"]),
                "pattern": str(rec["fraud_pattern"]),
                "amount": float(rec["amount"]),
            }
            txns.append(_to_transaction(rec))
        while len(self.labels) > SIM_LABELS_MAX:
            self.labels.popitem(last=False)
        return txns

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        last, credit = loop.time(), 0.0
        while not self._stopping:
            await asyncio.sleep(SIM_TICK_S)
            now = loop.time()
            credit = min(credit + (now - last) * self.config.rate, float(SIM_MAX_BATCH))
            last = now
            n = int(credit)
            if n == 0:
                continue
            credit -= n
            while len(self._pending) < n:
                self._pending.extend(await asyncio.to_thread(self._make_chunk))
            batch = [self._pending.popleft() for _ in range(n)]
            svc = self._services_getter()
            try:
                responses = await asyncio.to_thread(svc.score, batch)
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
                logger.exception("simulator scoring failed; simulator stopped")
                return
            for txn, resp in zip(batch, responses, strict=True):
                truth = self.labels.get(txn.transaction_id)
                if truth is not None:
                    self.scoreboard.update(truth, resp.is_fraud)
            self.sent += n

    async def start(self, req: SimulateRequest) -> None:
        reconfigure = req.victim_rate != self.config.victim_rate or (
            req.amount_shift != self.config.amount_shift
        )
        self.config = req
        if reconfigure:
            self._pending.clear()  # next chunk uses the new attack rate / amount shift
        if self.running:
            return
        self.scoreboard = Scoreboard()
        self.sent = 0
        self.last_error = None
        self.started_at = _now()
        self._stopping = False
        self.task = asyncio.create_task(self._run(), name="fraudshield-live-simulator")

    async def stop(self) -> None:
        """Let the in-flight batch finish (so counters match what was scored), then stop."""
        if self.task is not None:
            self._stopping = True
            try:
                await asyncio.wait_for(asyncio.shield(self.task), timeout=5.0)
            except TimeoutError:
                self.task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await self.task
        self.task = None

    # ------------------------------------------------------------------ attack injection
    async def inject(self, pattern: str) -> Attack:
        """Launch one attack of `pattern` on a fresh victim, right now.

        The victim's normal history goes into the feature store (not scored, like the
        simulator's warm-up); the attack transactions are then scored one by one through
        `_Services.score` (the /predict code path), ATTACK_STEP_S apart so they can be
        followed on the page. Labels are recorded first, so the feed and the scoreboard
        know the ground truth. Works with or without the background simulator running.
        """
        self._attack_seq += 1
        tag = f"{int(time.time()) % 100000:05d}{self._attack_seq:03d}"
        history, attack_df = await asyncio.to_thread(
            build_attack, pattern, random.Random(), pd.Timestamp.now(tz="UTC")
        )
        user = f"sim{tag}-u_victim{self._attack_seq:03d}"
        svc = self._services_getter()

        def warm_up() -> None:
            for row in history[RAW_COLUMNS].itertuples(index=False):
                svc.compute_features(_to_transaction({**row._asdict(), "user_id": user}))

        await asyncio.to_thread(warm_up)
        txns: list[Transaction] = []
        for i, row in enumerate(attack_df[RAW_COLUMNS].itertuples(index=False)):
            rec = {**row._asdict(), "user_id": user, "transaction_id": f"{SIM_PREFIX}atk{tag}-{i}"}
            txns.append(_to_transaction(rec))
            self.labels[rec["transaction_id"]] = {
                "fraud": True,
                "pattern": pattern,
                "amount": float(rec["amount"]),
                "attack": f"atk{tag}",
            }
        attack = Attack(
            id=f"atk{tag}",
            pattern=pattern,
            user=user,
            txn_ids=[t.transaction_id for t in txns],
            amounts=[t.amount for t in txns],
            started_at=_now(),
        )
        self.attacks.append(attack)
        task = asyncio.create_task(self._run_attack(attack, txns), name=f"live-attack-{tag}")
        self._attack_tasks.add(task)
        task.add_done_callback(self._attack_tasks.discard)
        return attack

    async def _run_attack(self, attack: Attack, txns: list[Transaction]) -> None:
        try:
            for i, txn in enumerate(txns):
                if i:
                    await asyncio.sleep(ATTACK_STEP_S)
                svc = self._services_getter()
                (resp,) = await asyncio.to_thread(svc.score, [txn])
                self.scoreboard.update(self.labels[txn.transaction_id], resp.is_fraud)
                self.sent += 1
                attack.results.append(
                    {
                        "id": txn.transaction_id,
                        "amount": txn.amount,
                        "p": resp.fraud_probability,
                        "flagged": resp.is_fraud,
                        "latency_ms": resp.latency_ms,
                    }
                )
        except Exception as exc:
            attack.error = f"{type(exc).__name__}: {exc}"
            logger.exception("attack injection failed")
        finally:
            attack.finished_at = _now()

    async def cancel_attacks(self) -> None:
        for task in list(self._attack_tasks):
            task.cancel()
        for task in list(self._attack_tasks):
            with contextlib.suppress(asyncio.CancelledError):
                await task

    def state(self, review_cost: float) -> dict[str, Any]:
        return {
            "running": self.running,
            "rate": self.config.rate,
            "victim_rate": self.config.victim_rate,
            "amount_shift": self.config.amount_shift,
            "sent": self.sent,
            "started_at": self.started_at,
            "last_error": self.last_error,
            "scoreboard": self.scoreboard.to_dict(review_cost),
            "attacks": [a.to_dict() for a in self.attacks],
        }


# =========================================================================== probes
@dataclass
class ProbeTargets:
    kafka_addr: str
    mlflow_url: str
    prometheus_url: str
    grafana_url: str
    prefect_url: str

    @classmethod
    def from_env(cls, settings: Settings) -> ProbeTargets:
        first_broker = settings.kafka_bootstrap_servers.split(",")[0].strip()
        return cls(
            kafka_addr=_env("FRAUDSHIELD_KAFKA_HEALTH_ADDR", first_broker),
            mlflow_url=_env("FRAUDSHIELD_MLFLOW_URL", "http://localhost:5000").rstrip("/"),
            prometheus_url=_env("FRAUDSHIELD_PROMETHEUS_URL", "http://localhost:9090").rstrip("/"),
            grafana_url=_env("FRAUDSHIELD_GRAFANA_URL", "http://localhost:3000").rstrip("/"),
            prefect_url=_env("FRAUDSHIELD_PREFECT_URL", "http://localhost:4200").rstrip("/"),
        )


@dataclass
class ProbeResult:
    ok: bool
    detail: str
    latency_ms: float | None = None
    degraded: bool = False


async def probe_tcp(addr: str, timeout: float = PROBE_TIMEOUT_S) -> ProbeResult:
    host, _, port = addr.rpartition(":")
    t0 = time.perf_counter()

    async def _connect() -> asyncio.StreamWriter:
        try:
            # happy eyeballs: don't stall on an unreachable ::1 before trying 127.0.0.1
            _, w = await asyncio.open_connection(host, int(port), happy_eyeballs_delay=0.1)
        except TypeError:  # uvloop (uvicorn[standard], the Docker image) lacks the kwarg
            _, w = await asyncio.open_connection(host, int(port))
        return w

    try:
        writer = await asyncio.wait_for(_connect(), timeout)
    except (OSError, ValueError) as exc:  # TimeoutError is an OSError
        return ProbeResult(False, f"TCP {addr} unreachable ({type(exc).__name__})")
    writer.close()
    with contextlib.suppress(Exception):
        await writer.wait_closed()
    return ProbeResult(True, f"TCP {addr} accepting connections", _elapsed_ms(t0))


async def probe_http(
    client: httpx.AsyncClient, url: str, check: Callable[[httpx.Response], bool] | None = None
) -> ProbeResult:
    t0 = time.perf_counter()
    try:
        resp = await client.get(url, timeout=PROBE_TIMEOUT_S)
    except httpx.HTTPError as exc:
        return ProbeResult(False, f"GET {url} failed ({type(exc).__name__})")
    ms = _elapsed_ms(t0)
    if resp.status_code >= 400:
        return ProbeResult(False, f"GET {url} -> HTTP {resp.status_code}", ms)
    if check is not None and not check(resp):
        return ProbeResult(True, f"GET {url} -> {resp.text[:80]}", ms, degraded=True)
    return ProbeResult(True, f"GET {url} -> HTTP {resp.status_code}", ms)


def _elapsed_ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000.0, 1)


def _grafana_db_ok(resp: httpx.Response) -> bool:
    try:
        return resp.json().get("database") == "ok"
    except ValueError:
        return False


# =========================================================================== state
class LiveState:
    """Everything the /live endpoints need; one instance per app (on app.state.live)."""

    def __init__(self, app: FastAPI) -> None:
        self.app = app
        services = app.state.services
        self.settings: Settings = services.settings
        self.targets = ProbeTargets.from_env(self.settings)
        self.hub = LogHub(Path(self.settings.prediction_log_path), self._model_snapshot)
        self.sim = Simulator(lambda: self.app.state.services, self.hub.labels)
        self.sampler = MetricsSampler(lambda: self.app.state.services.metrics)
        self.http = httpx.AsyncClient()
        self.tasks: list[asyncio.Task[None]] = []
        self._ever_up: set[str] = set()
        self._status_cache: tuple[float, dict[str, Any]] | None = None
        self._drift_cache: dict[int, tuple[float, int, dict[str, Any]]] = {}
        self.started_at = _now()

    @property
    def services(self) -> Any:
        return self.app.state.services

    def _model_snapshot(self) -> tuple[Any, Any]:
        return self.services.model.snapshot()  # type: ignore[no-any-return]

    async def start(self) -> None:
        await self.hub.start()
        self.sampler.sample()
        self.tasks = [
            asyncio.create_task(self.hub.run(), name="fraudshield-live-tail"),
            asyncio.create_task(self.sampler.run(), name="fraudshield-live-metrics"),
        ]

    async def stop(self) -> None:
        await self.sim.stop()
        await self.sim.cancel_attacks()
        for task in self.tasks:
            task.cancel()
        for task in self.tasks:
            with contextlib.suppress(asyncio.CancelledError):
                await task
        await self.http.aclose()

    def mode(self) -> str:
        sim, stream = self.sim.running, self.hub.stream_active()
        if sim and stream:
            return "live_stack+simulator"
        if stream:
            return "live_stack"
        if sim:
            return "simulator"
        return "idle"

    # ------------------------------------------------------------------ status
    def _component(
        self, key: str, result: ProbeResult | None, *, label: str, probe: str, **extra: Any
    ) -> dict[str, Any]:
        st: ComponentStatus
        if result is None:
            st = extra.pop("status")
            detail = extra.pop("detail")
            latency = None
        else:
            detail, latency = result.detail, result.latency_ms
            if result.ok:
                st = "degraded" if result.degraded else "up"
            else:
                st = "down" if key in self._ever_up else "not_running"
        if st in ("up", "idle", "degraded"):
            self._ever_up.add(key)
        return {
            "status": st,
            "label": label,
            "probe": probe,
            "detail": detail,
            "latency_ms": latency,
            **extra,
        }

    async def status(self) -> dict[str, Any]:
        cached = self._status_cache
        if cached is not None and _now() - cached[0] < STATUS_CACHE_S:
            return cached[1]
        t = self.targets
        kafka, mlflow, prom, grafana, prefect, redis = await asyncio.gather(
            probe_tcp(t.kafka_addr),
            probe_http(self.http, f"{t.mlflow_url}/health"),
            probe_http(self.http, f"{t.prometheus_url}/-/ready"),
            probe_http(self.http, f"{t.grafana_url}/api/health", _grafana_db_ok),
            probe_http(self.http, f"{t.prefect_url}/api/health"),
            self._probe_redis(),
        )
        svc = self.services
        model_loaded = svc.model.is_loaded
        meta = svc.model.metadata if model_loaded else None
        stream_active = self.hub.stream_active()
        stream_rate = self.hub.stream_rate()
        last_stream = self.hub.last_stream_at
        stream_ago = None if last_stream is None else round(_now() - last_stream, 1)

        def inferred(name: str, role: str) -> dict[str, Any]:
            if stream_active:
                st, detail = "up", f"{role}: stream records seen {stream_ago}s ago"
            elif kafka.ok:
                st, detail = "idle", f"{role}: no stream traffic in the last {STREAM_ACTIVE_S:.0f}s"
            else:
                st, detail = "not_running", f"{role}: Kafka unreachable, no stream traffic"
            return self._component(
                name,
                None,
                label=name.capitalize(),
                probe="inferred from stream records in the prediction log",
                status=st,
                detail=detail,
                rate=stream_rate,
            )

        components: dict[str, Any] = {
            "producer": inferred("producer", "Kafka producer"),
            "kafka": self._component(
                "kafka", kafka, label="Kafka", probe=f"tcp {t.kafka_addr}", rate=stream_rate
            ),
            "consumer": inferred("consumer", "Scoring consumer"),
            "api": self._component(
                "api",
                None,
                label="Scoring API",
                probe="in-process",
                status="up" if model_loaded else "degraded",
                detail="serving this page" + ("" if model_loaded else "; no model loaded (503)"),
            ),
            "features": self._component(
                "features",
                redis,
                label="Feature store",
                probe="redis PING" if self.settings.redis_url else "in-process",
                backend=type(svc.store).__name__,
            ),
            "model": self._component(
                "model",
                None,
                label="Model",
                probe="in-process",
                status="up" if model_loaded else "down",
                detail=(
                    f"{meta.model_type} v{meta.model_version} from {svc.model.source_description}"
                    if meta
                    else (svc.model.last_error or "no model loaded")
                ),
                model_type=meta.model_type if meta else None,
                model_version=meta.model_version if meta else None,
            ),
            "decision": self._component(
                "decision",
                None,
                label="Decision",
                probe="in-process",
                status="up" if model_loaded else "down",
                detail=f"flag if P(fraud) >= {meta.threshold:.3f}" if meta else "no threshold",
                threshold=float(meta.threshold) if meta else None,
            ),
            "alerts": self._component(
                "alerts",
                None,
                label="Alerts topic",
                probe="inferred (consumer publishes flagged stream txns to Kafka)",
                status=("up" if stream_active else "idle") if kafka.ok else "not_running",
                detail=(
                    f"{self.settings.kafka_alerts_topic}: {self.hub.stream_flagged} flagged "
                    "stream txns seen"
                    if kafka.ok
                    else "Kafka unreachable"
                ),
                flagged=self.hub.stream_flagged,
            ),
            "simulator": self._component(
                "simulator",
                None,
                label="Simulator",
                probe="in-process",
                status="up" if self.sim.running else "idle",
                detail=(
                    f"{self.sim.config.rate:g} txn/s, {self.sim.sent} sent"
                    if self.sim.running
                    else (self.sim.last_error or "stopped")
                ),
                rate=self.sim.config.rate if self.sim.running else 0.0,
            ),
            "mlflow": self._component("mlflow", mlflow, label="MLflow", probe="http /health"),
            "prometheus": self._component(
                "prometheus", prom, label="Prometheus", probe="http /-/ready"
            ),
            "grafana": self._component(
                "grafana", grafana, label="Grafana", probe="http /api/health"
            ),
            "drift": self._component(
                "drift",
                None,
                label="Drift monitor",
                probe="in-process (PSI on the prediction log)",
                status="up" if self.hub.total_seen >= 200 else "idle",
                detail=f"{self.hub.total_seen} logged predictions available",
            ),
            "retrain": self._component(
                "retrain", prefect, label="Retrain flow", probe="http Prefect /api/health"
            ),
        }
        payload = {
            "checked_at": datetime.now(UTC).isoformat(),
            "mode": self.mode(),
            "stream_last_seen_s": stream_ago,
            "components": components,
        }
        self._status_cache = (_now(), payload)
        return payload

    async def _probe_redis(self) -> ProbeResult:
        store = self.services.store
        ping = getattr(store, "ping", None)
        if not self.settings.redis_url or not callable(ping):
            return ProbeResult(True, f"in-memory state ({type(store).__name__}); no Redis set")
        t0 = time.perf_counter()
        try:
            ok = await asyncio.wait_for(asyncio.to_thread(ping), PROBE_TIMEOUT_S)
        except Exception as exc:
            return ProbeResult(False, f"redis PING failed ({type(exc).__name__})")
        return ProbeResult(
            bool(ok), "redis PING -> PONG" if ok else "redis PING failed", _elapsed_ms(t0)
        )

    # ------------------------------------------------------------------ drift
    async def drift(self, n: int) -> dict[str, Any]:
        cached = self._drift_cache.get(n)
        if cached is not None and _now() - cached[0] < 5.0 and cached[1] == self.hub.total_seen:
            return cached[2]
        baseline = self.hub.baseline[:n]
        recent = self.hub.recent_records(n)
        base = {
            "window": n,
            "n_reference": len(baseline),
            "n_current": len(recent),
            "total_seen": self.hub.total_seen,
            "prediction_psi_threshold": PREDICTION_PSI_THRESHOLD,
            "drift_share_threshold": self.settings.drift_share_threshold,
            "reference": "first records of the prediction log",
            "current": "latest records of the prediction log",
        }
        if len(baseline) < n or self.hub.total_seen < 2 * n:
            result = {
                **base,
                "status": "insufficient_data",
                "detail": f"need {2 * n} logged predictions (have {self.hub.total_seen})",
            }
        else:
            result = await asyncio.to_thread(self._drift_sync, baseline, recent, base)
        self._drift_cache[n] = (_now(), self.hub.total_seen, result)
        return result

    def _drift_sync(
        self,
        baseline: list[PredictionLogRecord],
        recent: list[PredictionLogRecord],
        base: dict[str, Any],
    ) -> dict[str, Any]:
        def frame(records: list[PredictionLogRecord]) -> pd.DataFrame:
            return pd.DataFrame(
                [{**r.features, "fraud_probability": r.fraud_probability} for r in records]
            )

        res = run_drift_check(
            frame(baseline),
            frame(recent),
            drift_share_threshold=self.settings.drift_share_threshold,
        ).to_dict()
        psi = {k: v for k, v in res["feature_psi"].items() if v is not None}
        top = sorted(psi.items(), key=lambda kv: kv[1], reverse=True)[:5]
        return {
            **base,
            "status": "drift" if res["should_retrain"] else "stable",
            "prediction_psi": res["prediction_psi"],
            "drift_share": res["drift_share"],
            "n_drifted": res["n_drifted"],
            "drifted_features": res["drifted_features"],
            "top_features": [
                {"feature": k, "label": FEATURE_LABELS.get(k, k), "psi": v} for k, v in top
            ],
            "should_retrain": res["should_retrain"],
            "reasons": res["reasons"],
        }


# =========================================================================== router
@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    state = LiveState(app)
    app.state.live = state
    await state.start()
    try:
        yield
    finally:
        await state.stop()


router = APIRouter(prefix="/live", tags=["live dashboard"], lifespan=_lifespan)


def _live(request: Request) -> LiveState:
    return request.app.state.live  # type: ignore[no-any-return]


@router.get("/", include_in_schema=False)
def page() -> FileResponse:
    """The Pipeline Control Room page (one self-contained HTML file, no CDN)."""
    if not PAGE_PATH.exists():
        raise HTTPException(
            status.HTTP_404_NOT_FOUND,
            detail=f"{PAGE_PATH.name} is not installed (package data missing from the build)",
        )
    return FileResponse(PAGE_PATH, media_type="text/html", headers={"Cache-Control": "no-cache"})


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, separators=(',', ':'), default=str)}\n\n"


@router.get("/stream")
async def stream(
    request: Request,
    max_events: int | None = Query(None, ge=1, description="close after N events (tests, curl)"),
) -> StreamingResponse:
    """SSE: `hello` (backfill: latest records + latest alerts), then `batch` events as
    predictions are logged, plus a
    `heartbeat` every 5 s so the page can tell "quiet" from "disconnected"."""
    live = _live(request)
    queue = live.hub.subscribe()

    async def events() -> AsyncGenerator[str, None]:
        sent = 0
        try:
            yield "retry: 3000\n\n"
            yield _sse(
                "hello",
                {
                    "records": live.hub.backfill(),
                    "alerts": live.hub.backfill_alerts(),
                    "mode": live.mode(),
                },
            )
            sent += 1
            while max_events is None or sent < max_events:
                if await request.is_disconnected():
                    break
                try:
                    payload = await asyncio.wait_for(queue.get(), HEARTBEAT_S)
                except TimeoutError:
                    yield _sse("heartbeat", {"t": _now(), "mode": live.mode()})
                else:
                    yield _sse("batch", payload)
                sent += 1
        finally:
            live.hub.unsubscribe(queue)

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/status")
async def component_status(request: Request) -> dict[str, Any]:
    """Health of every pipeline stage. Probes time out after 1 s; results cached for 2 s."""
    return await _live(request).status()


@router.get("/explain/{transaction_id}")
async def explain(
    transaction_id: str, request: Request, top_k: int = Query(8, ge=1, le=len(FEATURE_NAMES))
) -> dict[str, Any]:
    """Feature contributions (log-odds) for a recently logged prediction, recomputed from the
    logged feature vector with the currently loaded model."""
    live = _live(request)
    rec = live.hub.get(transaction_id)
    if rec is None:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND,
            detail=f"{transaction_id!r} is not among the last {RECENT_MAX} logged predictions",
        )
    model, meta = live.services.model.snapshot()
    frame = pd.DataFrame([FeatureComputer.to_vector(rec.features)], columns=FEATURE_NAMES)
    expl = await asyncio.to_thread(explain_frame, model, frame)
    body: dict[str, Any] = {
        "transaction_id": transaction_id,
        "fraud_probability": rec.fraud_probability,
        "is_fraud": rec.is_fraud,
        "logged_model_version": rec.model_version,
        "explained_with_model_version": meta.model_version,
        "threshold": float(meta.threshold),
        "truth": live.hub.labels.get(transaction_id),
    }
    if expl is None:
        return {
            **body,
            "method": None,
            "detail": f"no contribution method for model type {meta.model_type!r}",
            "contributions": [],
        }
    contrib = expl.contributions[0]
    order = np.argsort(-np.abs(contrib))[:top_k]
    return {
        **body,
        "method": expl.method,
        "units": "log-odds",
        "base_value": expl.base_value,
        "contributions": [
            _signal(FEATURE_NAMES[j], rec.features.get(FEATURE_NAMES[j], 0.0), contrib[j])
            for j in order
        ],
    }


@router.get("/drift")
async def drift(request: Request, n: int = Query(500, ge=50, le=BASELINE_MAX)) -> dict[str, Any]:
    """PSI (monitoring.drift) of the latest `n` logged predictions vs the first `n`."""
    return await _live(request).drift(n)


@router.post("/simulate")
async def simulate(body: SimulateRequest, request: Request) -> dict[str, Any]:
    """Start (or reconfigure) / stop the in-process traffic simulator, or inject one attack.

    ``{"action": "inject", "pattern": "card_testing"}`` launches that attack on a fresh
    victim now; the response carries it under ``attack`` and its progress (per-txn score,
    decision, latency) is reported in ``simulator.attacks`` of ``GET /live/summary``.
    """
    live = _live(request)
    if body.action in ("start", "inject") and not live.services.model.is_loaded:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail="no model loaded")
    attack: Attack | None = None
    if body.action == "start":
        await live.sim.start(body)
    elif body.action == "inject":
        assert body.pattern is not None  # enforced by SimulateRequest
        attack = await live.sim.inject(body.pattern)
    else:
        await live.sim.stop()
    out = live.sim.state(live.settings.review_cost_per_alert)
    if attack is not None:
        out["attack"] = attack.to_dict()
    return out


@router.get("/summary")
async def summary(request: Request) -> dict[str, Any]:
    """Scoreboard for the page: traffic from the Prometheus registry, ground truth from the
    simulator (stream traffic has no labels), stream activity from the log tail."""
    live = _live(request)
    traffic = live.sampler.summary()
    hub = live.hub
    return {
        "mode": live.mode(),
        "uptime_s": round(_now() - live.started_at, 1),
        "traffic": traffic,
        "simulator": live.sim.state(live.settings.review_cost_per_alert),
        "stream": {
            "active": hub.stream_active(),
            "rate": hub.stream_rate(),
            "records_seen": hub.stream_seen,
            "flagged_seen": hub.stream_flagged,
            "last_seen_s": None
            if hub.last_stream_at is None
            else round(_now() - hub.last_stream_at, 1),
        },
        "log": {
            "path": str(hub.path),
            "records_seen": hub.total_seen,
            "sse_clients": hub.n_subscribers,
        },
    }
