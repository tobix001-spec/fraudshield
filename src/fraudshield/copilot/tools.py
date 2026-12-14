"""Deterministic investigation tools over real data.

Every provider (offline rules, Claude, local LLM) uses the same five tools:

    get_transaction      the logged prediction: score, threshold, decision, feature values
    get_user_history     the account's earlier scored transactions (prediction log)
    explain_prediction   TreeSHAP / linear per-feature contributions (serving.live.explain_frame)
    find_similar_cases   k nearest labelled simulator cases in (scaled) feature space
    search_policies      BM25 retrieval over the knowledge base

`ToolBox` runs one investigation: it dispatches calls, records them, and collects every number
a tool returned as a *fact*. The guardrail later checks each evidence item against those facts,
so a report can only cite features and values the tools really produced.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd

from fraudshield.copilot.rag import KnowledgeBase
from fraudshield.copilot.schemas import ToolCallRecord
from fraudshield.features import FEATURE_NAMES, FeatureComputer
from fraudshield.schemas import PredictionLogRecord

TXN_TYPE_FEATURES = [f for f in FEATURE_NAMES if f.startswith("type_")]
HISTORY_MAX = 30
SIMILAR_MAX_K = 25
POLICY_MAX_K = 5
POLICY_TEXT_CHARS = 900
LEGIT_LIBRARY_SIZE = 4000
LOG_SCALED = {
    "amount",
    "user_total_txns",
    "user_avg_amount",
    "amount_to_avg_ratio",
    "seconds_since_last_txn",
    "user_txn_count_1h",
    "user_txn_count_24h",
    "user_amount_sum_1h",
    "user_amount_sum_24h",
    "user_n_devices",
}

ModelGetter = Callable[[], tuple[Any, Any]]  # -> (model, ModelMetadata)


def _r(x: float) -> float:
    return round(float(x), 4)


def txn_type(features: dict[str, float]) -> str:
    return next((t.removeprefix("type_") for t in TXN_TYPE_FEATURES if features.get(t)), "UNKNOWN")


# =========================================================================== case stores
class CaseStore(Protocol):
    def get(self, transaction_id: str) -> PredictionLogRecord | None: ...

    def history(self, record: PredictionLogRecord, limit: int) -> list[PredictionLogRecord]: ...


class InMemoryCaseStore:
    """Records held in memory (evals, tests)."""

    def __init__(self, records: Iterable[PredictionLogRecord]) -> None:
        self._records: dict[str, PredictionLogRecord] = {}
        self._by_user: dict[str, list[PredictionLogRecord]] = {}
        for rec in records:
            self.add(rec)

    def add(self, rec: PredictionLogRecord) -> None:
        self._records[rec.transaction_id] = rec
        self._by_user.setdefault(rec.user_id, []).append(rec)

    def get(self, transaction_id: str) -> PredictionLogRecord | None:
        return self._records.get(transaction_id)

    def history(self, record: PredictionLogRecord, limit: int) -> list[PredictionLogRecord]:
        return _prior(self._by_user.get(record.user_id, []), record, limit)


def _prior(
    candidates: Iterable[PredictionLogRecord], record: PredictionLogRecord, limit: int
) -> list[PredictionLogRecord]:
    prior = [
        r
        for r in candidates
        if r.transaction_id != record.transaction_id and r.txn_timestamp <= record.txn_timestamp
    ]
    prior.sort(key=lambda r: (r.txn_timestamp, r.transaction_id))
    return prior[-limit:] if limit > 0 else []


class PredictionLogCaseStore:
    """Cases from the serving prediction log.

    Uses the dashboard's in-memory log hub (``serving.live.LogHub``: the most recent records,
    already parsed) when it is available, and falls back to scanning the JSONL file for older
    transactions. The file scan streams line by line and never loads the whole log.
    """

    def __init__(self, log_path: Path, hub_getter: Callable[[], Any] | None = None) -> None:
        self.log_path = Path(log_path)
        self._hub_getter = hub_getter or (lambda: None)

    def _hub(self) -> Any:
        try:
            return self._hub_getter()
        except Exception:
            return None

    def _scan(self, keep: Callable[[PredictionLogRecord], bool]) -> list[PredictionLogRecord]:
        if not self.log_path.exists():
            return []
        out: list[PredictionLogRecord] = []
        with self.log_path.open("rb") as fh:
            for raw in fh:
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    rec = PredictionLogRecord.model_validate_json(raw)
                except ValueError:
                    continue
                if keep(rec):
                    out.append(rec)
        return out

    def get(self, transaction_id: str) -> PredictionLogRecord | None:
        hub = self._hub()
        if hub is not None:
            rec = hub.get(transaction_id)
            if rec is not None:
                return rec  # type: ignore[no-any-return]
        found = self._scan(lambda r: r.transaction_id == transaction_id)
        return found[-1] if found else None

    def history(self, record: PredictionLogRecord, limit: int) -> list[PredictionLogRecord]:
        hub = self._hub()
        if hub is not None:
            recent = [r for r in hub.recent_records(10**9) if r.user_id == record.user_id]
            prior = _prior(recent, record, limit)
            if len(prior) >= limit:
                return prior
        return _prior(self._scan(lambda r: r.user_id == record.user_id), record, limit)


# =========================================================================== similar cases
def _scale(values: np.ndarray) -> np.ndarray:
    out = values.astype(float).copy()
    for j, name in enumerate(FEATURE_NAMES):
        if name in LOG_SCALED:
            out[:, j] = np.log1p(np.clip(out[:, j], 0.0, None))
    return out


class SimilarCaseIndex:
    """k-NN over a labelled case library generated by the project's simulator.

    The library holds every fraud transaction of a simulated population plus a fixed-size
    random sample of its legitimate transactions (so neighbours are not 99.8% legit). Features
    are log-scaled where heavy-tailed, then standardised. Built lazily, once per process.
    """

    def __init__(self, frame: pd.DataFrame) -> None:
        from sklearn.neighbors import NearestNeighbors

        self.frame = frame.reset_index(drop=True)
        x = _scale(self.frame[FEATURE_NAMES].to_numpy())
        self._mean = x.mean(axis=0)
        std = x.std(axis=0)
        self._std = np.where(std > 1e-9, std, 1.0)
        self._nn = NearestNeighbors().fit((x - self._mean) / self._std)

    @classmethod
    def from_simulator(cls, n_users: int, days: int, seed: int) -> SimilarCaseIndex:
        from fraudshield.data import generate_transactions
        from fraudshield.features import build_offline_features

        raw = generate_transactions(n_users=n_users, days=days, seed=seed, victim_rate=0.25)
        feats = build_offline_features(raw)
        feats = feats.merge(raw[["transaction_id", "fraud_pattern"]], on="transaction_id")
        fraud = feats[feats["is_fraud"] == 1]
        legit = feats[feats["is_fraud"] == 0]
        legit = legit.sample(n=min(LEGIT_LIBRARY_SIZE, len(legit)), random_state=seed)
        library = pd.concat([fraud, legit]).sort_values("transaction_id", kind="stable")
        return cls(library)

    def composition(self) -> dict[str, int]:
        counts = self.frame["fraud_pattern"].value_counts()
        return {str(k): int(v) for k, v in counts.items()}

    def query(self, features: dict[str, float], k: int) -> list[dict[str, Any]]:
        vec = _scale(np.asarray([FeatureComputer.to_vector(features)], dtype=float))
        dist, idx = self._nn.kneighbors((vec - self._mean) / self._std, n_neighbors=k)
        out = []
        for d, i in zip(dist[0], idx[0], strict=True):
            row = self.frame.iloc[int(i)]
            f = {n: float(row[n]) for n in FEATURE_NAMES}
            out.append(
                {
                    "case_id": str(row["transaction_id"]),
                    "label": "fraud" if int(row["is_fraud"]) else "legit",
                    "pattern": str(row["fraud_pattern"]),
                    "distance": _r(d),
                    "amount": _r(f["amount"]),
                    "amount_to_avg_ratio": _r(f["amount_to_avg_ratio"]),
                    "type": txn_type(f),
                    "is_new_device": f["is_new_device"],
                    "is_new_merchant": f["is_new_merchant"],
                    "is_foreign": f["is_foreign"],
                }
            )
        return out


# =========================================================================== resources
@dataclass
class CopilotResources:
    """Shared, long-lived inputs of every investigation."""

    store: CaseStore
    model_getter: ModelGetter
    knowledge: KnowledgeBase
    similar_factory: Callable[[], SimilarCaseIndex]
    _similar: SimilarCaseIndex | None = field(default=None, init=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    @property
    def similar(self) -> SimilarCaseIndex:
        with self._lock:
            if self._similar is None:
                self._similar = self.similar_factory()
            return self._similar


# =========================================================================== tool specs
def _schema(properties: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


_TXN_ID = {"type": "string", "description": "transaction id, e.g. t_000123"}

TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "get_transaction",
        "description": (
            "The logged prediction for one transaction: fraud_probability, the model threshold, "
            "whether it was flagged, the model version and all 22 feature values the model saw."
        ),
        "input_schema": _schema({"transaction_id": _TXN_ID}),
    },
    {
        "name": "get_user_history",
        "description": (
            "The account's earlier scored transactions (oldest first, at most 30) with amount, "
            "type, novelty flags and score, plus summary statistics (history_count, "
            "history_avg_amount, history_max_amount, history_flagged_count)."
        ),
        "input_schema": _schema(
            {"transaction_id": _TXN_ID, "limit": {"type": "integer", "description": "1-30"}}
        ),
    },
    {
        "name": "explain_prediction",
        "description": (
            "Per-feature contributions to the fraud score in log-odds (TreeSHAP for tree "
            "models). Positive pushes towards fraud. Returns feature, value and contribution."
        ),
        "input_schema": _schema(
            {"transaction_id": _TXN_ID, "top_k": {"type": "integer", "description": "1-22"}}
        ),
    },
    {
        "name": "find_similar_cases",
        "description": (
            "The k nearest labelled cases (simulated data with known fraud patterns) in feature "
            "space, with similar_fraud_share (share of neighbours that are fraud) and counts "
            "per pattern."
        ),
        "input_schema": _schema(
            {"transaction_id": _TXN_ID, "k": {"type": "integer", "description": "1-25"}}
        ),
    },
    {
        "name": "search_policies",
        "description": (
            "Search the fraud-ops knowledge base (review SOP, escalation policy, fraud pattern "
            "playbooks, customer contact policy). Returns sections with their citation ids."
        ),
        "input_schema": _schema(
            {"query": {"type": "string"}, "top_k": {"type": "integer", "description": "1-5"}}
        ),
    },
]


class ToolError(ValueError):
    """A tool could not answer (bad arguments, unknown transaction, no model)."""


def _clamp(value: Any, lo: int, hi: int, default: int) -> int:
    try:
        n = int(value)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, n))


# =========================================================================== toolbox
class ToolBox:
    """Runs the tools for one investigation and records calls + facts."""

    def __init__(self, resources: CopilotResources) -> None:
        self.res = resources
        self.calls: list[ToolCallRecord] = []
        # facts[tool][name] -> every value that tool returned under that name
        self.facts: dict[str, dict[str, list[float]]] = {}
        self.retrieved_policy_ids: set[str] = set()

    # ------------------------------------------------------------------ dispatch
    def call(self, name: str, arguments: dict[str, Any] | None) -> dict[str, Any]:
        """Run a tool. Errors come back as ``{"error": ...}`` (and are recorded)."""
        args = dict(arguments or {})
        t0 = time.perf_counter()
        handler = getattr(self, f"_tool_{name}", None)
        error: str | None = None
        try:
            if handler is None:
                raise ToolError(f"unknown tool {name!r}")
            result: dict[str, Any] = handler(**args)
        except TypeError as exc:
            result, error = {"error": f"bad arguments for {name}: {exc}"}, str(exc)
        except ToolError as exc:
            result, error = {"error": str(exc)}, str(exc)
        else:
            self._collect(name, result)
        self.calls.append(
            ToolCallRecord(
                tool=name,
                arguments=args,
                ok=error is None,
                error=error,
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        )
        return result

    def call_json(self, name: str, arguments: dict[str, Any] | None) -> tuple[str, bool]:
        """`call` serialised for an LLM tool_result: (json text, is_error)."""
        result = self.call(name, arguments)
        return json.dumps(result, separators=(",", ":"), default=str), "error" in result

    @property
    def tools_used(self) -> set[str]:
        return {c.tool for c in self.calls if c.ok}

    def _collect(self, tool: str, obj: Any, parent: str | None = None) -> None:
        """Record every field name the tool returned, with its numeric values.

        Nested numeric values are also recorded under their parent key (so ``pattern_counts``
        holds the counts), and rows shaped ``{"feature": f, "value": v, "contribution": c}``
        record ``f`` -> [v, c] (explain_prediction).
        """
        facts = self.facts.setdefault(tool, {})

        def add(name: str, value: Any) -> None:
            values = facts.setdefault(name, [])
            if isinstance(value, (bool, int, float)) and not isinstance(value, str):
                values.append(_r(float(value)))

        if isinstance(obj, dict):
            feature = obj.get("feature")
            if isinstance(feature, str):
                for key in ("value", "contribution"):
                    if key in obj:
                        add(feature, obj[key])
            for key, value in obj.items():
                if key == "error":
                    continue
                add(key, value)
                if parent is not None:
                    add(parent, value)
                if isinstance(value, (dict, list)):
                    self._collect(tool, value, key if isinstance(value, dict) else None)
        elif isinstance(obj, list):
            for item in obj:
                self._collect(tool, item, parent)

    def _record(self, transaction_id: str) -> PredictionLogRecord:
        rec = self.res.store.get(str(transaction_id))
        if rec is None:
            raise ToolError(f"transaction {transaction_id!r} not found in the prediction log")
        return rec

    def _model(self) -> tuple[Any, Any]:
        try:
            return self.res.model_getter()
        except Exception as exc:
            raise ToolError(f"no scoring model available: {exc}") from exc

    # ------------------------------------------------------------------ tools
    def _tool_get_transaction(self, transaction_id: str) -> dict[str, Any]:
        rec = self._record(transaction_id)
        _, meta = self._model()
        threshold = float(meta.threshold)
        feats = {k: _r(v) for k, v in rec.features.items()}
        return {
            "transaction_id": rec.transaction_id,
            "user_id": rec.user_id,
            "txn_timestamp": rec.txn_timestamp.isoformat(),
            "txn_type": txn_type(rec.features),
            "fraud_probability": _r(rec.fraud_probability),
            "threshold": _r(threshold),
            "flagged": rec.is_fraud,
            "model_version": rec.model_version,
            "features": feats,
        }

    def _tool_get_user_history(self, transaction_id: str, limit: int = 10) -> dict[str, Any]:
        rec = self._record(transaction_id)
        prior = self.res.store.history(rec, _clamp(limit, 1, HISTORY_MAX, 10))
        items = []
        for r in prior:
            f = r.features
            items.append(
                {
                    "transaction_id": r.transaction_id,
                    "txn_timestamp": r.txn_timestamp.isoformat(),
                    "amount": _r(f.get("amount", 0.0)),
                    "type": txn_type(f),
                    "is_new_device": f.get("is_new_device", 0.0),
                    "is_new_merchant": f.get("is_new_merchant", 0.0),
                    "is_foreign": f.get("is_foreign", 0.0),
                    "fraud_probability": _r(r.fraud_probability),
                    "flagged": r.is_fraud,
                }
            )
        amounts = [_r(r.features.get("amount", 0.0)) for r in prior]
        summary: dict[str, float] = {
            "history_count": float(len(prior)),
            "history_avg_amount": _r(sum(amounts) / len(amounts)) if amounts else 0.0,
            "history_max_amount": max(amounts) if amounts else 0.0,
            "history_flagged_count": float(sum(1 for r in prior if r.is_fraud)),
        }
        if items:
            span = (rec.txn_timestamp - prior[0].txn_timestamp).total_seconds() / 3600.0
            summary["history_span_hours"] = _r(span)
        return {
            "transaction_id": rec.transaction_id,
            "user_id": rec.user_id,
            **summary,
            "note": "only transactions present in the prediction log are listed",
            "transactions": items,
        }

    def _tool_explain_prediction(self, transaction_id: str, top_k: int = 8) -> dict[str, Any]:
        from fraudshield.serving.live import FEATURE_LABELS, explain_frame

        rec = self._record(transaction_id)
        model, meta = self._model()
        frame = pd.DataFrame([FeatureComputer.to_vector(rec.features)], columns=FEATURE_NAMES)
        expl = explain_frame(model, frame)
        if expl is None:
            raise ToolError(f"no contribution method for model type {meta.model_type!r}")
        contrib = expl.contributions[0]
        order = np.argsort(-np.abs(contrib))[: _clamp(top_k, 1, len(FEATURE_NAMES), 8)]
        rows = []
        for j in order:
            name = FEATURE_NAMES[int(j)]
            value = float(rec.features.get(name, 0.0))
            rows.append(
                {
                    "feature": name,
                    "label": FEATURE_LABELS.get(name, name),
                    "value": _r(value),
                    "contribution": _r(contrib[j]),
                }
            )
        return {
            "transaction_id": rec.transaction_id,
            "method": expl.method,
            "units": "log-odds",
            "base_value": _r(expl.base_value),
            "model_version": meta.model_version,
            "contributions": rows,
        }

    def _tool_find_similar_cases(self, transaction_id: str, k: int = 10) -> dict[str, Any]:
        rec = self._record(transaction_id)
        neighbours = self.res.similar.query(rec.features, _clamp(k, 1, SIMILAR_MAX_K, 10))
        n_fraud = sum(1 for n in neighbours if n["label"] == "fraud")
        share = n_fraud / len(neighbours)
        patterns: dict[str, int] = {}
        for n in neighbours:
            patterns[n["pattern"]] = patterns.get(n["pattern"], 0) + 1
        return {
            "transaction_id": rec.transaction_id,
            "k": len(neighbours),
            "similar_fraud_share": _r(share),
            "similar_fraud_count": n_fraud,
            "pattern_counts": patterns,
            "library": "simulated labelled cases (synthetic data, known patterns)",
            "neighbours": neighbours,
        }

    def _tool_search_policies(self, query: str, top_k: int = 3) -> dict[str, Any]:
        if not str(query).strip():
            raise ToolError("query must not be empty")
        hits = self.res.knowledge.search(str(query), _clamp(top_k, 1, POLICY_MAX_K, 3))
        self.retrieved_policy_ids.update(c.id for c, _ in hits)
        return {
            "query": query,
            "results": [c.to_dict(score, POLICY_TEXT_CHARS) for c, score in hits],
        }
