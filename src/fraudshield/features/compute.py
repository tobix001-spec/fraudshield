"""Feature computation shared by offline training and online serving.

Flow for every transaction (in timestamp order per user):
    state  = store.get(user_id)
    feats  = FeatureComputer.compute(txn, state)   # uses ONLY history before this txn
    state  = FeatureComputer.update(txn, state)
    store.put(user_id, state)
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import UTC, datetime
from enum import Enum
from typing import Any

from fraudshield.features.state import (
    MAX_TRACKED_DEVICES,
    MAX_TRACKED_MERCHANTS,
    RECENT_WINDOW_SECONDS,
    StateStore,
    UserState,
)
from fraudshield.schemas import TXN_TYPES

NO_HISTORY_GAP_SECONDS = 30 * 24 * 3600.0  # value for "never transacted before"

FEATURE_NAMES: list[str] = [
    "amount",
    "log_amount",
    "hour_of_day",
    "is_night",
    *[f"type_{t}" for t in TXN_TYPES],
    "user_total_txns",
    "user_avg_amount",
    "amount_to_avg_ratio",
    "seconds_since_last_txn",
    "user_txn_count_1h",
    "user_txn_count_24h",
    "user_amount_sum_1h",
    "user_amount_sum_24h",
    "is_new_merchant",
    "is_new_device",
    "user_n_devices",
    "is_foreign",
    "is_new_country",
]


def to_epoch(ts: Any) -> float:
    """Accepts datetime / pandas.Timestamp / ISO string / epoch number. Naive = UTC."""
    if isinstance(ts, (int, float)):
        return float(ts)
    if isinstance(ts, str):
        ts = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    if hasattr(ts, "to_pydatetime"):
        ts = ts.to_pydatetime()
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=UTC)
    return ts.timestamp()


def _get(txn: Any, key: str) -> Any:
    if isinstance(txn, Mapping):
        return txn[key]
    value = getattr(txn, key)
    return value.value if isinstance(value, Enum) else value  # Enum -> str


def _push_capped(items: list[str], value: str, cap: int) -> None:
    if value in items:
        items.remove(value)
    items.append(value)
    if len(items) > cap:
        del items[0]


class FeatureComputer:
    @staticmethod
    def compute(txn: Any, state: UserState) -> dict[str, float]:
        amount = float(_get(txn, "amount"))
        ts = to_epoch(_get(txn, "timestamp"))
        txn_type = str(_get(txn, "txn_type"))
        merchant = str(_get(txn, "merchant_id"))
        device = str(_get(txn, "device_id"))
        country = str(_get(txn, "country"))
        home = str(_get(txn, "home_country"))

        hour = int((ts % 86400) // 3600)  # UTC hour
        avg = state.sum_amount / state.n_txns if state.n_txns else 0.0

        c1h = c24h = 0
        s1h = s24h = 0.0
        for t, a in state.recent:
            dt = ts - t
            if 0 <= dt <= RECENT_WINDOW_SECONDS:
                c24h += 1
                s24h += a
                if dt <= 3600:
                    c1h += 1
                    s1h += a

        feats: dict[str, float] = {
            "amount": amount,
            "log_amount": math.log1p(amount),
            "hour_of_day": float(hour),
            "is_night": float(hour < 6),
            **{f"type_{t}": float(txn_type == t) for t in TXN_TYPES},
            "user_total_txns": float(state.n_txns),
            "user_avg_amount": avg,
            "amount_to_avg_ratio": amount / avg if avg > 0 else 1.0,
            "seconds_since_last_txn": (
                max(ts - state.last_ts, 0.0)
                if state.last_ts is not None
                else NO_HISTORY_GAP_SECONDS
            ),
            "user_txn_count_1h": float(c1h),
            "user_txn_count_24h": float(c24h),
            "user_amount_sum_1h": s1h,
            "user_amount_sum_24h": s24h,
            "is_new_merchant": float(merchant not in state.merchants),
            "is_new_device": float(device not in state.devices),
            "user_n_devices": float(len(state.devices)),
            "is_foreign": float(country != home),
            "is_new_country": float(country not in state.countries),
        }
        return feats

    @staticmethod
    def update(txn: Any, state: UserState) -> UserState:
        amount = float(_get(txn, "amount"))
        ts = to_epoch(_get(txn, "timestamp"))
        state.n_txns += 1
        state.sum_amount += amount
        state.last_ts = ts if state.last_ts is None else max(state.last_ts, ts)
        state.recent.append([ts, amount])
        cutoff = state.last_ts - RECENT_WINDOW_SECONDS
        state.recent = [p for p in state.recent if p[0] >= cutoff]
        _push_capped(state.merchants, str(_get(txn, "merchant_id")), MAX_TRACKED_MERCHANTS)
        _push_capped(state.devices, str(_get(txn, "device_id")), MAX_TRACKED_DEVICES)
        _push_capped(state.countries, str(_get(txn, "country")), MAX_TRACKED_DEVICES)
        return state

    @classmethod
    def compute_and_update(cls, txn: Any, store: StateStore) -> dict[str, float]:
        user_id = str(_get(txn, "user_id"))
        state = store.get(user_id)
        feats = cls.compute(txn, state)
        store.put(user_id, cls.update(txn, state))
        return feats

    @staticmethod
    def to_vector(feats: Mapping[str, float]) -> list[float]:
        return [feats[name] for name in FEATURE_NAMES]
