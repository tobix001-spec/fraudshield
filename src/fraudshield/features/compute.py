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
    # v2: "how unusual is this for THIS user / merchant" (stealth-fraud work, see
    # docs/ML_QUALITY_REPORT.md). All computed from data strictly before the txn.
    "amount_log_zscore",
    "amount_to_max_ratio",
    "merchant_txn_share",
    "txn_type_share",
    "merchant_global_share",
]

# The 22 features of the v1 model; kept so A/B experiments can train on the old set.
FEATURE_NAMES_V1: list[str] = FEATURE_NAMES[: FEATURE_NAMES.index("amount_log_zscore")]

ZSCORE_MIN_STD = 0.1  # floor on the user's log-amount std (users with near-constant amounts)
ZSCORE_CLIP = 20.0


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


def _push_capped(items: list[str], value: str, cap: int) -> str | None:
    """Move/append `value` to the end; return the evicted oldest item, if any."""
    if value in items:
        items.remove(value)
    items.append(value)
    if len(items) > cap:
        return items.pop(0)
    return None


def _amount_log_zscore(amount: float, state: UserState) -> float:
    if state.n_log_amt < 2:
        return 0.0
    std = math.sqrt(state.log_amt_m2 / (state.n_log_amt - 1))
    z = (math.log1p(amount) - state.log_amt_mean) / max(std, ZSCORE_MIN_STD)
    return max(-ZSCORE_CLIP, min(ZSCORE_CLIP, z))


class FeatureComputer:
    @staticmethod
    def compute(
        txn: Any, state: UserState, merchant_stats: tuple[int, int] = (0, 0)
    ) -> dict[str, float]:
        """Features for `txn` from the user's past `state`.

        `merchant_stats` = (txns at this merchant, txns overall) across ALL users before this
        txn, as returned by the store's `incr_merchant` (see `compute_and_update`).
        """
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
            "amount_log_zscore": _amount_log_zscore(amount, state),
            "amount_to_max_ratio": amount / state.max_amount if state.max_amount > 0 else 1.0,
            "merchant_txn_share": (
                state.merchant_counts.get(merchant, 0) / state.n_txns if state.n_txns else 0.0
            ),
            "txn_type_share": (
                state.type_counts.get(txn_type, 0) / n_typed
                if (n_typed := sum(state.type_counts.values()))
                else 0.0
            ),
            "merchant_global_share": (
                merchant_stats[0] / merchant_stats[1] if merchant_stats[1] else 0.0
            ),
        }
        return feats

    @staticmethod
    def update(txn: Any, state: UserState) -> UserState:
        amount = float(_get(txn, "amount"))
        ts = to_epoch(_get(txn, "timestamp"))
        state.n_txns += 1
        state.sum_amount += amount
        # Welford update of the log-amount mean / M2.
        x = math.log1p(amount)
        state.n_log_amt += 1
        delta = x - state.log_amt_mean
        state.log_amt_mean += delta / state.n_log_amt
        state.log_amt_m2 += delta * (x - state.log_amt_mean)
        state.max_amount = max(state.max_amount, amount)
        txn_type = str(_get(txn, "txn_type"))
        state.type_counts[txn_type] = state.type_counts.get(txn_type, 0) + 1
        merchant = str(_get(txn, "merchant_id"))
        evicted = _push_capped(state.merchants, merchant, MAX_TRACKED_MERCHANTS)
        state.merchant_counts[merchant] = state.merchant_counts.get(merchant, 0) + 1
        if evicted is not None:
            state.merchant_counts.pop(evicted, None)
        state.last_ts = ts if state.last_ts is None else max(state.last_ts, ts)
        state.recent.append([ts, amount])
        cutoff = state.last_ts - RECENT_WINDOW_SECONDS
        state.recent = [p for p in state.recent if p[0] >= cutoff]
        _push_capped(state.devices, str(_get(txn, "device_id")), MAX_TRACKED_DEVICES)
        _push_capped(state.countries, str(_get(txn, "country")), MAX_TRACKED_DEVICES)
        return state

    @classmethod
    def compute_and_update(cls, txn: Any, store: StateStore) -> dict[str, float]:
        user_id = str(_get(txn, "user_id"))
        state = store.get(user_id)
        # Optional store capability (both built-in stores have it); third-party stores
        # without it get merchant_global_share = 0.
        incr_merchant = getattr(store, "incr_merchant", None)
        stats = incr_merchant(str(_get(txn, "merchant_id"))) if callable(incr_merchant) else (0, 0)
        feats = cls.compute(txn, state, stats)
        store.put(user_id, cls.update(txn, state))
        return feats

    @staticmethod
    def to_vector(feats: Mapping[str, float]) -> list[float]:
        return [feats[name] for name in FEATURE_NAMES]
