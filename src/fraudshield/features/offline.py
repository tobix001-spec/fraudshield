"""Build the training feature table by replaying history through the online feature code."""

from __future__ import annotations

import pandas as pd

from fraudshield.features.compute import FEATURE_NAMES, FeatureComputer
from fraudshield.features.state import InMemoryStateStore
from fraudshield.schemas import LABEL_COLUMN, RAW_COLUMNS


def build_offline_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a DataFrame: transaction_id, timestamp, user_id, FEATURE_NAMES..., [is_fraud].

    Transactions are replayed in timestamp order so each row only sees past data
    (no look-ahead leakage). Output order = chronological.
    """
    missing = set(RAW_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")

    ordered = df.sort_values(["timestamp", "transaction_id"], kind="stable").reset_index(drop=True)
    ts = pd.to_datetime(ordered["timestamp"], utc=True)
    epoch = (ts - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()

    store = InMemoryStateStore()
    rows: list[list[float]] = []
    records = ordered[
        ["user_id", "merchant_id", "amount", "txn_type", "device_id", "country", "home_country"]
    ].to_dict("records")
    for rec, e in zip(records, epoch.to_numpy(), strict=True):
        rec["timestamp"] = float(e)
        feats = FeatureComputer.compute_and_update(rec, store)
        rows.append(FeatureComputer.to_vector(feats))

    out = pd.DataFrame(rows, columns=FEATURE_NAMES)
    out.insert(0, "user_id", ordered["user_id"].to_numpy())
    out.insert(0, "timestamp", ts.to_numpy())
    out.insert(0, "transaction_id", ordered["transaction_id"].to_numpy())
    if LABEL_COLUMN in ordered.columns:
        out[LABEL_COLUMN] = ordered[LABEL_COLUMN].astype(int).to_numpy()
    return out
