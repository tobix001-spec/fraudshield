"""Dataset loaders. Every loader returns RAW_COLUMNS + `is_fraud`, sorted by timestamp."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from fraudshield.data.generator import generate_transactions
from fraudshield.schemas import LABEL_COLUMN, RAW_COLUMNS


def load_paysim(csv_path: str | Path, start: str = "2026-01-01", seed: int = 0) -> pd.DataFrame:
    """Adapt the Kaggle PaySim CSV (ealaxi/paysim1) to the FraudShield schema.

    PaySim has no device/country info, so those are filled with per-user constants
    (device/geo features will be uninformative; velocity & amount features still apply).
    `step` is hours since start; we add random minutes within the hour.
    """
    raw = pd.read_csv(csv_path)
    rng = np.random.default_rng(seed)
    start_ts = pd.Timestamp(start, tz="UTC")
    df = pd.DataFrame(
        {
            "user_id": raw["nameOrig"],
            "merchant_id": raw["nameDest"],
            "amount": raw["amount"].clip(lower=0.01),
            "timestamp": start_ts
            + pd.to_timedelta(raw["step"] * 3600 + rng.integers(0, 3600, len(raw)), unit="s"),
            "txn_type": raw["type"],
            "device_id": "d_" + raw["nameOrig"],
            "country": "US",
            "home_country": "US",
            LABEL_COLUMN: raw["isFraud"].astype(int),
        }
    ).sort_values("timestamp", kind="stable")
    df.insert(0, "transaction_id", [f"ps_{i:09d}" for i in range(len(df))])
    return df.reset_index(drop=True)


def load_dataset(name: str = "synthetic", path: str | Path | None = None, **kwargs) -> pd.DataFrame:
    """name: 'synthetic' (kwargs -> generate_transactions), 'paysim' (path=csv),
    or 'parquet' (path to a file already in FraudShield schema)."""
    if name == "synthetic":
        df = generate_transactions(**kwargs)
    elif name == "paysim":
        if path is None:
            raise ValueError("paysim loader needs path=<PS_*.csv>")
        df = load_paysim(path, **kwargs)
    elif name == "parquet":
        if path is None:
            raise ValueError("parquet loader needs path")
        df = pd.read_parquet(path)
    else:
        raise ValueError(f"unknown dataset: {name}")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df[[*RAW_COLUMNS, LABEL_COLUMN, *[c for c in df.columns if c == "fraud_pattern"]]]
