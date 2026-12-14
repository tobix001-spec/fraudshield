"""Lightweight data-quality gate run before feature building / training."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from fraudshield.schemas import LABEL_COLUMN, RAW_COLUMNS, TXN_TYPES


@dataclass
class ValidationReport:
    n_rows: int
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def validate_transactions(
    df: pd.DataFrame,
    require_label: bool = True,
    min_rows: int = 100,
    fraud_rate_bounds: tuple[float, float] = (0.0001, 0.2),
) -> ValidationReport:
    rep = ValidationReport(n_rows=len(df))
    needed = RAW_COLUMNS + ([LABEL_COLUMN] if require_label else [])
    missing = [c for c in needed if c not in df.columns]
    if missing:
        rep.errors.append(f"missing columns: {missing}")
        return rep

    if len(df) < min_rows:
        rep.errors.append(f"too few rows: {len(df)} < {min_rows}")
    nulls = df[needed].isna().sum()
    if nulls.any():
        rep.errors.append(f"null values: {nulls[nulls > 0].to_dict()}")
    if df["transaction_id"].duplicated().any():
        rep.errors.append(
            f"duplicate transaction_id: {int(df['transaction_id'].duplicated().sum())}"
        )
    if (df["amount"] <= 0).any():
        rep.errors.append(f"non-positive amounts: {int((df['amount'] <= 0).sum())}")
    bad_types = set(df["txn_type"].unique()) - set(TXN_TYPES)
    if bad_types:
        rep.errors.append(f"unknown txn_type values: {sorted(bad_types)}")
    if require_label:
        labels = set(df[LABEL_COLUMN].unique())
        if not labels <= {0, 1}:
            rep.errors.append(f"label must be 0/1, got {sorted(labels)}")
        rate = float(df[LABEL_COLUMN].mean())
        lo, hi = fraud_rate_bounds
        if not lo <= rate <= hi:
            rep.warnings.append(f"fraud rate {rate:.4%} outside expected [{lo:.2%}, {hi:.2%}]")
    if df["amount"].quantile(0.999) > 1e7:
        rep.warnings.append("extreme amounts present (p99.9 > 1e7)")
    return rep
