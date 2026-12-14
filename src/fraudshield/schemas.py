"""Shared data contracts. Used by data generation, features, serving and streaming."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, Field


class TxnType(StrEnum):
    PAYMENT = "PAYMENT"
    TRANSFER = "TRANSFER"
    CASH_OUT = "CASH_OUT"
    DEBIT = "DEBIT"
    CASH_IN = "CASH_IN"


TXN_TYPES: list[str] = [t.value for t in TxnType]

# Column order of a raw transaction DataFrame (plus optional `is_fraud` label).
RAW_COLUMNS: list[str] = [
    "transaction_id",
    "user_id",
    "merchant_id",
    "amount",
    "timestamp",
    "txn_type",
    "device_id",
    "country",
    "home_country",
]
LABEL_COLUMN = "is_fraud"


class Transaction(BaseModel):
    transaction_id: str
    user_id: str
    merchant_id: str
    amount: float = Field(gt=0)
    timestamp: datetime
    txn_type: TxnType
    device_id: str
    country: str = Field(min_length=2, max_length=3)
    home_country: str = Field(min_length=2, max_length=3)

    model_config = {
        "json_schema_extra": {
            "example": {
                "transaction_id": "t_000001",
                "user_id": "u_00042",
                "merchant_id": "m_0193",
                "amount": 129.99,
                "timestamp": "2026-01-15T14:32:00Z",
                "txn_type": "PAYMENT",
                "device_id": "d_00042_0",
                "country": "US",
                "home_country": "US",
            }
        }
    }


class PredictionResponse(BaseModel):
    transaction_id: str
    fraud_probability: float = Field(ge=0, le=1)
    is_fraud: bool
    threshold: float
    model_version: str
    latency_ms: float


class PredictionLogRecord(BaseModel):
    """One line of the JSONL prediction log written by serving, read by monitoring."""

    transaction_id: str
    user_id: str
    txn_timestamp: datetime
    scored_at: datetime
    fraud_probability: float
    is_fraud: bool
    model_version: str
    features: dict[str, float]
