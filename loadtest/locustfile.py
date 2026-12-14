"""Locust load test for the FraudShield scoring API.

Transactions are pre-generated once per Locust process with the project's synthetic
generator (realistic users, merchants, devices, amounts). Each request reuses a profile but
gets a fresh ``transaction_id`` and the current UTC timestamp, so the online feature store
sees a plausible, monotonically increasing stream.

Headless run (see loadtest/README.md):
    locust -f loadtest/locustfile.py --headless -u 100 -r 20 -t 2m \
        --host http://localhost:8000 --csv reports/loadtest

Env knobs:
    LOADTEST_N_USERS      synthetic users to sample profiles from   (default 500)
    LOADTEST_DAYS         days of synthetic history to generate      (default 3)
    LOADTEST_BATCH_SIZE   transactions per /predict/batch request    (default 50)
    LOADTEST_BATCH_FORMAT "object" -> {"transactions": [...]}, "list" -> [...]  (default list;
                          auto-falls back to "list" if the API answers 422)
"""

from __future__ import annotations

import os
import random
import uuid
from datetime import UTC, datetime
from typing import Any

from locust import HttpUser, between, events, task

from fraudshield.data import generate_transactions
from fraudshield.schemas import RAW_COLUMNS

N_USERS = int(os.getenv("LOADTEST_N_USERS", "500"))
DAYS = int(os.getenv("LOADTEST_DAYS", "3"))
BATCH_SIZE = int(os.getenv("LOADTEST_BATCH_SIZE", "50"))
_batch_format = os.getenv("LOADTEST_BATCH_FORMAT", "list")  # API takes a bare JSON list

TEMPLATES: list[dict[str, Any]] = []


@events.init.add_listener
def _pregenerate(environment: Any, **_: Any) -> None:
    """Generate transaction templates once, before any user spawns."""
    df = generate_transactions(n_users=N_USERS, days=DAYS, seed=1234)
    cols = [c for c in RAW_COLUMNS if c not in ("transaction_id", "timestamp")]
    TEMPLATES.extend(df[cols].to_dict(orient="records"))
    print(f"[loadtest] pre-generated {len(TEMPLATES):,} transaction templates")


def make_txn() -> dict[str, Any]:
    """A realistic transaction with a fresh id and the current timestamp."""
    txn = dict(random.choice(TEMPLATES))
    txn["amount"] = float(txn["amount"])
    txn["transaction_id"] = f"lt_{uuid.uuid4().hex}"
    txn["timestamp"] = datetime.now(UTC).isoformat()
    return txn


class FraudShieldUser(HttpUser):
    wait_time = between(0.01, 0.1)

    @task(10)
    def predict(self) -> None:
        with self.client.post(
            "/predict", json=make_txn(), name="POST /predict", catch_response=True
        ) as resp:
            if resp.status_code != 200:
                resp.failure(f"HTTP {resp.status_code}: {resp.text[:200]}")
            elif "fraud_probability" not in resp.json():
                resp.failure("response missing fraud_probability")
            else:
                resp.success()

    @task(1)
    def predict_batch(self) -> None:
        global _batch_format
        txns = [make_txn() for _ in range(BATCH_SIZE)]
        payload: Any = {"transactions": txns} if _batch_format == "object" else txns
        with self.client.post(
            "/predict/batch",
            json=payload,
            name=f"POST /predict/batch [{BATCH_SIZE}]",
            catch_response=True,
        ) as resp:
            if resp.status_code == 422 and _batch_format == "object":
                _batch_format = "list"  # API expects a bare JSON list; switch for later calls
                resp.failure("422 with object payload; switching to list payload")
            elif resp.status_code != 200:
                resp.failure(f"HTTP {resp.status_code}: {resp.text[:200]}")
            else:
                resp.success()
