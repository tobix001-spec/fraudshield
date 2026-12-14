"""Synthetic transaction generator with realistic, learnable-but-not-trivial fraud patterns.

Legitimate behaviour per user: home country, 1-2 devices, favourite merchants, a personal
spending level, daytime-heavy activity, occasional travel / new phone / new merchants.

Fraud patterns injected into victim accounts:
  * account_takeover  - burst of large TRANSFER/CASH_OUT from a new device, often abroad
  * card_testing      - rapid tiny payments at new merchants, then large purchases
  * stealth           - 1-2 moderately-high payments at new merchants from a known device

`fraud_rate_multiplier` and `amount_shift` let the monitoring layer simulate drift.

CLI:  python -m fraudshield.data.generator --n-users 5000 --days 60 --out data/raw/txns.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

COUNTRIES = ["US", "GB", "IN", "CA", "DE", "FR", "BR", "NG", "SG", "MX"]
HOME_COUNTRY_P = [0.55, 0.1, 0.1, 0.08, 0.06, 0.05, 0.02, 0.01, 0.02, 0.01]
LEGIT_TYPES = ["PAYMENT", "DEBIT", "TRANSFER", "CASH_OUT", "CASH_IN"]
LEGIT_TYPE_P = [0.55, 0.15, 0.12, 0.10, 0.08]
# Activity by UTC hour: low at night, peaks midday/evening.
HOUR_WEIGHTS = np.array(
    [1, 0.6, 0.4, 0.3, 0.3, 0.5, 1.5, 3, 4, 5, 5, 6, 7, 6, 5, 5, 5, 6, 7, 7, 6, 4, 3, 2], float
)
HOUR_P = HOUR_WEIGHTS / HOUR_WEIGHTS.sum()
N_MERCHANTS = 5000


def _pick_foreign(rng: np.random.Generator, home: str) -> str:
    options = [c for c in COUNTRIES if c != home]
    return str(rng.choice(options))


def _legit_user_txns(rng, uid, start, days, amount_shift, merchant_p) -> tuple[list[dict], dict]:
    home = str(rng.choice(COUNTRIES, p=HOME_COUNTRY_P))
    devices = [f"d_{uid}_{i}" for i in range(rng.integers(1, 3))]
    favourites = rng.choice(N_MERCHANTS, size=rng.integers(5, 16), replace=False, p=merchant_p)
    mu = rng.normal(3.4, 0.8)  # personal spending level (median ~ e^3.4 ~ $30)
    rate = rng.gamma(2.0, 1.0)  # txns/day

    trip = None
    if rng.random() < 0.10:  # legit travel episode
        t0 = rng.integers(0, max(days - 7, 1))
        trip = (t0, t0 + rng.integers(3, 8), _pick_foreign(rng, home))

    rows: list[dict] = []
    for day in range(days):
        for _ in range(rng.poisson(rate)):
            secs = int(rng.choice(24, p=HOUR_P)) * 3600 + int(rng.integers(0, 3600))
            ts = start + pd.Timedelta(day * 86400 + secs, unit="s")
            if rng.random() < 0.85:
                merchant = int(rng.choice(favourites))
            else:
                merchant = int(rng.choice(N_MERCHANTS, p=merchant_p))
            if rng.random() < 0.002:  # user gets a new phone
                devices.append(f"d_{uid}_{len(devices)}")
            device = devices[-1] if rng.random() < 0.8 else str(rng.choice(devices))
            country = trip[2] if trip and trip[0] <= day < trip[1] else home
            amount = float(np.exp(rng.normal(mu, 0.9)) * amount_shift)
            if rng.random() < 0.01:  # occasional legit big-ticket purchase
                amount *= rng.uniform(5, 15)
            rows.append(
                dict(
                    user_id=uid,
                    merchant_id=f"m_{merchant:05d}",
                    amount=round(amount, 2),
                    timestamp=ts,
                    txn_type=str(rng.choice(LEGIT_TYPES, p=LEGIT_TYPE_P)),
                    device_id=device,
                    country=country,
                    home_country=home,
                    is_fraud=0,
                    fraud_pattern="none",
                )
            )
    profile = dict(home=home, devices=devices, mu=mu)
    return rows, profile


def _fraud_txns(rng, uid, start, days, profile, amount_shift, merchant_p) -> list[dict]:
    home, typical = profile["home"], float(np.exp(profile["mu"]) * amount_shift)
    attack_start = start + pd.Timedelta(int(rng.integers(0, days * 86400)), unit="s")
    pattern = str(rng.choice(["account_takeover", "card_testing", "stealth"], p=[0.5, 0.3, 0.2]))
    rows: list[dict] = []

    def add(ts, amount, ttype, device, country):
        rows.append(
            dict(
                user_id=uid,
                merchant_id=f"m_{int(rng.choice(N_MERCHANTS, p=merchant_p)):05d}",
                amount=round(float(amount), 2),
                timestamp=ts,
                txn_type=ttype,
                device_id=device,
                country=country,
                home_country=home,
                is_fraud=1,
                fraud_pattern=pattern,
            )
        )

    ts = attack_start
    if pattern == "account_takeover":
        device = f"d_fraud_{uid}"
        country = _pick_foreign(rng, home) if rng.random() < 0.7 else home
        for _ in range(rng.integers(2, 7)):
            ts += pd.Timedelta(int(rng.integers(60, 1200)), unit="s")
            ttype = str(rng.choice(["TRANSFER", "CASH_OUT"]))
            add(ts, typical * rng.uniform(2, 12), ttype, device, country)
    elif pattern == "card_testing":
        device = f"d_fraud_{uid}" if rng.random() < 0.5 else profile["devices"][-1]
        country = _pick_foreign(rng, home) if rng.random() < 0.4 else home
        for _ in range(rng.integers(3, 9)):
            ts += pd.Timedelta(int(rng.integers(10, 180)), unit="s")
            add(ts, rng.uniform(0.5, 5), "PAYMENT", device, country)
        for _ in range(rng.integers(1, 3)):
            ts += pd.Timedelta(int(rng.integers(60, 900)), unit="s")
            add(ts, typical * rng.uniform(4, 15), "PAYMENT", device, country)
    else:  # stealth: hardest, looks close to legit
        device = str(rng.choice(profile["devices"]))
        for _ in range(rng.integers(1, 3)):
            ts += pd.Timedelta(int(rng.integers(300, 7200)), unit="s")
            add(ts, typical * rng.uniform(1.5, 4), "PAYMENT", device, home)
    return rows


def generate_transactions(
    n_users: int = 2000,
    days: int = 30,
    seed: int = 42,
    start: str = "2026-01-01",
    victim_rate: float = 0.04,
    fraud_rate_multiplier: float = 1.0,
    amount_shift: float = 1.0,
) -> pd.DataFrame:
    """Generate a chronologically sorted transaction DataFrame with `is_fraud` labels."""
    rng = np.random.default_rng(seed)
    start_ts = pd.Timestamp(start, tz="UTC")
    merchant_p = 1.0 / np.arange(1, N_MERCHANTS + 1) ** 0.8  # Zipf-like popularity
    merchant_p /= merchant_p.sum()

    rows: list[dict] = []
    for i in range(n_users):
        uid = f"u_{i:06d}"
        legit, profile = _legit_user_txns(rng, uid, start_ts, days, amount_shift, merchant_p)
        rows.extend(legit)
        if rng.random() < victim_rate * fraud_rate_multiplier:
            rows.extend(_fraud_txns(rng, uid, start_ts, days, profile, amount_shift, merchant_p))

    df = pd.DataFrame(rows).sort_values("timestamp", kind="stable").reset_index(drop=True)
    df.insert(0, "transaction_id", [f"t_{seed}_{i:09d}" for i in range(len(df))])
    return df


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--n-users", type=int, default=2000)
    p.add_argument("--days", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--start", default="2026-01-01")
    p.add_argument("--fraud-rate-multiplier", type=float, default=1.0)
    p.add_argument("--amount-shift", type=float, default=1.0)
    p.add_argument("--out", type=Path, default=Path("data/raw/transactions.parquet"))
    a = p.parse_args()

    df = generate_transactions(
        a.n_users,
        a.days,
        a.seed,
        a.start,
        fraud_rate_multiplier=a.fraud_rate_multiplier,
        amount_shift=a.amount_shift,
    )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out, index=False)
    print(f"wrote {len(df):,} rows ({df.is_fraud.mean():.3%} fraud) -> {a.out}")
    print(df.groupby("fraud_pattern").size().to_string())


if __name__ == "__main__":
    main()
