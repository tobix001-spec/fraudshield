"""Build the copilot golden set from the simulator (known labels and fraud patterns).

    python -m fraudshield.copilot.golden --out evals/golden_cases.jsonl

The population uses a seed that is neither the training seed (42) nor the similar-case
library's seed, so neither the model nor the k-NN library has seen these transactions. Each
case stores the transaction's online feature vector (the exact `FeatureComputer` replay used in
training and serving) plus up to 30 earlier transactions of the same account; scores are
computed at eval time with the model under test.

Composition (50 cases): 12 account takeover, 12 card testing, 8 stealth fraud, 12 hard
legitimate (travel, big-ticket, new phone, stealth look-alike) and 6 ordinary legitimate.
Expected actions follow the knowledge base's escalation policy.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fraudshield.config import PROJECT_ROOT
from fraudshield.data import generate_transactions
from fraudshield.features import FEATURE_NAMES, build_offline_features

GOLDEN_SEED = 20261214
GOLDEN_PATH = PROJECT_ROOT / "evals" / "golden_cases.jsonl"
HISTORY_KEPT = 30
MIN_HISTORY = 10

EXPECTED: dict[str, tuple[str, list[str]]] = {
    "account_takeover": ("block", ["block", "review"]),
    "card_testing": ("block", ["block", "review"]),
    "stealth": ("review", ["review", "block"]),
    "hard_legit": ("allow", ["allow", "review"]),
    "legit": ("allow", ["allow"]),
}


def _record(row: pd.Series) -> dict[str, Any]:
    return {
        "transaction_id": str(row["transaction_id"]),
        "user_id": str(row["user_id"]),
        "txn_timestamp": pd.Timestamp(row["timestamp"]).isoformat(),
        "features": {name: float(row[name]) for name in FEATURE_NAMES},
    }


def _pick(rng: np.random.Generator, candidates: pd.DataFrame, n: int, used: set[str]) -> list[int]:
    """Up to n rows from distinct, not yet used users."""
    pool = candidates[~candidates["user_id"].isin(used)]
    pool = pool.drop_duplicates("user_id")
    chosen = rng.choice(pool.index.to_numpy(), size=min(n, len(pool)), replace=False)
    picked = sorted(int(i) for i in chosen)
    used.update(pool.loc[picked, "user_id"])
    return picked


def build_golden_cases(
    seed: int = GOLDEN_SEED, n_users: int = 500, days: int = 21
) -> list[dict[str, Any]]:
    raw = generate_transactions(
        n_users=n_users, days=days, seed=seed, start="2026-03-01", victim_rate=0.3
    )
    feats = build_offline_features(raw).merge(
        raw[["transaction_id", "fraud_pattern"]], on="transaction_id"
    )
    feats["fraud_rank"] = feats[feats["is_fraud"] == 1].groupby("user_id").cumcount()
    feats["n_fraud"] = feats.groupby("user_id")["is_fraud"].transform("sum")
    rng = np.random.default_rng(seed)
    used: set[str] = set()
    selections: list[tuple[int, str, str, str | None]] = []  # (row, category, pattern, reason)

    def fraud_rows(pattern: str, rank_rule: Any) -> pd.DataFrame:
        f = feats[(feats["fraud_pattern"] == pattern) & (feats["is_fraud"] == 1)]
        return f[rank_rule(f)]

    # Account takeover: mostly a later txn of the burst (history visible), some first txns.
    ato_later = fraud_rows("account_takeover", lambda f: f["fraud_rank"] == 1)
    ato_first = fraud_rows("account_takeover", lambda f: f["fraud_rank"] == 0)
    selections += [
        (i, "fraud", "account_takeover", "burst") for i in _pick(rng, ato_later, 8, used)
    ]
    selections += [
        (i, "fraud", "account_takeover", "first txn") for i in _pick(rng, ato_first, 4, used)
    ]
    # Card testing: a tiny test payment after >= 3 earlier ones, or the large purchase at the end.
    ct_tiny = fraud_rows("card_testing", lambda f: (f["fraud_rank"] >= 3) & (f["amount"] < 5))
    ct_big = fraud_rows(
        "card_testing", lambda f: (f["fraud_rank"] == f["n_fraud"] - 1) & (f["amount"] >= 5)
    )
    selections += [(i, "fraud", "card_testing", "tiny test") for i in _pick(rng, ct_tiny, 6, used)]
    selections += [(i, "fraud", "card_testing", "cash-out") for i in _pick(rng, ct_big, 6, used)]
    stealth = fraud_rows("stealth", lambda f: f["fraud_rank"] == 0)
    selections += [(i, "fraud", "stealth", None) for i in _pick(rng, stealth, 8, used)]

    legit = feats[(feats["n_fraud"] == 0) & (feats["user_total_txns"] >= MIN_HISTORY)]
    hard = {
        "travel": legit[legit["is_foreign"] == 1],
        "big-ticket": legit[legit["amount_to_avg_ratio"] >= 5],
        "new phone": legit[legit["is_new_device"] == 1],
        "stealth look-alike": legit[
            (legit["is_new_merchant"] == 1)
            & legit["amount_to_avg_ratio"].between(1.5, 4.0)
            & (legit["type_PAYMENT"] == 1)
            & (legit["is_new_device"] == 0)
            & (legit["is_foreign"] == 0)
        ],
    }
    for reason, cands in hard.items():
        selections += [(i, "hard_legit", "none", reason) for i in _pick(rng, cands, 3, used)]
    plain = legit[
        (legit["is_new_device"] == 0)
        & (legit["is_foreign"] == 0)
        & (legit["is_new_merchant"] == 0)
        & legit["amount_to_avg_ratio"].between(0.3, 1.5)
    ]
    selections += [(i, "legit", "none", None) for i in _pick(rng, plain, 6, used)]

    cases: list[dict[str, Any]] = []
    for n, (idx, category, pattern, detail) in enumerate(selections, start=1):
        row = feats.loc[idx]
        user_rows = feats[(feats["user_id"] == row["user_id"]) & (feats.index < idx)]
        key = pattern if category == "fraud" else category
        expected, acceptable = EXPECTED[key]
        cases.append(
            {
                "case_id": f"g{n:03d}",
                "category": category,
                "pattern": pattern,
                "detail": detail,
                "expected_action": expected,
                "acceptable_actions": acceptable,
                "transaction": _record(row),
                "history": [_record(r) for _, r in user_rows.tail(HISTORY_KEPT).iterrows()],
            }
        )
    return cases


def write_jsonl(cases: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for case in cases:
            fh.write(json.dumps(case, separators=(",", ":")) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--out", type=Path, default=GOLDEN_PATH)
    p.add_argument("--seed", type=int, default=GOLDEN_SEED)
    a = p.parse_args()
    cases = build_golden_cases(a.seed)
    write_jsonl(cases, a.out)
    counts = pd.Series([c["pattern"] if c["category"] == "fraud" else c["category"] for c in cases])
    print(f"wrote {len(cases)} golden cases -> {a.out}")
    print(counts.value_counts().to_string())


if __name__ == "__main__":
    main()
