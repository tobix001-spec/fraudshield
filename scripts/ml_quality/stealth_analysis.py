"""Why is stealth fraud missed? Feature distributions on the held-out (test) window.

    python scripts/ml_quality/stealth_analysis.py data/ml_quality/old.parquet

Trains the production XGBoost candidate on the train split, picks the $-optimal threshold on
validation (as the pipeline does) and compares, on the test window, stealth fraud against two
legit look-alike groups: legit PAYMENTs at a new merchant, and legit "big" purchases
(amount >= 1.5x the user's running average).
"""

from __future__ import annotations

import sys

import pandas as pd

from fraudshield.config import get_settings
from fraudshield.features import FEATURE_NAMES_V1
from fraudshield.training.evaluate import evaluate
from fraudshield.training.train import build_candidates, time_split, xy

COLS = [
    "amount_to_avg_ratio",
    "log_amount",
    "user_total_txns",
    "is_new_merchant",
    "is_new_device",
    "is_foreign",
    "type_PAYMENT",
    "hour_of_day",
    "is_night",
    "seconds_since_last_txn",
    "user_txn_count_24h",
]
V2_COLS = [
    "amount_log_zscore",
    "amount_to_max_ratio",
    "merchant_txn_share",
    "txn_type_share",
    "merchant_global_share",
]


def main(path: str) -> None:
    s = get_settings()
    feats = pd.read_parquet(path)
    sp = time_split(feats)
    # Always the v1 model (the served champion's feature set) so the diagnosis is about it.
    X_tr, y_tr = xy(sp.train, FEATURE_NAMES_V1)
    X_va, y_va = xy(sp.val, FEATURE_NAMES_V1)
    X_te, y_te = xy(sp.test, FEATURE_NAMES_V1)
    model = build_candidates(y_tr)["xgboost"].fit(X_tr, y_tr)
    p_va = model.predict_proba(X_va)[:, 1]
    t = evaluate(y_va, p_va, X_va["amount"], s.review_cost_per_alert, s.fraud_recovery_rate)[
        "best_threshold"
    ]
    te = sp.test.copy()
    te["score"] = model.predict_proba(X_te)[:, 1]
    te["flag"] = te["score"] >= t
    print(f"threshold (val $-optimal) = {t:.3f}")

    print("\n== recall per pattern on the test window ==")
    print(
        te[te.is_fraud == 1]
        .groupby("fraud_pattern")
        .agg(n=("flag", "size"), recall=("flag", "mean"), median_score=("score", "median"))
        .round(3)
        .to_string()
    )

    legit = te[te.is_fraud == 0]
    groups = {
        "stealth": te[te.fraud_pattern == "stealth"],
        "legit_all": legit,
        "legit_payment_new_merchant": legit[
            (legit.type_PAYMENT == 1) & (legit.is_new_merchant == 1)
        ],
        "legit_big (ratio>=1.5)": legit[legit.amount_to_avg_ratio >= 1.5],
    }
    cols = COLS + [c for c in V2_COLS if c in te.columns]
    print("\n== feature means by group (test window) ==")
    print(pd.DataFrame({g: d[cols].mean() for g, d in groups.items()}).round(3).to_string())
    print("\n== n and score ==")
    for g, d in groups.items():
        print(
            f"{g:30s} n={len(d):6d}  median score={d.score.median():.4f}  "
            f"flagged={d.flag.mean():.3%}"
        )

    st = groups["stealth"]
    print("\n== stealth amount_to_avg_ratio quantiles ==")
    print(st.amount_to_avg_ratio.quantile([0.1, 0.25, 0.5, 0.75, 0.9]).round(2).to_string())

    # Look-alikes: legit rows inside the stealth "box" (same type / merchant novelty / device /
    # country / amount band). If they vastly outnumber stealth rows, no feature built from
    # these signals can separate them.
    lo, hi = st.amount_to_avg_ratio.quantile([0.1, 0.9])
    box = legit[
        (legit.type_PAYMENT == 1)
        & (legit.is_new_merchant == 1)
        & (legit.is_new_device == 0)
        & (legit.is_foreign == 0)
        & legit.amount_to_avg_ratio.between(lo, hi)
    ]
    in_box = st[
        (st.is_new_merchant == 1) & (st.is_new_device == 0) & st.amount_to_avg_ratio.between(lo, hi)
    ]
    best_precision = len(in_box) / (len(in_box) + len(box))
    print(
        f"\nstealth box (PAYMENT, new merchant, known device, home, ratio {lo:.2f}-{hi:.2f}):"
        f"\n  stealth inside = {len(in_box)}/{len(st)}   legit inside = {len(box)}"
        f"\n  => best achievable precision inside the box ~ {best_precision:.2%}"
        f" before hour-of-day; legit night share in box = {box.is_night.mean():.3f}, "
        f"stealth night share = {st.is_night.mean():.3f}"
    )


if __name__ == "__main__":
    main(sys.argv[1])
