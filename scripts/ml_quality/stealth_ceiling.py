"""How separable is stealth fraud at all? A dedicated stealth-vs-legit model on the
fraud-heavier independent set (seed 43, victim_rate 0.3); other fraud patterns are dropped.

    python scripts/ml_quality/stealth_ceiling.py data/ml_quality/extra/extra.parquet

Time split 70/30. Reports PR-AUC and, at several recall levels, the precision and the number
of legit alerts per caught stealth txn, for the v1 and v2 feature sets.
"""

from __future__ import annotations

import sys

import lightgbm as lgb
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

from fraudshield.features import FEATURE_NAMES, FEATURE_NAMES_V1
from fraudshield.training.tune import lgbm_base_params


def main(path: str) -> None:
    df = pd.read_parquet(path)
    df = df[df.fraud_pattern.isin(["none", "stealth"])].sort_values("timestamp")
    cut = df.timestamp.iloc[int(len(df) * 0.7)]
    tr, te = df[df.timestamp < cut], df[df.timestamp >= cut]
    print(f"train stealth={tr.is_fraud.sum()} / {len(tr)}")
    print(f"test stealth={te.is_fraud.sum()} / {len(te)}")
    for name, cols in (("v1", FEATURE_NAMES_V1), ("v2", FEATURE_NAMES)):
        params = {
            **lgbm_base_params(tr.is_fraud),
            "n_estimators": 300,
            "learning_rate": 0.03,
            "num_leaves": 15,
            "min_child_samples": 50,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
        }
        m = lgb.LGBMClassifier(**params).fit(tr[cols], tr.is_fraud)
        p = m.predict_proba(te[cols])[:, 1]
        prec, rec, _ = precision_recall_curve(te.is_fraud, p)
        line = [
            f"{name}: stealth-only PR-AUC={average_precision_score(te.is_fraud, p):.4f} "
            f"(random={te.is_fraud.mean():.4f})"
        ]
        for r in (0.1, 0.3, 0.5):
            pr = float(prec[rec >= r].max())
            line.append(
                f"  recall {r:.0%}: precision {pr:.2%} -> {1 / pr - 1:.0f} legit alerts/catch"
            )
        print("\n".join(line))
    print(
        f"legit night share {te[te.is_fraud == 0].is_night.mean():.3f}, "
        f"stealth night share {te[te.is_fraud == 1].is_night.mean():.3f}"
    )


if __name__ == "__main__":
    main(sys.argv[1])
