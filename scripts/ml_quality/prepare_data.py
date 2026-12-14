"""Generate the A/B dataset once and cache raw + offline features (ML-quality workstream).

python scripts/ml_quality/prepare_data.py --out data/ml_quality
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from fraudshield.data import generate_transactions
from fraudshield.features import FEATURE_NAMES, build_offline_features


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/ml_quality")
    p.add_argument("--n-users", type=int, default=5000)
    p.add_argument("--days", type=int, default=60)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--victim-rate", type=float, default=0.04)
    p.add_argument("--tag", default="features", help="feature file name (e.g. old / new)")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    raw_path = out / "raw.parquet"
    if raw_path.exists():
        import pandas as pd

        raw = pd.read_parquet(raw_path)
    else:
        raw = generate_transactions(
            n_users=args.n_users, days=args.days, seed=args.seed, victim_rate=args.victim_rate
        )
        raw.to_parquet(raw_path)
    t0 = time.time()
    feats = build_offline_features(raw)
    feats = feats.merge(raw[["transaction_id", "fraud_pattern"]], on="transaction_id")
    feats.to_parquet(out / f"{args.tag}.parquet")
    print(f"{len(raw)} rows, {len(FEATURE_NAMES)} features, built in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
