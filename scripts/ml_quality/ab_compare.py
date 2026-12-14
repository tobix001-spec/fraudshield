"""Fair A/B: v1 (22) vs v2 (27) features on the SAME rows, split, seeds and selection rule.

    python scripts/ml_quality/prepare_data.py --tag new              # seed 42, 5000 users x 60 d
    python scripts/ml_quality/prepare_data.py --tag extra --seed 43 --out data/ml_quality/extra
    python scripts/ml_quality/ab_compare.py --n-trials 30

Mirrors `train_evaluate_register` (minus MLflow/registry): LR / LightGBM / XGBoost + Optuna
LightGBM (exactly n_trials, no timeout, so both arms get the same budget), selection on
validation PR-AUC, $-optimal threshold chosen on validation, metrics on the future test
window. Adds per-pattern recall on the test window and on an independent, fraud-heavier
dataset (seed 43) for tighter per-pattern estimates, plus a paired bootstrap of the test
PR-AUC difference.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_curve

from fraudshield.config import get_settings
from fraudshield.features import FEATURE_NAMES, FEATURE_NAMES_V1
from fraudshield.training.evaluate import evaluate
from fraudshield.training.train import build_candidates, time_split, xy
from fraudshield.training.tune import tune_lightgbm

PATTERNS = ["account_takeover", "card_testing", "stealth"]
ARMS = {"v1": FEATURE_NAMES_V1, "v2": FEATURE_NAMES}


def _threshold_at_fpr(y: np.ndarray, p: np.ndarray, fpr_max: float) -> float:
    fpr, _, thr = roc_curve(y, p)
    return float(thr[np.flatnonzero(fpr <= fpr_max).max()])


def _per_pattern(df: pd.DataFrame, p: np.ndarray, thresholds: dict[str, float]) -> dict:
    out: dict[str, Any] = {}
    fraud = df["is_fraud"].to_numpy() == 1
    for pat in PATTERNS:
        m = (df["fraud_pattern"] == pat).to_numpy()
        row: dict[str, Any] = {"n": int(m.sum())}
        for name, t in thresholds.items():
            row[f"recall@{name}"] = float((p[m] >= t).mean()) if m.any() else float("nan")
        row["median_score"] = float(np.median(p[m])) if m.any() else float("nan")
        out[pat] = row
    out["all_fraud"] = {
        "n": int(fraud.sum()),
        **{f"recall@{k}": float((p[fraud] >= t).mean()) for k, t in thresholds.items()},
    }
    return out


def run_arm(name: str, cols: list[str], sp: Any, extra: pd.DataFrame | None, n_trials: int):
    import lightgbm as lgb

    s = get_settings()
    cost, rec = s.review_cost_per_alert, s.fraud_recovery_rate
    X_tr, y_tr = xy(sp.train, cols)
    X_va, y_va = xy(sp.val, cols)
    X_te, y_te = xy(sp.test, cols)

    models = build_candidates(y_tr, s.random_seed)
    t0 = time.time()
    for m in models.values():
        m.fit(X_tr, y_tr)
    params, _ = tune_lightgbm(
        X_tr,
        y_tr,
        X_va,
        y_va,
        n_trials=n_trials,
        timeout=None,
        seed=s.random_seed,
        log_to_mlflow=False,
    )
    models["lightgbm_tuned"] = lgb.LGBMClassifier(**params).fit(X_tr, y_tr)

    cands: dict[str, Any] = {}
    for cname, m in models.items():
        p_va = m.predict_proba(X_va)[:, 1]
        p_te = m.predict_proba(X_te)[:, 1]
        val_m = evaluate(y_va, p_va, X_va["amount"], cost, rec)
        test_m = evaluate(y_te, p_te, X_te["amount"], cost, rec, threshold=val_m["best_threshold"])
        cands[cname] = {"model": m, "val": val_m, "test": test_m, "p_va": p_va, "p_te": p_te}
        logging.info(
            "%s %-15s val PR-AUC %.4f test PR-AUC %.4f",
            name,
            cname,
            val_m["pr_auc"],
            test_m["pr_auc"],
        )
    best = max(cands, key=lambda c: cands[c]["val"]["pr_auc"])
    b = cands[best]
    thresholds = {
        "shipped": float(b["val"]["best_threshold"]),  # $-optimal on validation
        "1pct_fpr": _threshold_at_fpr(y_va.to_numpy(), b["p_va"], 0.01),  # analyst-budget point
    }
    result: dict[str, Any] = {
        "arm": name,
        "n_features": len(cols),
        "best_model": best,
        "thresholds": thresholds,
        "fit_seconds": round(time.time() - t0, 1),
        "candidates": {
            c: {"val_pr_auc": v["val"]["pr_auc"], "test_pr_auc": v["test"]["pr_auc"]}
            for c, v in cands.items()
        },
        "test": b["test"],
        "test_per_pattern": _per_pattern(sp.test, b["p_te"], thresholds),
        "tuned_params": {k: v for k, v in params.items() if isinstance(v, (int, float, str))},
    }
    if extra is not None:
        X_ex, y_ex = xy(extra, cols)
        p_ex = b["model"].predict_proba(X_ex)[:, 1]
        result["extra_per_pattern"] = _per_pattern(extra, p_ex, thresholds)
        result["extra_pr_auc"] = float(average_precision_score(y_ex, p_ex))
    if hasattr(b["model"], "feature_importances_"):
        imp = pd.Series(b["model"].feature_importances_, index=cols).sort_values(ascending=False)
        result["top_importance"] = imp.head(12).round(4).to_dict()
    return result, b["p_te"]


def paired_bootstrap(y: np.ndarray, pa: np.ndarray, pb: np.ndarray, n: int = 500) -> dict:
    rng = np.random.default_rng(0)
    diffs = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() == 0:
            continue
        diffs.append(
            average_precision_score(y[idx], pb[idx]) - average_precision_score(y[idx], pa[idx])
        )
    d = np.array(diffs)
    return {
        "mean_diff_v2_minus_v1": float(d.mean()),
        "ci95": [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))],
        "p_v2_better": float((d > 0).mean()),
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/ml_quality/new.parquet")
    ap.add_argument("--extra", default="data/ml_quality/extra/extra.parquet")
    ap.add_argument("--n-trials", type=int, default=30)
    ap.add_argument("--out", default="data/ml_quality/ab_results.json")
    args = ap.parse_args()

    feats = pd.read_parquet(args.features)
    sp = time_split(feats)
    extra = pd.read_parquet(args.extra) if Path(args.extra).exists() else None
    results, scores = {}, {}
    for name, cols in ARMS.items():
        results[name], scores[name] = run_arm(name, cols, sp, extra, args.n_trials)
    y_te = sp.test["is_fraud"].to_numpy()
    results["bootstrap_test_pr_auc"] = paired_bootstrap(y_te, scores["v1"], scores["v2"])
    results["split"] = sp.stats()
    Path(args.out).write_text(json.dumps(results, indent=2, default=str))
    print(json.dumps({k: v for k, v in results.items() if k != "split"}, indent=2, default=str))


if __name__ == "__main__":
    main()
