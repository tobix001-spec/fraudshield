"""Model evaluation: ranking metrics, cost-sensitive threshold selection and diagnostic plots.

Business value of flagging every transaction with ``score >= threshold``::

    value = recovery_rate * sum(amount of caught fraud) - review_cost * n_false_positives

The threshold that maximises this value on the validation set is the one shipped with the model.
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Any, TypeAlias

import matplotlib

matplotlib.use("Agg")  # headless: never open a window (CI, Docker, Prefect workers)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

logger = logging.getLogger(__name__)

ArrayLike: TypeAlias = np.ndarray | pd.Series | list[float] | list[int]


def business_value_curve(
    y_true: ArrayLike,
    y_score: ArrayLike,
    amounts: ArrayLike,
    review_cost: float,
    recovery_rate: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(thresholds, values)`` for every distinct score used as a cut-off.

    ``values[i]`` is the business value of flagging all rows with ``score >= thresholds[i]``.
    Ties are handled correctly (all rows sharing a score are flagged together).
    """
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=float)
    a = np.asarray(amounts, dtype=float)
    order = np.argsort(-s, kind="stable")
    s_sorted, y_sorted, a_sorted = s[order], y[order], a[order]

    gain = np.cumsum(recovery_rate * a_sorted * y_sorted)
    fp = np.cumsum(1 - y_sorted)
    values = gain - review_cost * fp
    # Last index of each group of tied scores = the cut-off that flags the whole group.
    last_of_group = np.r_[s_sorted[1:] != s_sorted[:-1], True]
    return s_sorted[last_of_group], values[last_of_group]


def best_business_threshold(
    y_true: ArrayLike,
    y_score: ArrayLike,
    amounts: ArrayLike,
    review_cost: float,
    recovery_rate: float,
) -> tuple[float, float]:
    """Threshold maximising business value, and that value.

    If no cut-off has positive value the model should flag nothing: returns a threshold just
    above the max score (value 0).
    """
    thresholds, values = business_value_curve(y_true, y_score, amounts, review_cost, recovery_rate)
    if len(values) == 0 or values.max() <= 0:
        top = float(np.max(y_score)) if len(thresholds) else 1.0
        return float(np.nextafter(top, np.inf)), 0.0
    i = int(np.argmax(values))
    return float(thresholds[i]), float(values[i])


def recall_at_fpr(y_true: ArrayLike, y_score: ArrayLike, max_fpr: float = 0.01) -> float:
    """Highest recall (TPR) achievable while keeping the false-positive rate <= ``max_fpr``."""
    y = np.asarray(y_true, dtype=int)
    if y.min() == y.max():
        return float("nan")
    fpr, tpr, _ = roc_curve(y, y_score)
    ok = fpr <= max_fpr
    return float(tpr[ok].max()) if ok.any() else 0.0


def evaluate(
    y_true: ArrayLike,
    y_score: ArrayLike,
    amounts: ArrayLike,
    review_cost: float,
    recovery_rate: float,
    threshold: float | None = None,
) -> dict[str, float]:
    """Compute ranking, classification and business metrics.

    Args:
        y_true: 0/1 labels.
        y_score: fraud probabilities.
        amounts: transaction amounts (same order).
        review_cost: analyst cost per alert that turns out to be legitimate.
        recovery_rate: fraction of a caught fraud's amount that is actually saved.
        threshold: decision threshold to report precision/recall/$ at. ``None`` = use the
            business-optimal threshold on *this* data (i.e. when tuning on validation).
            Pass the validation threshold when scoring the test set.

    Returns:
        Flat ``dict[str, float]`` (MLflow-loggable). ``best_threshold`` is always the
        business-optimal cut-off on this data; ``threshold`` is the one the other
        threshold-dependent metrics were computed at.
    """
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=float)
    a = np.asarray(amounts, dtype=float)
    if not (len(y) == len(s) == len(a)):
        raise ValueError("y_true, y_score and amounts must have the same length")
    if len(y) == 0:
        raise ValueError("cannot evaluate on an empty set")

    both_classes = y.min() != y.max()
    best_t, _ = best_business_threshold(y, s, a, review_cost, recovery_rate)
    t = best_t if threshold is None else float(threshold)

    pred = s >= t
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    fraud_amount_total = float(a[y == 1].sum())
    caught_amount = float(a[pred & (y == 1)].sum())
    money_saved = recovery_rate * caught_amount - review_cost * fp

    return {
        "pr_auc": float(average_precision_score(y, s)) if both_classes else float("nan"),
        "roc_auc": float(roc_auc_score(y, s)) if both_classes else float("nan"),
        "recall_at_fpr_1pct": recall_at_fpr(y, s, 0.01),
        "threshold": t,
        "best_threshold": best_t,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "n_alerts": float(tp + fp),
        "alert_rate": float(pred.mean()),
        "money_saved": float(money_saved),
        "fraud_amount_total": fraud_amount_total,
        "fraud_amount_caught": caught_amount,
        "pct_fraud_amount_caught": (
            caught_amount / fraud_amount_total if fraud_amount_total else 0.0
        ),
        "n_samples": float(len(y)),
        "fraud_rate": float(y.mean()),
    }


# --------------------------------------------------------------------------- plots


def _save(fig: plt.Figure, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(p, dpi=110)
    plt.close(fig)
    return p


def plot_pr_curve(
    y_true: ArrayLike, y_score: ArrayLike, path: str | Path, label: str = "model"
) -> Path:
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    ap = average_precision_score(y_true, y_score)
    base = float(np.mean(y_true))
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.step(recall, precision, where="post", label=f"{label} (AP={ap:.3f})")
    ax.axhline(base, ls="--", c="grey", lw=1, label=f"random (AP={base:.3f})")
    ax.set(
        xlabel="Recall",
        ylabel="Precision",
        title="Precision-Recall curve",
        xlim=(0, 1),
        ylim=(0, 1.02),
    )
    ax.legend(loc="lower left")
    return _save(fig, path)


def plot_confusion_matrix(
    y_true: ArrayLike, y_score: ArrayLike, threshold: float, path: str | Path
) -> Path:
    cm = confusion_matrix(np.asarray(y_true, int), np.asarray(y_score) >= threshold, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(
            j, i, f"{v:,}", ha="center", va="center", color="white" if v > cm.max() / 2 else "black"
        )
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["legit", "fraud"],
        yticklabels=["legit", "fraud"],
        xlabel="Predicted",
        ylabel="Actual",
        title=f"Confusion matrix @ {threshold:.3f}",
    )
    return _save(fig, path)


def plot_score_distribution(
    y_true: ArrayLike, y_score: ArrayLike, path: str | Path, threshold: float | None = None
) -> Path:
    y = np.asarray(y_true, int)
    s = np.asarray(y_score, float)
    bins = np.linspace(0, 1, 51).tolist()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(s[y == 0], bins=bins, alpha=0.6, density=True, label="legit")
    ax.hist(s[y == 1], bins=bins, alpha=0.6, density=True, label="fraud")
    if threshold is not None:
        ax.axvline(threshold, c="k", ls="--", lw=1, label=f"threshold={threshold:.3f}")
    ax.set(
        yscale="log",
        xlabel="Fraud probability",
        ylabel="Density (log)",
        title="Score distribution by class",
    )
    ax.legend()
    return _save(fig, path)


def _unwrap_tree_model(model: Any) -> Any | None:
    """Return the underlying tree booster estimator, or None for non-tree models."""
    est = model.steps[-1][1] if hasattr(model, "steps") else model
    name = type(est).__name__
    return est if name.startswith(("LGBM", "XGB")) else None


def plot_shap_summary(
    model: Any, X: pd.DataFrame, path: str | Path, max_samples: int = 2000, seed: int = 0
) -> Path | None:
    """SHAP beeswarm for tree models (LightGBM / XGBoost). Returns None if not applicable."""
    est = _unwrap_tree_model(model)
    if est is None:
        return None
    try:
        import shap

        sample = X.sample(min(max_samples, len(X)), random_state=seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # shap's LightGBM output-format notice
            values = shap.TreeExplainer(est).shap_values(sample)
        if isinstance(values, list):  # older shap: one array per class
            values = values[-1]
        values = np.asarray(values)
        if values.ndim == 3:  # (n, features, classes)
            values = values[..., -1]
        shap.summary_plot(values, sample, show=False, max_display=20)
        fig = plt.gcf()
        fig.set_size_inches(8, 6)
        return _save(fig, path)
    except Exception as exc:  # plots must never break a training run
        logger.warning("SHAP summary failed: %s", exc)
        plt.close("all")
        return None
