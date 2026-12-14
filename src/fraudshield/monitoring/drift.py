"""Data & prediction drift detection.

Decision logic is a deterministic, dependency-light Population Stability Index (PSI):

    PSI = sum_i (cur_i - ref_i) * ln(cur_i / ref_i)

computed per feature over bins derived from the *reference* distribution
(quantile bins for continuous features, one bin per value for low-cardinality /
binary features). Rule of thumb: < 0.1 stable, 0.1-0.2 moderate, > 0.2 significant.

    feature drifted  <=> PSI(feature) > FEATURE_PSI_THRESHOLD (0.2)
    should_retrain   <=> drift_share > settings.drift_share_threshold
                         OR PSI(fraud_probability) > PREDICTION_PSI_THRESHOLD (0.25)

Evidently (`DataDriftPreset`) is used only to render a human-readable HTML report;
if it fails the PSI-based decision is still returned.

CLI:
    python -m fraudshield.monitoring.drift --reference data/raw/transactions.parquet \
        --current data/predictions.jsonl --out reports/drift.html
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fraudshield.config import get_settings
from fraudshield.features.compute import FEATURE_NAMES
from fraudshield.schemas import RAW_COLUMNS, PredictionLogRecord

logger = logging.getLogger(__name__)

FEATURE_PSI_THRESHOLD = 0.2
PREDICTION_PSI_THRESHOLD = 0.25
PREDICTION_COLUMN = "fraud_probability"
PSI_EPSILON = 1e-4
DEFAULT_BINS = 10


# --------------------------------------------------------------------------- loading
def load_prediction_log(path: str | Path) -> pd.DataFrame:
    """Read the serving JSONL prediction log into a flat DataFrame.

    Each line is validated against `PredictionLogRecord`; the `features` dict is
    expanded into one column per feature. Blank lines are ignored, malformed lines
    are skipped with a warning (a half-written last line must not break monitoring).
    """
    rows: list[dict[str, Any]] = []
    n_bad = 0
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = PredictionLogRecord.model_validate_json(line)
            except ValueError:
                n_bad += 1
                continue
            row = rec.model_dump(exclude={"features"})
            row.update(rec.features)
            rows.append(row)
    if n_bad:
        logger.warning("skipped %d malformed prediction-log lines in %s", n_bad, path)

    meta_cols = [c for c in PredictionLogRecord.model_fields if c != "features"]
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=[*meta_cols, *FEATURE_NAMES])
    for col in ("txn_timestamp", "scored_at"):
        df[col] = pd.to_datetime(df[col], utc=True)
    return df


def load_frame(path: str | Path) -> pd.DataFrame:
    """Load a reference/current frame from `.jsonl` (prediction log) or `.parquet`/`.csv`.

    If a tabular file holds *raw transactions* (no feature columns), features are built
    with the shared offline feature code so it can be compared with the prediction log.
    """
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix in {".jsonl", ".ndjson"}:
        return load_prediction_log(p)
    if suffix == ".parquet":
        df = pd.read_parquet(p)
    elif suffix == ".csv":
        df = pd.read_csv(p)
    else:
        raise ValueError(f"unsupported file type {suffix!r} (expected .jsonl, .parquet, .csv)")

    if not set(FEATURE_NAMES) <= set(df.columns) and set(RAW_COLUMNS) <= set(df.columns):
        from fraudshield.features.offline import build_offline_features

        logger.info("%s looks like raw transactions; building features", p)
        df = build_offline_features(df)
    return df


# --------------------------------------------------------------------------- PSI
def _clean(values: Any) -> np.ndarray:
    arr = pd.to_numeric(pd.Series(np.asarray(values).ravel()), errors="coerce").to_numpy(float)
    return arr[np.isfinite(arr)]


def compute_psi(
    reference: Any, current: Any, bins: int = DEFAULT_BINS, eps: float = PSI_EPSILON
) -> float:
    """Population Stability Index of `current` relative to `reference`.

    Continuous features use quantile bin edges from the reference (open-ended outer bins);
    features with <= `bins` distinct reference values (binary flags, one-hots, hour) get
    one bin per value plus an "unseen" bin. Empty bins are floored at `eps`.
    Returns NaN if either side has no finite values.
    """
    ref = _clean(reference)
    cur = _clean(current)
    if ref.size == 0 or cur.size == 0:
        return float("nan")

    uniques = np.unique(ref)
    if uniques.size <= bins:
        # categorical-style: one bin per reference value + one for unseen values
        ref_counts = np.array([(ref == u).sum() for u in uniques] + [0], dtype=float)
        cur_known = np.array([(cur == u).sum() for u in uniques], dtype=float)
        cur_counts = np.append(cur_known, cur.size - cur_known.sum())
    else:
        edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1))[1:-1])
        ref_counts = np.bincount(
            np.searchsorted(edges, ref, side="right"), minlength=edges.size + 1
        ).astype(float)
        cur_counts = np.bincount(
            np.searchsorted(edges, cur, side="right"), minlength=edges.size + 1
        ).astype(float)

    ref_pct = np.maximum(ref_counts / ref.size, eps)
    cur_pct = np.maximum(cur_counts / cur.size, eps)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def psi_report(
    ref_df: pd.DataFrame,
    cur_df: pd.DataFrame,
    features: Sequence[str],
    bins: int = DEFAULT_BINS,
    threshold: float = FEATURE_PSI_THRESHOLD,
) -> pd.DataFrame:
    """Per-feature PSI table (feature, psi, drifted, ref_mean, cur_mean), sorted by PSI desc."""
    records = []
    for feat in features:
        if feat not in ref_df.columns or feat not in cur_df.columns:
            logger.warning("feature %r missing from reference or current data; skipped", feat)
            continue
        psi = compute_psi(ref_df[feat], cur_df[feat], bins=bins)
        records.append(
            {
                "feature": feat,
                "psi": psi,
                "drifted": bool(np.isfinite(psi) and psi > threshold),
                "ref_mean": float(pd.to_numeric(ref_df[feat], errors="coerce").mean()),
                "cur_mean": float(pd.to_numeric(cur_df[feat], errors="coerce").mean()),
            }
        )
    out = pd.DataFrame(records, columns=["feature", "psi", "drifted", "ref_mean", "cur_mean"])
    return out.sort_values("psi", ascending=False, ignore_index=True)


# --------------------------------------------------------------------------- decision
@dataclass
class DriftResult:
    drift_share: float
    drifted_features: list[str]
    feature_psi: dict[str, float]
    prediction_psi: float | None
    should_retrain: bool
    reasons: list[str] = field(default_factory=list)
    drift_share_threshold: float = 0.3
    feature_psi_threshold: float = FEATURE_PSI_THRESHOLD
    prediction_psi_threshold: float = PREDICTION_PSI_THRESHOLD
    n_reference: int = 0
    n_current: int = 0
    html_report: str | None = None

    @property
    def n_drifted(self) -> int:
        return len(self.drifted_features)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["n_drifted"] = self.n_drifted
        # JSON has no NaN: emit null instead
        d["feature_psi"] = {k: (None if math.isnan(v) else v) for k, v in self.feature_psi.items()}
        return d


def _evidently_html(
    reference: pd.DataFrame, current: pd.DataFrame, columns: list[str], out_html: Path
) -> str:
    """Render an Evidently DataDriftPreset HTML report (evidently >= 0.7 API)."""
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    definition = DataDefinition(numerical_columns=columns)
    ref_ds = Dataset.from_pandas(
        reference[columns].astype(float).reset_index(drop=True), data_definition=definition
    )
    cur_ds = Dataset.from_pandas(
        current[columns].astype(float).reset_index(drop=True), data_definition=definition
    )
    snapshot = Report([DataDriftPreset(columns=columns)]).run(cur_ds, ref_ds)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(out_html))
    return str(out_html)


def run_drift_check(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    features: Sequence[str] = FEATURE_NAMES,
    out_html: str | Path | None = None,
    drift_share_threshold: float | None = None,
    bins: int = DEFAULT_BINS,
) -> DriftResult:
    """Compare `current` against `reference` and decide whether to retrain."""
    if drift_share_threshold is None:
        drift_share_threshold = get_settings().drift_share_threshold

    table = psi_report(reference, current, features, bins=bins)
    feature_psi = dict(zip(table["feature"], table["psi"].astype(float), strict=True))
    drifted = table.loc[table["drifted"], "feature"].tolist()
    drift_share = len(drifted) / len(table) if len(table) else 0.0

    prediction_psi: float | None = None
    if PREDICTION_COLUMN in reference.columns and PREDICTION_COLUMN in current.columns:
        psi = compute_psi(reference[PREDICTION_COLUMN], current[PREDICTION_COLUMN], bins=bins)
        prediction_psi = None if math.isnan(psi) else psi

    reasons: list[str] = []
    if drift_share > drift_share_threshold:
        reasons.append(
            f"feature drift share {drift_share:.1%} > {drift_share_threshold:.0%} "
            f"({len(drifted)}/{len(table)} features with PSI > {FEATURE_PSI_THRESHOLD})"
        )
    if prediction_psi is not None and prediction_psi > PREDICTION_PSI_THRESHOLD:
        reasons.append(f"prediction PSI {prediction_psi:.3f} > {PREDICTION_PSI_THRESHOLD}")

    html_path: str | None = None
    if out_html is not None:
        cols = [c for c in table["feature"] if c in reference.columns and c in current.columns]
        if prediction_psi is not None:
            cols.append(PREDICTION_COLUMN)
        try:
            html_path = _evidently_html(reference, current, cols, Path(out_html))
        except Exception:  # noqa: BLE001 - report is best-effort; PSI decision still stands
            logger.exception("Evidently report failed; continuing with PSI-only result")

    return DriftResult(
        drift_share=drift_share,
        drifted_features=drifted,
        feature_psi=feature_psi,
        prediction_psi=prediction_psi,
        should_retrain=bool(reasons),
        reasons=reasons,
        drift_share_threshold=drift_share_threshold,
        n_reference=len(reference),
        n_current=len(current),
        html_report=html_path,
    )


# --------------------------------------------------------------------------- CLI
def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="FraudShield drift check (PSI + Evidently report)")
    p.add_argument(
        "--reference",
        type=Path,
        required=True,
        help="reference data: feature/raw-transaction parquet/csv or prediction jsonl",
    )
    p.add_argument(
        "--current",
        type=Path,
        required=True,
        help="current data: prediction-log jsonl or parquet/csv",
    )
    p.add_argument("--out", type=Path, default=None, help="Evidently HTML report path")
    p.add_argument("--json-out", type=Path, default=None, help="write DriftResult JSON here")
    p.add_argument(
        "--fail-on-drift",
        action="store_true",
        help="exit with code 1 when retraining is recommended",
    )
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    result = run_drift_check(load_frame(a.reference), load_frame(a.current), out_html=a.out)
    payload = json.dumps(result.to_dict(), indent=2, default=str)
    print(payload)
    if a.json_out:
        a.json_out.parent.mkdir(parents=True, exist_ok=True)
        a.json_out.write_text(payload, encoding="utf-8")
    return 1 if (a.fail_on_drift and result.should_retrain) else 0


if __name__ == "__main__":
    raise SystemExit(main())
