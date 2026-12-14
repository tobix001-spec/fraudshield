"""Prefect 3 flow: drift check -> (re)train -> champion/challenger promote -> hot-reload API.

Run once (local, no Prefect server needed - Prefect starts an ephemeral API):
    python pipelines/retrain_on_drift.py --reference data/raw/transactions.parquet \
        --current data/predictions.jsonl --api-url http://localhost:8000

Serve with an hourly schedule (long-running process, needs a Prefect API/server):
    python pipelines/retrain_on_drift.py --serve --reference ... --current ...
In docker compose this is the `retrain-worker` service (Prefect UI: http://localhost:4200).
Runs skip cleanly (no crash) while the reference data or the prediction log is missing/empty.
"""

from __future__ import annotations

import argparse
import json
import logging
import socket
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from prefect import flow, get_run_logger, task
from prefect.cache_policies import NO_CACHE
from prefect.exceptions import MissingContextError

from fraudshield.monitoring.drift import DriftResult, load_frame, run_drift_check

HOURLY_CRON = "0 * * * *"
RELOAD_TIMEOUT_S = 30.0
MIN_CURRENT_ROWS = 200  # fewer scored predictions than this -> skip (PSI is too noisy)


def _logger() -> logging.Logger | logging.LoggerAdapter[logging.Logger]:
    try:
        return get_run_logger()
    except MissingContextError:
        return logging.getLogger("fraudshield.pipelines.retrain_on_drift")


@task(name="check-drift", cache_policy=NO_CACHE)
def check_drift(
    reference_path: str, current_path: str, report_path: str | None = None
) -> DriftResult:
    log = _logger()
    reference = load_frame(reference_path)
    current = load_frame(current_path)
    result = run_drift_check(reference, current, out_html=report_path)
    log.info(
        "drift_share=%.3f n_drifted=%d prediction_psi=%s should_retrain=%s",
        result.drift_share,
        result.n_drifted,
        "n/a" if result.prediction_psi is None else f"{result.prediction_psi:.4f}",
        result.should_retrain,
    )
    top = sorted(result.feature_psi.items(), key=lambda kv: -kv[1])[:5]
    log.info("top feature PSI: %s", ", ".join(f"{k}={v:.3f}" for k, v in top))
    for reason in result.reasons:
        log.info("retrain reason: %s", reason)
    return result


@task(name="train-model", cache_policy=NO_CACHE)
def train_model(dataset_kwargs: dict[str, Any] | None = None) -> dict[str, Any]:
    # Imported lazily: the training stack (lightgbm, mlflow, ...) is heavy and owned by ML.
    from fraudshield.training.train import run_training_pipeline

    kwargs: dict[str, Any] = {"promote": True, **(dataset_kwargs or {})}
    result: dict[str, Any] = run_training_pipeline(**kwargs)
    _logger().info(
        "training finished run_id=%s model_version=%s promoted=%s metrics=%s",
        result.get("run_id"),
        result.get("model_version"),
        result.get("promoted"),
        result.get("metrics"),
    )
    return result


def post_reload(api_url: str, timeout: float = RELOAD_TIMEOUT_S) -> dict[str, Any]:
    """POST {api_url}/admin/reload-model and return the decoded JSON body (or {})."""
    url = api_url.rstrip("/") + "/admin/reload-model"
    req = urllib.request.Request(
        url, data=b"", method="POST", headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - trusted config URL
        body = resp.read().decode("utf-8") or "{}"
    try:
        parsed = json.loads(body)
    except json.JSONDecodeError:
        parsed = {"raw": body}
    return parsed if isinstance(parsed, dict) else {"response": parsed}


def replica_urls(api_url: str) -> list[str]:
    """Expand `api_url` to one base URL per replica when its host resolves to several IPs.

    Behind docker compose `--scale api=N` (or a k8s headless Service) the service name has one
    A record per replica, and every replica must hot-reload, not just the one a load balancer
    picks. A single address (or an unresolvable host) returns `[api_url]` unchanged.
    """
    parts = urllib.parse.urlsplit(api_url)
    if not parts.hostname:
        return [api_url]
    port = parts.port or (443 if parts.scheme == "https" else 80)
    try:
        infos = socket.getaddrinfo(parts.hostname, port, socket.AF_INET, socket.SOCK_STREAM)
    except OSError:
        return [api_url]
    ips = sorted({str(info[4][0]) for info in infos})
    if len(ips) <= 1:
        return [api_url]
    return [urllib.parse.urlunsplit(parts._replace(netloc=f"{ip}:{port}")) for ip in ips]


@task(name="reload-api-model", retries=2, retry_delay_seconds=5, cache_policy=NO_CACHE)
def reload_api_model(api_url: str) -> dict[str, Any]:
    targets = replica_urls(api_url)
    responses = {url: post_reload(url) for url in targets}
    for url, response in responses.items():
        _logger().info("API model reloaded at %s: %s", url, response)
    return responses[api_url] if targets == [api_url] else {"replicas": responses}


def count_rows(path: str | Path) -> int:
    """Cheap row count (no parsing/validation) used to skip runs on empty inputs."""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".parquet":
        import pyarrow.parquet as pq

        return int(pq.ParquetFile(p).metadata.num_rows)
    with p.open("rb") as fh:
        n_lines = sum(1 for line in fh if line.strip())
    return max(n_lines - 1, 0) if suffix == ".csv" else n_lines


def skip_reason(reference_path: str, current_path: str, min_current_rows: int) -> str | None:
    """Why a drift check cannot run yet (missing reference, empty prediction log), else None."""
    if not Path(reference_path).exists():
        return f"reference data not found at {reference_path} (generate it with `make data`)"
    if not Path(current_path).exists():
        return f"prediction log not found at {current_path} (no traffic scored yet)"
    n_current = count_rows(current_path)
    if n_current < min_current_rows:
        return f"only {n_current} rows in {current_path}; need >= {min_current_rows} for drift"
    return None


@flow(name="retrain-on-drift", log_prints=True)
def retrain_on_drift(
    reference_path: str,
    current_path: str,
    api_url: str | None = None,
    force: bool = False,
    dataset_kwargs: dict[str, Any] | None = None,
    report_path: str | None = None,
    min_current_rows: int = MIN_CURRENT_ROWS,
) -> dict[str, Any]:
    """Check drift; retrain + promote when needed (or forced); hot-reload the serving API.

    `dataset_kwargs` are forwarded to `run_training_pipeline` (e.g. dataset, data_path,
    n_trials, n_users). Returns a JSON-serialisable summary. When the reference data is
    missing or the prediction log has fewer than `min_current_rows` rows (e.g. a fresh stack),
    the run completes with `skipped` set instead of failing, so a scheduled deployment never
    crash-loops.
    """
    log = _logger()
    reason = skip_reason(reference_path, current_path, min_current_rows)
    if reason is not None:
        log.info("skipping drift check: %s", reason)
        return {"skipped": reason, "should_retrain": False, "retrained": False}
    drift = check_drift(reference_path, current_path, report_path)
    summary: dict[str, Any] = {
        "drift": drift.to_dict(),
        "should_retrain": drift.should_retrain,
        "forced": force,
        "retrained": False,
        "training": None,
        "promoted": False,
        "reloaded": False,
    }

    if not (drift.should_retrain or force):
        log.info("no significant drift; skipping retraining")
        return summary

    training = train_model(dataset_kwargs)
    summary.update(retrained=True, training=training, promoted=bool(training.get("promoted")))

    if not summary["promoted"]:
        log.info("challenger did not beat champion; serving model unchanged")
    elif api_url:
        try:
            summary["reload_response"] = reload_api_model(api_url)
            summary["reloaded"] = True
        except (urllib.error.URLError, OSError) as exc:
            # The new champion is already registered; the API picks it up on next restart.
            log.warning("model promoted but API reload failed: %s", exc)
            summary["reload_error"] = str(exc)
    else:
        log.info("model promoted; no api_url given so the API was not reloaded")
    return summary


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="FraudShield retrain-on-drift flow")
    p.add_argument("--reference", required=True, help="reference parquet/csv/jsonl")
    p.add_argument("--current", required=True, help="current prediction log (jsonl) or parquet")
    p.add_argument("--api-url", default=None, help="serving API base URL for hot reload")
    p.add_argument("--report", default="reports/drift.html", help="Evidently HTML output")
    p.add_argument("--force", action="store_true", help="retrain even without drift")
    p.add_argument(
        "--dataset-kwargs",
        default=None,
        help="JSON dict for run_training_pipeline, e.g. '{\"n_trials\": 20}'",
    )
    p.add_argument(
        "--min-current-rows",
        type=int,
        default=MIN_CURRENT_ROWS,
        help="skip the run while the prediction log has fewer rows than this",
    )
    p.add_argument(
        "--serve",
        action="store_true",
        help="serve as a long-running deployment on --cron (needs PREFECT_API_URL)",
    )
    p.add_argument("--cron", default=HOURLY_CRON, help="schedule for --serve")
    return p.parse_args(argv)


if __name__ == "__main__":
    args = _parse_args()
    params: dict[str, Any] = {
        "reference_path": str(Path(args.reference)),
        "current_path": str(Path(args.current)),
        "api_url": args.api_url,
        "force": args.force,
        "dataset_kwargs": json.loads(args.dataset_kwargs) if args.dataset_kwargs else None,
        "report_path": args.report,
        "min_current_rows": args.min_current_rows,
    }
    if args.serve:
        # Long-running worker-less deployment; trigger ad-hoc runs from the Prefect UI too.
        retrain_on_drift.serve(name="hourly-drift-check", cron=args.cron, parameters=params)
    else:
        print(json.dumps(retrain_on_drift(**params), indent=2, default=str))
