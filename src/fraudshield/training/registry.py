"""MLflow Model Registry helpers: registration and champion/challenger promotion.

Every registered version carries a ``pr_auc`` tag (test-window PR-AUC). The ``champion`` alias
moves to a new version only if it is at least as good as the current champion, within a small
tolerance. Serving resolves ``models:/<name>@champion``.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from typing import Any

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from fraudshield.config import get_settings

logger = logging.getLogger(__name__)

PR_AUC_TAG = "pr_auc"
PROMOTION_TOLERANCE = 0.002


def _ensure_registered_model(client: MlflowClient, model_name: str) -> None:
    try:
        client.get_registered_model(model_name)
    except MlflowException:
        client.create_registered_model(
            model_name, description="FraudShield real-time fraud classifier"
        )


def get_champion_info(
    client: MlflowClient | None = None,
    model_name: str | None = None,
    alias: str | None = None,
) -> dict[str, Any] | None:
    """Return ``{version, run_id, pr_auc, source, tags}`` of the current champion, or None."""
    s = get_settings()
    client = client or MlflowClient(tracking_uri=s.mlflow_tracking_uri)
    model_name = model_name or s.registered_model_name
    alias = alias or s.champion_alias
    try:
        mv = client.get_model_version_by_alias(model_name, alias)
    except MlflowException:
        return None
    raw = mv.tags.get(PR_AUC_TAG)
    return {
        "version": str(mv.version),
        "run_id": mv.run_id,
        "pr_auc": float(raw) if raw is not None else None,
        "source": mv.source,
        "tags": dict(mv.tags),
    }


def should_promote(
    new_pr_auc: float, champion_pr_auc: float | None, tolerance: float = PROMOTION_TOLERANCE
) -> bool:
    """Champion/challenger rule: promote if no (scored) champion or new >= champion - tol."""
    if new_pr_auc is None or math.isnan(new_pr_auc):
        return False
    if champion_pr_auc is None or math.isnan(champion_pr_auc):
        return True
    return new_pr_auc >= champion_pr_auc - tolerance


def logged_model_id(model_uri: str | None) -> str | None:
    """`models:/m-abc` (an MLflow 3 LoggedModel URI) -> `m-abc`; other URIs -> None."""
    if model_uri and model_uri.startswith("models:/m-") and "/" not in model_uri[len("models:/") :]:
        return model_uri[len("models:/") :]
    return None


def register_and_maybe_promote(
    run_id: str,
    metrics: dict[str, float],
    client: MlflowClient,
    model_name: str,
    alias: str = "champion",
    *,
    model_uri: str | None = None,
    promote: bool = True,
    champion_pr_auc: float | None = None,
    tolerance: float = PROMOTION_TOLERANCE,
    before_promote: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Register the run's model as a new version and move ``alias`` to it if it wins.

    Args:
        run_id: MLflow run that produced the model (also holds the ``bundle/`` artifacts).
        metrics: test metrics; ``metrics["pr_auc"]`` drives promotion.
        model_uri: source of the model files. In MLflow 3 use the ``ModelInfo.model_uri``
            returned by ``log_model`` (``models:/m-...``); defaults to ``runs:/<run_id>/model``.
        promote: if False, only register (never touch the alias).
        champion_pr_auc: champion score to compare against. Pass the champion re-scored on the
            *same* test window when available; ``None`` falls back to the champion's tag.
        before_promote: called with the new version string after registration and before the
            alias moves (training uses it to upload the serving bundle, so ``@champion`` never
            points at a run without ``bundle/``).

    Returns:
        ``{model_version, promoted, champion_version, champion_pr_auc, previous_champion}``.
    """
    new_pr_auc = float(metrics["pr_auc"])
    _ensure_registered_model(client, model_name)
    previous = get_champion_info(client, model_name, alias)

    tags = {PR_AUC_TAG: f"{new_pr_auc:.6f}"}
    for key in ("roc_auc", "recall_at_fpr_1pct", "money_saved", "threshold"):
        if key in metrics:
            tags[key] = f"{float(metrics[key]):.6f}"
    source = model_uri or f"runs:/{run_id}/model"
    mv = client.create_model_version(
        name=model_name,
        source=source,
        run_id=run_id,
        tags=tags,
        # A remote tracking server (docker compose) rejects a `models:/m-...` source unless the
        # logged model's id is passed too; a local sqlite store accepts either.
        model_id=logged_model_id(source),
    )
    version = str(mv.version)
    if before_promote is not None:
        before_promote(version)

    if champion_pr_auc is None and previous is not None:
        champion_pr_auc = previous["pr_auc"]

    promoted = False
    if promote and should_promote(new_pr_auc, champion_pr_auc, tolerance):
        client.set_registered_model_alias(model_name, alias, version)
        promoted = True
        logger.info(
            "Promoted %s v%s to @%s (pr_auc=%.4f, champion was %s)",
            model_name,
            version,
            alias,
            new_pr_auc,
            champion_pr_auc,
        )
    else:
        logger.info(
            "Kept champion (%s); challenger v%s pr_auc=%.4f vs champion %s",
            previous and previous["version"],
            version,
            new_pr_auc,
            champion_pr_auc,
        )
    client.set_model_version_tag(model_name, version, "promoted", str(promoted).lower())

    return {
        "model_version": version,
        "promoted": promoted,
        "champion_version": version if promoted else (previous and previous["version"]),
        "champion_pr_auc": champion_pr_auc,
        "previous_champion": previous,
    }
