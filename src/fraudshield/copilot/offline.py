"""Offline provider: a deterministic, rule-based case report from the same tools (no LLM).

The rules implement the knowledge base's escalation-policy decision matrix and the pattern
playbooks, so the offline report is useful on its own and is also the fallback whenever an LLM
report fails the guardrail.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from fraudshield.copilot.schemas import CaseReportBody, EvidenceItem, PolicyCitation
from fraudshield.copilot.tools import ToolBox, ToolError

OFFLINE_LABEL = "offline (no LLM)"
HIGH_SCORE = 0.8
THIN_HISTORY_TXNS = 5
SIMILAR_K = 10

PATTERN_PLAYBOOK = {
    "account_takeover": "playbook_account_takeover#recommended-response",
    "card_testing": "playbook_card_testing#recommended-response",
    "stealth": "playbook_stealth_fraud#recommended-response",
}
PATTERN_QUERY = {
    "account_takeover": "account takeover new device transfer cash out burst",
    "card_testing": "card testing burst tiny payments new merchants",
    "stealth": "stealth fraud new merchant moderately high payment known device",
    "none": "legitimate travel new phone big-ticket purchase false positive",
}
PATTERN_NAMES = {
    "account_takeover": "account takeover",
    "card_testing": "card testing",
    "stealth": "stealth fraud",
    "none": "no known fraud pattern",
}


@dataclass
class Indicator:
    name: str
    claim: str
    feature: str
    value: float


def _f(features: dict[str, float], name: str) -> float:
    return float(features.get(name, 0.0))


def risk_indicators(features: dict[str, float], similar_share: float | None) -> list[Indicator]:
    """Independent risk indicators of the escalation policy (each counted once)."""
    ratio = _f(features, "amount_to_avg_ratio")
    thin = _f(features, "user_total_txns") < THIN_HISTORY_TXNS  # ratios are noisy then
    out: list[Indicator] = []
    if _f(features, "is_new_device"):
        out.append(Indicator("new_device", "Device never used by this account", "is_new_device", 1))
    if _f(features, "is_new_merchant") and ratio >= 1.5 and not thin:
        out.append(
            Indicator(
                "new_merchant_high_amount",
                f"New merchant with an amount {ratio:.1f}x the user's average",
                "amount_to_avg_ratio",
                ratio,
            )
        )
    if _f(features, "is_foreign") and _f(features, "is_new_country"):
        out.append(
            Indicator(
                "new_country", "First transaction from this foreign country", "is_new_country", 1
            )
        )
    if _f(features, "user_txn_count_1h") >= 3:
        n = _f(features, "user_txn_count_1h")
        out.append(
            Indicator(
                "burst",
                f"Burst: {n:.0f} earlier transactions in the last hour",
                "user_txn_count_1h",
                n,
            )
        )
    money_move = _f(features, "type_TRANSFER") or _f(features, "type_CASH_OUT")
    if money_move and ratio >= 2 and not thin:
        out.append(
            Indicator(
                "money_movement",
                f"TRANSFER/CASH_OUT at {ratio:.1f}x the user's average amount",
                "amount_to_avg_ratio",
                ratio,
            )
        )
    if similar_share is not None and similar_share >= 0.5:
        out.append(
            Indicator(
                "similar_fraud",
                f"{similar_share:.0%} of the most similar labelled cases are fraud",
                "similar_fraud_share",
                similar_share,
            )
        )
    return out


def in_burst(features: dict[str, float]) -> bool:
    return _f(features, "user_txn_count_1h") >= 1


def pattern_hypothesis(features: dict[str, float]) -> str:
    """Which playbook the behaviour matches (none if no pattern fits)."""
    ratio = _f(features, "amount_to_avg_ratio")
    new_device = bool(_f(features, "is_new_device"))
    money_move = bool(_f(features, "type_TRANSFER") or _f(features, "type_CASH_OUT"))
    payment = bool(_f(features, "type_PAYMENT"))
    if new_device and money_move and (ratio >= 2 or _f(features, "is_foreign")):
        return "account_takeover"
    # Later txns of an ATO burst: the fraudster's device is no longer "new" (see playbook).
    if money_move and ratio >= 2 and (_f(features, "is_foreign") or in_burst(features)):
        return "account_takeover"
    if payment and _f(features, "user_txn_count_1h") >= 3 and _f(features, "is_new_merchant"):
        return "card_testing"
    if (
        payment
        and _f(features, "is_new_merchant")
        and 1.5 <= ratio <= 4.5
        and not new_device
        and not _f(features, "is_foreign")
        and _f(features, "user_total_txns") >= THIN_HISTORY_TXNS
    ):
        return "stealth"
    return "none"


def decide(
    p: float, threshold: float, pattern: str, n_indicators: int, similar_share: float | None
) -> str:
    """The escalation-policy decision matrix."""
    share = similar_share or 0.0
    strong = p >= max(HIGH_SCORE, threshold) or (p >= threshold and share >= 0.5)
    if strong and pattern in ("account_takeover", "card_testing"):
        return "block"
    # The stealth playbook: review (never allow) a new merchant + elevated amount pattern,
    # because the model usually scores these below the threshold.
    if p >= threshold or n_indicators >= 2 or pattern == "stealth":
        return "review"
    return "allow"


def offline_report(toolbox: ToolBox, transaction_id: str) -> CaseReportBody:
    """Build the report from the tools (raises ToolError if the transaction is unknown)."""
    txn = toolbox.call("get_transaction", {"transaction_id": transaction_id})
    if "error" in txn:
        raise ToolError(txn["error"])
    features: dict[str, float] = txn["features"]
    p, thr = float(txn["fraud_probability"]), float(txn["threshold"])
    expl = toolbox.call("explain_prediction", {"transaction_id": transaction_id, "top_k": 5})
    hist = toolbox.call("get_user_history", {"transaction_id": transaction_id, "limit": 10})
    sim = toolbox.call("find_similar_cases", {"transaction_id": transaction_id, "k": SIMILAR_K})
    share = None if "error" in sim else float(sim["similar_fraud_share"])

    pattern = pattern_hypothesis(features)
    indicators = risk_indicators(features, share)
    action = decide(p, thr, pattern, len(indicators), share)
    policies = toolbox.call(
        "search_policies", {"query": f"{PATTERN_QUERY[pattern]} {action}", "top_k": 3}
    )

    side = "above" if p >= thr else "below"
    evidence = [
        EvidenceItem(
            claim=f"Model score {p:.3f} is {side} the decision threshold {thr:.3f}",
            source_tool="get_transaction",
            feature="fraud_probability",
            value=p,
        )
    ]
    evidence += [
        EvidenceItem(
            claim=ind.claim,
            source_tool="find_similar_cases" if ind.name == "similar_fraud" else "get_transaction",
            feature=ind.feature,
            value=ind.value,
        )
        for ind in indicators
    ]
    if "error" not in expl:
        for row in expl["contributions"][:3]:
            direction = "towards fraud" if row["contribution"] > 0 else "towards legitimate"
            evidence.append(
                EvidenceItem(
                    claim=(
                        f"{row['label']} = {row['value']:g} pushes the score {direction} "
                        f"({row['contribution']:+.2f} log-odds)"
                    ),
                    source_tool="explain_prediction",
                    feature=row["feature"],
                    value=row["contribution"],
                )
            )
    if "error" not in hist and hist["history_count"]:
        evidence.append(
            EvidenceItem(
                claim=(
                    f"{hist['history_count']:.0f} earlier logged transactions, average amount "
                    f"{hist['history_avg_amount']:.2f}, {hist['history_flagged_count']:.0f} flagged"
                ),
                source_tool="get_user_history",
                feature="history_avg_amount",
                value=hist["history_avg_amount"],
            )
        )

    citations = [PolicyCitation(id="escalation_policy#decision-matrix", reason="action rules")]
    if pattern in PATTERN_PLAYBOOK:
        citations.append(PolicyCitation(id=PATTERN_PLAYBOOK[pattern], reason="pattern playbook"))
    for hit in [] if "error" in policies else policies["results"]:
        if all(c.id != hit["id"] for c in citations) and len(citations) < 4:
            citations.append(PolicyCitation(id=hit["id"], reason="retrieved for this case"))

    notes = _uncertainty(features, hist, sim, share, pattern, p, thr)
    summary = (
        f"{txn['txn_type']} of {features.get('amount', 0.0):.2f} scored {p:.3f} "
        f"(threshold {thr:.3f}, {'flagged' if txn['flagged'] else 'not flagged'}). "
        f"Behaviour matches {PATTERN_NAMES[pattern]}; {len(indicators)} independent risk "
        f"indicator(s). Recommended action: {action}."
    )
    return CaseReportBody(
        summary=summary,
        suspected_pattern=pattern,  # type: ignore[arg-type]
        evidence=evidence,
        policy_citations=citations,
        recommended_action=action,  # type: ignore[arg-type]
        confidence=_confidence(action, p, len(indicators)),
        uncertainty_notes=notes,
    )


def _confidence(action: str, p: float, n_indicators: int) -> float:
    if action == "block":
        c = 0.6 + 0.35 * p
    elif action == "allow":
        c = 0.6 + 0.35 * (1.0 - p) - 0.1 * n_indicators
    else:
        c = 0.5
    return round(min(max(c, 0.3), 0.95), 3)


def _uncertainty(
    features: dict[str, float],
    hist: dict[str, Any],
    sim: dict[str, Any],
    share: float | None,
    pattern: str,
    p: float,
    thr: float,
) -> list[str]:
    notes = ["Rule-based report (offline, no LLM): fixed escalation-policy rules, no judgement."]
    if abs(p - thr) < 0.1:
        notes.append("Score is close to the threshold; small feature changes could flip it.")
    if _f(features, "user_total_txns") < THIN_HISTORY_TXNS:
        notes.append("Thin account history: amount ratios are unreliable.")
    if "error" in hist or not hist.get("history_count"):
        notes.append("No earlier transactions of this account are in the prediction log.")
    if "error" in sim:
        notes.append("Similar-case lookup unavailable.")
    elif share is not None and pattern == "none" and share >= 0.5:
        notes.append("Similar cases are mostly fraud but no playbook pattern matches.")
    notes.append("Similar-case labels come from simulated data; live traffic has no labels.")
    return notes
