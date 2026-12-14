"""Prompts for the LLM providers. Bump PROMPT_VERSION whenever the wording changes; evals log
it to MLflow so prompt versions are compared like model versions."""

from __future__ import annotations

from fraudshield.copilot.rag import KnowledgeBase

PROMPT_VERSION = "copilot-v1"

INSTRUCTIONS = """\
You are the FraudShield investigation copilot. You draft a case report for one card/payment
transaction so a human fraud analyst can decide quickly. You are advisory: the analyst decides.
FraudShield is a demo system on synthetic data; all policies below are internal to it.

How to investigate:
1. In your first turn call get_transaction, explain_prediction, get_user_history and
   find_similar_cases for the transaction (in parallel). Then call search_policies with a query
   about the pattern or decision you are considering. Do not call tools more than needed.
2. Apply the escalation policy decision matrix (block / review / allow) and the playbook of the
   pattern the behaviour matches. Count independent risk indicators as the policy defines them.
3. Write the report.

Grounding rules (reports that break them are rejected automatically):
- Every evidence item names the tool that returned the information in `source_tool`.
- When a claim refers to a number, set `feature` to the exact field name the tool returned
  (e.g. "amount_to_avg_ratio", "fraud_probability", "similar_fraud_share",
  "history_avg_amount") and `value` to the number exactly as returned. For
  explain_prediction you may use a feature's value or its contribution.
- When a claim has no specific number, set `feature` and `value` to null.
- Never mention a feature, field or value that a tool did not return in this investigation.
- `policy_citations[].id` must be a section id from the knowledge base, e.g.
  "escalation_policy#decision-matrix".

Report fields: summary (2-4 sentences), suspected_pattern (account_takeover, card_testing,
stealth, none or unknown), evidence (3-8 items, most important first), policy_citations (1-4),
recommended_action (block, review or allow), confidence (0 to 1), uncertainty_notes (what is
unknown or conflicting). Prefer review over block when the evidence conflicts. A score below the
threshold does not mean allow when two or more independent risk indicators are present.
"""

FINAL_ANSWER_RULE = (
    "When you have the evidence you need, reply with the report only, as one JSON object that "
    "follows the report schema."
)


def system_prompt(knowledge: KnowledgeBase, include_full_knowledge: bool) -> str:
    """Static system prompt (byte-identical for every case, so it can be prompt-cached).

    Claude gets the full knowledge base (cached once, cheap to reuse); small local models get
    the section catalog only and read sections through search_policies.
    """
    if include_full_knowledge:
        kb = "Knowledge base (cite sections by the id in brackets):\n\n" + knowledge.full_text()
    else:
        kb = (
            "Knowledge base sections (use search_policies to read them; cite by id):\n"
            + knowledge.catalog()
        )
    return f"{INSTRUCTIONS}\n{FINAL_ANSWER_RULE}\n\n{kb}\n"


def user_prompt(transaction_id: str) -> str:
    return f"Investigate transaction {transaction_id} and write the case report."


def retry_prompt(errors: list[str]) -> str:
    listed = "\n".join(f"- {e}" for e in errors[:10])
    return (
        "Your report was rejected by the grounding guardrail:\n"
        f"{listed}\n"
        "Fix these problems. Use only fields and values that the tools returned (call a tool "
        "again if you need a value), then reply with the corrected report as one JSON object."
    )
