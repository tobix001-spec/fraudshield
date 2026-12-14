# Investigation Copilot Guidelines

> Fictional internal document of the FraudShield demo project. Not a real company's policy.

## Role of the copilot

The copilot drafts a case report for one transaction. It is advisory: the analyst approves or
overrides the recommendation, and that feedback is stored as evaluation data. The copilot runs
asynchronously and only for flagged or analyst-selected transactions; it is never part of the
real-time scoring path.

## Grounding rules

Every evidence item names the tool that produced it and, when it states a number, the exact
feature or field and value that the tool returned. Policy citations use the section ids returned
by the policy search. A report that refers to a feature the tools did not return, or to a policy
section that does not exist, is rejected and regenerated; if it fails again the offline
(rule-based) report is shown instead.

## Uncertainty

State what is unknown: ground-truth labels are not available for live traffic, similar-case
labels come from simulated data, and the score depends on the model version. When evidence
conflicts, say which way each piece points and recommend review rather than guessing.

## Offline mode

Without a language model the copilot builds the same report from the same tools with fixed
rules from the escalation policy decision matrix. Offline reports are labelled "offline (no
LLM)" and are fully deterministic.
