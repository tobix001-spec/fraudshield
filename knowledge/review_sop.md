# Alert Review SOP

> Fictional internal document of the FraudShield demo project. Not a real company's policy.

## Purpose and scope

This standard operating procedure (SOP) covers how a FraudShield analyst reviews a transaction
that the scoring model flagged (fraud probability at or above the model threshold) or that an
analyst picked for review. The investigation copilot drafts a case report; the analyst owns the
decision. The copilot never blocks, refunds or contacts anyone on its own.

## Step 1: confirm the score and the threshold

Read the model's fraud probability and the decision threshold that was active when the
transaction was scored. Note the model version. A score far above the threshold (for example
above 0.8) is strong evidence on its own; a score just above or just below the threshold is an
ambiguous case and needs the behavioural evidence from steps 2 and 3 before any action.

## Step 2: read the risk signals

Look at the per-feature contributions (TreeSHAP log-odds) for the transaction. Start with the
largest positive contributions: they are the reasons the score is high. Check the matching raw
feature values: amount, amount_to_avg_ratio, is_new_device, is_new_merchant, is_foreign,
is_new_country, user_txn_count_1h, seconds_since_last_txn and the transaction type. Negative
contributions explain what makes the transaction look normal and must also be reported.

## Step 3: compare with the account's history

Pull the account's recent scored transactions. Ask: is this amount normal for this user? Is the
device or merchant new? Did the account suddenly speed up (many transactions within an hour)?
A long, stable history that the transaction fits makes fraud less likely; a burst right before
the transaction makes it more likely.

## Step 4: compare with similar labelled cases

Look up the nearest labelled cases (by feature similarity). If most close neighbours are
confirmed fraud of one pattern, name that pattern as the hypothesis. If neighbours are mostly
legitimate, say so: it is evidence against fraud. Similar cases are supporting evidence only;
they never override a clear account history.

## Step 5: decide and document

Choose one action from the escalation policy decision matrix: block, review or allow. Write a
short summary, list each piece of evidence with the tool and feature it came from, cite the
policy sections you relied on, and state what you are unsure about. Every claim must be
traceable to a tool result. Reports that mention a feature or value that the tools did not
return are rejected.

## Quality bar for case notes

Case notes are read by other analysts, auditors and, for disputes, by the customer support
team. Keep them factual, short and specific. Do not speculate about the identity of the
fraudster. Do not include full card numbers or personal data in notes; transaction ids and
user ids are enough.
