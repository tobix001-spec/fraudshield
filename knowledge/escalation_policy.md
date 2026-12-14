# Escalation Policy and Decision Matrix

> Fictional internal document of the FraudShield demo project. Not a real company's policy.

## Actions

There are three actions. **block**: stop the transaction and freeze outgoing transfers on the
account until the customer is verified. **review**: hold the transaction for a human analyst
(target response time 4 hours) and let low-risk activity continue. **allow**: release the
transaction; no customer impact. A block is the most expensive action for a legitimate customer,
so it needs strong, consistent evidence.

## Decision matrix

Block when the model score is high (at least 0.8, or above the threshold together with
confirmed similar fraud cases) and the behaviour matches a known attack pattern such as account
takeover or card testing. Review when the score is above the threshold but the behavioural
evidence is mixed, or when the score is below the threshold but two or more independent risk
indicators are present (for example a new merchant plus an amount several times the user's
average, or similar labelled cases that are mostly fraud). Allow when the score is below the
threshold and the account history explains the transaction (known device, known merchant or
country, amount in the usual range).

## Independent risk indicators

Count each of these once: new device (is_new_device = 1); new merchant (is_new_merchant = 1)
together with an amount at least 1.5 times the user's average; transaction abroad
(is_foreign = 1) in a country never used before (is_new_country = 1); a burst of three or more
transactions in the last hour (user_txn_count_1h >= 3); a money-movement type (TRANSFER or
CASH_OUT) at least twice the user's average amount; similar labelled cases that are at least
half fraud. Night-time activity alone is not an indicator; it is common for legitimate users.

## Escalation to the fraud lead

Escalate to the on-call fraud lead when the total amount blocked for one account in 24 hours
is above 2,000, when an attack appears to target several accounts at once (same merchant or
device across users), or when the model and the analyst strongly disagree (score above 0.9 but
the analyst wants to allow, or score below 0.05 but the analyst wants to block). Disagreements
are also logged as feedback so they become evaluation data for the next model.

## Service levels

Blocks must be confirmed or released by an analyst within 1 hour. Reviews must be decided within
4 hours. Allowed alerts are sampled (5 percent) for quality assurance the next working day.
