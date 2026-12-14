# Playbook: Stealth Fraud

> Fictional internal document of the FraudShield demo project. Not a real company's policy.

## Pattern description

Stealth fraud is the hardest pattern: one or two moderately high PAYMENT transactions (about
1.5 to 4 times the user's usual amount) at merchants the account has not used before, made from
a device the account already knows, in the home country. Nothing about the device or location is
unusual, so the model score is often below the threshold. It is the main known weakness of the
current FraudShield model.

## Key signals

Look for is_new_merchant = 1 together with amount_to_avg_ratio between about 1.5 and 4 on a
type_PAYMENT transaction, while is_new_device = 0 and is_foreign = 0. The signals are weak on
their own; similar labelled cases and the account's history carry most of the weight. A
known device does not prove the customer made the payment (the device may be shared or
compromised).

## Recommended response

Because the model often scores these below the threshold, the copilot should recommend review,
not allow, when a new merchant and an elevated amount appear together and similar labelled cases
include stealth fraud. Do not block on these signals alone: the false-positive cost is high. If
the customer confirms the payment, allow and record the feedback.

## Why this matters for the model

Missed stealth fraud is collected through analyst feedback and chargebacks and used as training
data for the next model version. Candidate features under study include merchant popularity and
amount relative to the user's own percentile, so analyst overrides on these cases are
especially valuable.
