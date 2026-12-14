# Playbook: Card Testing

> Fictional internal document of the FraudShield demo project. Not a real company's policy.

## Pattern description

In card testing, a fraudster checks that stolen card details work with a rapid series of tiny
payments (typically under 5) at merchants the account has never used, seconds to minutes apart.
Once a payment goes through, one or two large purchases follow, often 4 to 15 times the user's
usual amount.

## Key signals

Look for user_txn_count_1h of 3 or more with small amounts (low amount and low
amount_to_avg_ratio) at new merchants (is_new_merchant = 1), very short seconds_since_last_txn,
and type_PAYMENT. The cash-out purchase that follows shows a high amount_to_avg_ratio on top of
the burst. About half of the attacks come from a new device and some from abroad.

## Recommended response

Block the large purchase that follows a testing burst. Tiny test payments on their own have
little monetary value: review them, and block once the burst is confirmed (three or more tiny
payments at new merchants within an hour). Reissue the card after the customer confirms they did
not make the payments.

## Common false positives

Subscription sign-ups and app-store micro-payments can create a burst of small payments. They
usually go to well-known merchants the user has paid before and do not end in a large purchase.
A single small payment at a new merchant is not card testing.
