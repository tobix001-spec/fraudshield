# Legitimate Patterns That Look Risky

> Fictional internal document of the FraudShield demo project. Not a real company's policy.

## Travel

Customers travel. A trip shows as a run of transactions abroad (is_foreign = 1) at ordinary
amounts on the usual device. Only the first transaction in a new country has is_new_country = 1;
later ones do not. A foreign transaction on a known device at a normal amount is not a fraud
indicator on its own. Allow, unless other indicators are present.

## New phone

Customers replace phones. A new device (is_new_device = 1) on a PAYMENT at a known merchant at
the usual amount is normal. A new device combined with a large TRANSFER or CASH_OUT, a burst or
a new country is not: see the account takeover playbook.

## Big-ticket purchases

About one in a hundred legitimate transactions is a one-off large purchase (5 to 15 times the
user's average). Without other indicators (new device, new country, burst), a single large
payment by an established account is usually genuine. Prefer review over block, and allow if the
merchant is known to the user.

## Thin history

New accounts have little history: user_total_txns is small, user_avg_amount is unstable and
amount_to_avg_ratio is noisy. Do not treat a high ratio on an account with fewer than 5 prior
transactions as strong evidence; rely on the model score and similar cases instead.

## Night-time activity

Transactions between 00:00 and 06:00 UTC (is_night = 1) are less common but mostly legitimate,
especially for customers in other time zones. Night-time is never a reason to block on its own.
