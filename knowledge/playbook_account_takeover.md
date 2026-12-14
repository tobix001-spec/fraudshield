# Playbook: Account Takeover

> Fictional internal document of the FraudShield demo project. Not a real company's policy.

## Pattern description

In an account takeover (ATO) a fraudster gains access to a customer's account and moves money
out quickly. In FraudShield data this appears as a burst of two to six large TRANSFER or
CASH_OUT transactions, minutes apart, from a device the account has never used, often from a
foreign country.

## Key signals

The strongest signals are: is_new_device = 1 on a money-movement type (type_TRANSFER or
type_CASH_OUT); amount_to_avg_ratio well above 2 (ATO amounts are typically 2 to 12 times the
user's usual spend); a short seconds_since_last_txn and a rising user_txn_count_1h as the burst
continues; and is_foreign = 1 with is_new_country = 1 in most cases. The first transaction of
the burst has the least history signal; later ones show the burst clearly. Note that only the
first transaction of the burst has is_new_device = 1: the fraudster's device is already known
to the account from then on, so later transactions show a large TRANSFER or CASH_OUT with a
transaction in the previous hour (user_txn_count_1h >= 1), usually at a new merchant or abroad.

## Recommended response

Block the transaction and freeze outgoing transfers when the score is high and at least two ATO
signals are present. Contact the customer through the verified channel on file (never through
contact details supplied in the session). Reset credentials and revoke the new device's sessions
after the customer confirms the takeover.

## Common false positives

A legitimate customer who just bought a new phone and makes a rent transfer can look similar.
Differences: the legitimate transfer usually goes to a known merchant or payee, happens in the
home country, is not part of a burst, and the amount is in line with past large transfers.
When only the new-device signal is present, prefer review over block.
