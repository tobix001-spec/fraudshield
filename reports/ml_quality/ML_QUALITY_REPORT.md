# FraudShield: ML Quality Report (workstream D)

Scope: (1) the LightGBM collapse, (2) mypy, (3) the stealth-fraud weakness, (4) a fair A/B of the
old (v1, 22) and new (v2, 27) feature sets. All numbers below are real runs on synthetic data
(`generate_transactions(n_users=5000, days=60, seed=42)`, 606,862 txns, 0.14% fraud), using the
pipeline's time split (70/15/15; test = the last ~9 days, 91,030 txns, **134 fraud cases**).
With 134 positives (only **11 stealth**), test metrics have wide confidence intervals; where it
matters, an independent fraud-heavier dataset (seed 43, `victim_rate=0.3`, 614,916 txns,
6,536 fraud incl. **471 stealth**) is used as a second evaluation set.

Reproduce (scripts in `scripts/ml_quality/`, data and logs land in the git-ignored `data/`):

```
python scripts/ml_quality/prepare_data.py --tag new
python scripts/ml_quality/prepare_data.py --tag extra --seed 43 --victim-rate 0.3 --out data/ml_quality/extra
python scripts/ml_quality/stealth_analysis.py data/ml_quality/new.parquet
python scripts/ml_quality/stealth_ceiling.py data/ml_quality/extra/extra.parquet
python scripts/ml_quality/ab_compare.py --n-trials 30
```

## 1. LightGBM collapse (test PR-AUC 0.0068): root cause and fix

**Symptom.** Untuned LightGBM: val PR-AUC 0.007, test 0.0068, i.e. close to random (0.0015).

**Diagnosis (same data, `scripts` reproduction).**

| | max abs. leaf value | max abs. raw score (test) | distinct test probabilities | test PR-AUC |
|---|---|---|---|---|
| old params | ~4,000,000 (tree 3) | 6,339,379 | **16** | 0.0068 |

Validation PR-AUC peaked at 0.58 after ~50 trees and then fell. Probabilities saturated to
exactly 0 or 1 (15% of test rows had p > 0.999), so the ranking, and PR-AUC with it, was gone.

**Root cause: numerical divergence of the Newton leaf values.** LightGBM sets a leaf to
`-G / (H + reg_lambda)`. Its defaults are `reg_lambda = 0` and `min_child_weight = 1e-3`, and we
passed the full `scale_pos_weight = neg/pos ≈ 725`. After a few trees the confident negatives'
hessians `p(1-p)` underflow to ~0, while a single up-weighted positive in a leaf contributes a
gradient ~725, so `G/H` explodes. XGBoost escaped only because its defaults are
`reg_lambda = 1, min_child_weight = 1`. Not a dtype or feature-order bug, not early stopping.

| variant (untuned, 400 trees) | val PR-AUC | test PR-AUC | max abs. raw |
|---|---|---|---|
| as before | 0.007 | 0.0068 | 6.3e6 |
| + reg_lambda=1 | 0.484 | 0.403 | 3,718 |
| + min_child_weight=1 | 0.172 | 0.153 | 4,285 |
| + both | 0.535 | 0.410 | 1,712 |
| sqrt(neg/pos) weight only | 0.241 | 0.223 | 1.0e6 |
| **sqrt weight + reg_lambda=1 + min_child_weight=1 (shipped)** | **0.915** | **0.890** | 38.6 |
| no weight + both | 0.927 | 0.902 | 18.0 |

**Fix** (`training/tune.py: lgbm_base_params`): `reg_lambda=1`, `min_child_weight=1`,
`scale_pos_weight = sqrt(neg/pos)`. Optuna now keeps the floor (`reg_lambda` 0.1-10,
`min_child_weight` 0.5-20) and searches `scale_pos_weight` in [1, neg/pos] on a log scale; it
settles at 1.1-1.5. Heavy re-weighting buys nothing here: PR-AUC is a ranking metric and the
threshold is chosen on validation. XGBoost keeps the full ratio (stable, unchanged champion
recipe). **Regression test:** `tests/test_training_lgbm_stability.py` reproduces the
divergence with the old parameters on small synthetic data, then checks that the untuned and
tuned candidates keep raw scores below 100, produce over 1,000 distinct probabilities and rank far better than random.

**Side effect:** tuned LightGBM now beats XGBoost on validation and is the selected model in both
A/B arms (v1 test PR-AUC 0.905, compared with 0.885 for the current XGBoost champion on the same window).

## 2. mypy

`mypy src`: **0 issues in 28 files** (was 27 in 3 files). `ArrayLike` in `evaluate.py` is now a
real `TypeAlias` (22 cascading errors), `predict_proba` output is wrapped in `np.asarray` (the
lightgbm stubs type it as `ndarray | list`), and the `pydantic.mypy` plugin is enabled so pydantic
models with positional `Field(20.0, ...)` defaults type-check (`serving/live.py` untouched). No
`type: ignore` was added. The CI mypy job is now blocking (`continue-on-error` removed).

## 3. Why stealth fraud is missed

How the generator makes stealth fraud: 1-2 PAYMENTs at 1.5-4x the user's *median* amount, at a
popularity-weighted merchant, from a known device, home country, at a uniformly random time.
That is 62 of 869 fraud txns (7%) and 4.9% of fraud dollars; mean amount $111.

**Test window, v1 champion recipe (XGBoost, $-optimal threshold 0.384): stealth recall 0/11**
(account takeover 98%, card testing 84%). Median stealth score 0.001, versus 0.000 for legit.

Feature means on the test window:

| feature | stealth (11) | all legit (90,896) | legit PAYMENT @ new merchant (7,022) | legit "big" (ratio at least 1.5, 15,778) |
|---|---|---|---|---|
| amount_to_avg_ratio | 1.78 | 1.03 | 1.07 | 3.10 |
| is_new_merchant | 0.82 | 0.14 | 1.00 | 0.15 |
| is_new_device | 0.09 | 0.002 | 0.004 | 0.002 |
| is_foreign | 0.00 | 0.004 | 0.004 | 0.004 |
| is_night (00-06 UTC) | 0.27 | 0.034 | 0.034 | 0.035 |
| amount_log_zscore (v2) | 1.09 | 0.00 | 0.05 | 1.55 |
| amount_to_max_ratio (v2) | 0.37 | 0.13 | 0.14 | 0.40 |
| merchant_txn_share (v2) | 0.002 | 0.082 | 0.000 | 0.080 |
| txn_type_share (v2) | 0.58 | 0.36 | 0.55 | 0.36 |
| merchant_global_share (v2) | 0.009 | 0.004 | 0.002 | 0.004 |

Reading:
* **Amount is not unusual.** The user's average is a lognormal mean (about 1.5x the median), so
  stealth's "1.5-4x the median" is only **1.0-2.7x the average** (median 1.9x). 17% of all
  legit txns are at least 1.5x the user's average, and legit "big" purchases are *more* extreme
  (3.1x, z = 1.55) than stealth (1.8x, z = 1.09). The per-user z-score measures this
  precisely and confirms it: stealth sits at about +1 sigma, where a sixth of legit traffic is.
* **"New merchant" is common.** 15% of legit txns go to a non-favourite merchant, drawn from the
  same popularity distribution as stealth's merchant, so merchant popularity carries no signal
  (0.009 vs 0.002-0.004 is noise from 11 rows).
* **Device and country are deliberately clean.**
* **Inside the stealth box** (PAYMENT, new merchant, known device, home, amount ratio inside
  stealth's 10-90% range) there are 7 of 11 stealth txns and **2,943 legit txns**: about 0.24%
  precision before any other signal. The only strong residual signals are time of day (27% of
  stealth at night vs 3.4% of legit, because the attack time is uniform) and long gaps since
  the previous txn. Victims are chosen per user, not per txn, so low-activity users are over-represented.
  Both are generator artefacts, not behaviour a real fraudster would show.

**Separability ceiling.** A *dedicated* stealth-vs-legit LightGBM on the independent set (137
stealth in its test window, prevalence 0.075%) gets PR-AUC 0.089 with v1 features (0.061 with
v2): precision 25% at 10% recall, 16% at 30%, 5.6% at 50%. At the main dataset's stealth
prevalence (0.012%, about 6x lower) that is roughly 4% / 3% / 1% precision. Catching a $111
stealth txn pays for at most about 22 reviews at $5, so the **break-even precision is about 4.3%**.
Flagging stealth is therefore barely worth it at the low-recall end and loses money beyond. The
$-optimal threshold leaves stealth alone, and that is the *correct* business decision on this data.

## 4. New features (v2), all parity-safe

Each is computed online from strictly-past data by the same `FeatureComputer` code offline
and online. Parity tests (in-memory and fakeredis) still match the offline builder to 1e-9.

| feature | definition | state |
|---|---|---|
| `amount_log_zscore` | `(log1p(amount) - mean) / max(std, 0.1)` over the user's past log-amounts, clipped to +-20; 0 until 2 observations | Welford `n_log_amt`, `log_amt_mean`, `log_amt_m2` in `UserState` |
| `amount_to_max_ratio` | `amount / max past amount` (1.0 with no history) | `max_amount` |
| `merchant_txn_share` | share of the user's past txns at this merchant | `merchant_counts` (keys follow the capped `merchants` list) |
| `txn_type_share` | share of the user's past txns with this type (type-mix deviation) | `type_counts` |
| `merchant_global_share` | this merchant's share of all past txns, all users | global counters: Redis `fs:merchant:<id>` + `fs:merchants:total` (atomic INCR in MULTI), in-memory dict; optional `store.incr_merchant()` capability |

Backward compatibility: pre-v2 `UserState` JSON loads. `merchant_counts` is backfilled to 1 per
known merchant, `max_amount` comes from the 24 h window, and the z-score restarts at 0 until 2
new txns. Unknown future keys are ignored.

## 5. Fair A/B on identical data

Same rows (v1 columns are bit-identical in both builds), same split, seeds and selection rule as
`train_evaluate_register`. Candidates: LR, LightGBM, XGBoost and Optuna LightGBM (**exactly 30
trials each**, no timeout). Selection uses validation PR-AUC; the threshold is $-optimal on
validation; metrics come from the test window.

| test window (91,030 txns, 134 fraud) | **v1 (22 feats)** | **v2 (27 feats)** |
|---|---|---|
| selected model | LightGBM (tuned) | LightGBM (tuned) |
| PR-AUC | 0.9048 | **0.9073** |
| ROC-AUC | 0.9948 | 0.9970 |
| recall @ 1% FPR | 0.925 | **0.940** |
| threshold (val $-optimal) | 0.103 | 0.076 |
| precision / recall @ threshold | **0.934** / 0.843 | 0.873 / **0.873** |
| alerts (TP + FP) | 121 (113 + 8) | 134 (117 + 17) |
| % fraud $ caught | 94.9% | 95.0% |
| **$ saved** | **$19,793** | $19,779 |
| recall: account takeover (54) | 0.944 | 0.963 |
| recall: card testing (69) | 0.899 | 0.942 |
| recall: **stealth (11)** | **0.000** | **0.000** |
| stealth recall at the 1%-FPR point | 0.09 (1/11) | 0.18 (2/11) |

Paired bootstrap of the test PR-AUC difference (v2 minus v1, 500 resamples): **+0.002, 95% CI
[-0.011, +0.017]**, v2 better in 63% of resamples, so **not significant**.

Same two models on the independent set (seed 43, 6,536 fraud, shipped thresholds):

| | v1 | v2 |
|---|---|---|
| PR-AUC | 0.937 | **0.942** |
| recall: account takeover (2,902) | 0.900 | **0.926** |
| recall: card testing (3,163) | 0.928 | **0.942** |
| recall: stealth (471) @ shipped threshold | 0.030 | 0.038 |
| recall: stealth @ 1% FPR | **0.350** | 0.272 |
| recall: all fraud | 0.851 | **0.870** |

Candidate table (test PR-AUC): v1 LR 0.670, LGBM 0.890, XGB 0.885, LGBM-tuned 0.905. v2 LR
0.577, LGBM 0.886, XGB 0.900, LGBM-tuned 0.907.

## 6. Verdict

* **The LightGBM fix is the real win.** With v1 features it lifts the best model from
  0.885 (XGBoost champion) to 0.905 test PR-AUC on the same window.
* **The v2 features did not fix stealth.** Stealth recall at the shipped threshold is 0/11
  on test and 3-4% on 471 independent cases for both feature sets. At the 1% FPR point v2 is
  slightly worse on stealth (27% vs 35%). The analysis above explains why: as generated,
  stealth is statistically close to legit "new merchant, above-median amount" spend, and the
  few separating cues (night, long gaps) are already in v1.
* **v2 is a small, consistent gain on the other patterns**: account takeover +2-3 pts, card
  testing +1-4 pts, all-fraud recall +2-3 pts, recall@1%FPR +1.5 pts. Dollars saved are equal
  because v2's lower threshold buys recall with more false positives. The test PR-AUC gain is
  within noise.
* **Champion decision:** v2 tuned LightGBM passes the champion/challenger rule against the
  current XGBoost champion (0.907 vs 0.885 on the same window) and is recommended. Promoting v1
  tuned LightGBM is not an option once this branch is merged, because the serving bundle must
  match `FEATURE_NAMES`. If the Lead prefers to keep the 22-feature contract, merge only the
  LightGBM fix and mypy commits and retrain. That captures most of the gain (0.905).
* **Honest limitation:** stealth fraud as generated cannot be caught profitably. Do not claim
  improved stealth recall. Better stealth detection needs signals the generator does not
  model (merchant risk or category, chargeback feedback, device/session telemetry, payee-level
  graph features).

## 7. End-to-end pipeline run (v2)

`python -m fraudshield.training.train --dataset synthetic --n-users 5000 --days 60 --seed 42
--n-trials 30` used an isolated MLflow sqlite and artifacts directory in the worktree. It
reproduces the v2 A/B arm exactly, because training is deterministic:

| model | val PR-AUC | test PR-AUC | test recall@1%FPR | test $ saved |
|---|---|---|---|---|
| logreg (baseline) | 0.700 | 0.577 | 0.881 | 17,868 |
| lightgbm | 0.918 | 0.886 | 0.918 | 19,364 |
| xgboost | 0.924 | 0.900 | 0.933 | 19,853 |
| **lightgbm_tuned (selected)** | **0.934** | **0.907** | **0.940** | 19,779 |

Registered as `fraudshield-classifier` v1 → @champion in the worktree registry (run
`a947e7c8…`), threshold 0.0756, 27-feature bundle loads under the v2 contract. Note: the LR
baseline gets *worse* with v2 (0.670 → 0.577); the new share/ratio features are heavy-tailed
for a linear model, so the "lift vs baseline" metric rises to +57% partly for that reason.
Quote the absolute PR-AUC, not the lift.

## 8. Merge notes

* `features/state.py`: `git merge-tree` against `main` (with the platform lock work) is
  **conflict-free**; the merged tree passes all 105 unit tests. My changes are the new
  `UserState` fields, `from_json`, `InMemoryStateStore.__init__` (two lines) plus
  `incr_merchant`, and `RedisStateStore.incr_merchant` (placed after `get`).
* `compute_and_update` calls `store.incr_merchant()` before `put`. If `put` raises
  `StateLockLost` and the request is retried, that merchant is counted twice. This only nudges
  a popularity share and is acceptable.
* **Deploy order:** after merging, the current 22-feature champion bundle is rejected by
  `load_bundle` (feature-set check), so **retrain right after merging**. Existing Redis user
  states migrate lazily (z-score restarts and needs 2 txns). Global merchant counters start
  at 0. The share is noisy for the first few thousand txns, so replay recent history to warm it.
* Dashboard: `serving/live.py FEATURE_LABELS` falls back to the raw name. Suggested labels:
  `amount_log_zscore` "Amount vs user's usual (z-score)", `amount_to_max_ratio` "Amount vs
  user's largest", `merchant_txn_share` "User's share of txns at this merchant",
  `txn_type_share` "User's share of this txn type", `merchant_global_share` "Merchant
  popularity (share of all txns)".
