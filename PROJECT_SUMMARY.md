# FraudShield: Everything You Should Know

This guide explains what FraudShield is, how it is built, what it measured, how to run it, and how
to talk about it in an interview. Every number below was measured in this repository on
2026-12-14. **All model metrics come from synthetic data** made by the project's own generator.
They show that the pipeline works. They are not a claim about real-world fraud rates.

The Word version of this report is `docs/FraudShield_Project_Report.docx`.

---

## 1. One-paragraph pitch

FraudShield is a real-time payment fraud detection system that covers the full MLOps lifecycle.
Transactions stream through **Kafka** to a **FastAPI** scorer. The scorer computes 22 behavioural
features with **the same Python code used in training**, keeps per-user state in **Redis**, and
scores with an **XGBoost** model loaded from the **MLflow** registry (alias `@champion`). The
decision threshold is chosen to maximise money saved, not set to 0.5. Every prediction is logged.
**PSI drift checks** run on that log, and a **Prefect** flow retrains, runs a champion/challenger
comparison, promotes the winner, and hot-reloads the API. The stack runs in **Docker Compose**
(8 services) with **Prometheus/Grafana**, **GitHub Actions** CI, **Kubernetes** manifests and a
**Locust** load test.

---

## 2. Architecture

![architecture](docs/images/architecture.png)

```mermaid
flowchart LR
  P[Producer<br/>txn simulator] --> K[(Kafka<br/>transactions)]
  K --> C[Stream consumer]
  C -->|POST /predict| A[FastAPI scorer<br/>shared FeatureComputer<br/>XGBoost @champion]
  A <--> R[(Redis<br/>online feature state)]
  A -->|alerts| KA[(Kafka<br/>fraud-alerts)]
  A -->|/metrics| PR[Prometheus + Grafana]
  A -->|JSONL prediction log| D[PSI drift check]
  D -->|should_retrain| F[Prefect retrain flow]
  subgraph Offline
    G[Synthetic data + validation] --> FE[Same FeatureComputer<br/>in-memory state] --> T[LR / LightGBM+Optuna / XGBoost<br/>time split, $-optimal threshold] --> M[(MLflow registry)]
  end
  F --> T
  M -->|load champion| A
  F -->|/admin/reload-model| A
```

---

## 3. What was built, component by component

| Component | Where | What it does |
|---|---|---|
| Config & contracts | `src/fraudshield/config.py`, `schemas.py`, `model_artifact.py` | `FRAUDSHIELD_*` env settings; pydantic v2 `Transaction` / `PredictionResponse` / `PredictionLogRecord`; model bundle = `model.joblib` + `metadata.json` |
| Synthetic data | `src/fraudshield/data/generator.py` | Users with normal habits plus 3 injected fraud patterns: **account takeover** (bursts of large TRANSFER/CASH_OUT from a new device, often abroad), **card testing** (rapid tiny payments at new merchants, then large ones), and **stealth** (1-2 moderately high payments; the hardest). Has drift knobs (`--amount-shift`, `--fraud-rate-multiplier`) |
| Loaders & validation | `data/loaders.py`, `data/validation.py` | synthetic / PaySim CSV / parquet loaders; a validation gate before training |
| Features | `src/fraudshield/features/` | **One** `FeatureComputer` (22 features: amount, log amount, hour, night flag, txn-type one-hots, user history counts/sums over 1h/24h, amount-to-average ratio, seconds since last txn, new merchant/device/country, foreign flag) with a pluggable `StateStore`: in-memory for training, Redis for serving |
| Training | `src/fraudshield/training/` | Time-based train/val/test split; LR baseline, LightGBM, XGBoost, Optuna-tuned LightGBM; PR-AUC, ROC-AUC, recall@1% FPR, cost-optimal threshold, $ saved; PR curve, confusion matrix, score distribution, SHAP plots; MLflow nested runs; registry with champion/challenger |
| Serving | `src/fraudshield/serving/` | FastAPI: `/predict`, `/predict/batch`, `/health`, `/ready`, `/model-info`, `/metrics`, `/admin/reload-model` (optional `X-Admin-Token`); per-user locking; JSONL prediction log; Prometheus metrics |
| Streaming | `src/fraudshield/streaming/` | Kafka producer (keyed by `user_id`, rate control, replay, labels kept out of messages) and consumer (httpx retries, at-least-once, publishes to `fraud-alerts`) |
| Monitoring | `src/fraudshield/monitoring/drift.py` | PSI per feature (quantile bins + unseen bin; feature drifted if PSI > 0.2) and on the prediction score; optional Evidently HTML report; `should_retrain` = drift share > 0.15 **or** score PSI > 0.25 |
| Orchestration | `pipelines/training_flow.py`, `pipelines/retrain_on_drift.py` | Prefect 3 flows: drift → train → promote → POST reload; `--serve` runs it hourly |
| Infra | `docker-compose.yml`, `infra/` | Kafka (KRaft), kafka-init, Redis, MLflow, API, consumer, Prometheus, Grafana (+ producer in the `demo` profile); 4 Prometheus alert rules; 14-panel Grafana dashboard; k8s Deployment/Service/HPA/PDB/ConfigMap/Redis via kustomize |
| CI/CD | `.github/workflows/` | ruff, mypy, pytest + coverage on Python 3.11/3.12/3.13; Docker build to GHCR with a Trivy scan |
| Tests | `tests/`, `tests/integration/`, `loadtest/` | unit, API, streaming, monitoring, training, parity, end-to-end pipeline test, Locust |
| Live dashboard | `/live/` (see section 8) | real-time "Pipeline Control Room" page |

---

## 4. Results (all on synthetic data)

### 4.1 Model: held-out future test window

Training run `e45668bd7d254817865c00a5869a7468`: synthetic data, 5,000 users × 60 days, 30
Optuna trials. Time split: train 424,803 / validation 91,029 / test 91,030 transactions. The test
window is the latest period and the model never saw it during training or tuning.

| Model | Val PR-AUC | Test PR-AUC | Test recall @ 1% FPR | Test net $ saved |
|---|---|---|---|---|
| Logistic regression (baseline) | 0.7361 | 0.6704 | 0.8657 | $17,327.90 |
| LightGBM (untuned) | 0.0070 | 0.0068 | 0.0000 | $0.00 |
| LightGBM (Optuna, 30 trials) | 0.9053 | 0.8746 | 0.9104 | $19,444.86 |
| **XGBoost (winner, v1 @champion)** | **0.9248** | **0.8849** | **0.9179** | **$19,940.57** |

Champion (XGBoost v1) at the cost-optimal threshold **0.384**:

| Metric | Value |
|---|---|
| PR-AUC | **0.885** (LR baseline 0.670, so **+32%**; target was +20%) |
| ROC-AUC | 0.996 |
| Recall @ 1% false-positive rate | 0.918 |
| Precision / recall / F1 | 0.881 / 0.828 / 0.854 |
| Confusion | TP 111, FP 15, FN 23 (126 alerts out of 91,030 txns; alert rate 0.14%) |
| Fraud $ caught | $20,015.57 of $20,901.30 (**95.8%**) |
| Net $ saved | **$19,941** = fraud $ caught − 15 FP × $5 review cost |

> **Caveat:** the test window has only **134 fraud cases** (fraud rate 0.15%), so these
> metrics have wide confidence intervals. A few cases flipping would move recall by several
> points. The data is synthetic, so the patterns are cleaner than real fraud.

Plots (copied from the MLflow run): `docs/images/pr_curve.png`, `confusion_matrix.png`,
`score_distribution.png`, `shap_summary.png`. In the SHAP plot `is_new_merchant` is the
strongest feature, followed by `seconds_since_last_txn`, `user_total_txns` and
`amount_to_avg_ratio`. This matches how the generator injects fraud, which is a reminder that
the model learns the generator's rules.

**Untuned LightGBM collapsed** (test PR-AUC 0.0068, close to random). The same model family
reached 0.875 after Optuna tuning, which also searches a multiplier on `scale_pos_weight`. The
root cause was not investigated. A plausible explanation is the very large default class weight
(about 680:1) combined with the untuned learning settings. This is a useful interview example of
why every candidate gets evaluated on the same window and why the comparison table is logged.

### 4.2 Serving and streaming (Docker stack, real XGBoost v1, synthetic traffic)

| Measurement | Result |
|---|---|
| Unloaded `/predict` (300 sequential calls, container incl. Redis) | **p50 3.4 ms, p99 5.3 ms** (target < 50 ms) |
| Locust, 60 s, 50 users, 0 failures: `POST /predict` | 8,794 requests, p50 120 ms, p95 240 ms, p99 310 ms, **149.3 req/s** |
| Locust: `POST /predict/batch` (50 txns) | 895 requests, p50 1,100 ms, p99 2,500 ms, 15.2 req/s |
| Locust aggregate | **164.5 req/s (~900 txns/s including batches)** |
| In-API per-txn latency under that load (Prometheus) | p50 24.6 ms, p99 93 ms |
| Kafka stream | 2,000 events produced at 201.7 msg/s, all consumed (lag 0), 13 alerts on `fraud-alerts`, avg score call 3.7 ms |
| Prometheus | target up, `sum(predictions_total) = 2000`, 4 alert rules loaded; Grafana healthy and provisioned |

The p99 under load comes from a **single uvicorn worker** that saturates at 50 users. See the
limitations section.

### 4.3 Quality and integration

| Check | Result |
|---|---|
| Unit suite (at integration time) | 67 passed, 2 skipped, **83% coverage** |
| End-to-end pipeline test (tiny data, 35 s) | data → train → promote → serve → stream replay → drift → retrain v2 → hot reload → MLflow-mode serving: all pass |
| Online vs offline feature parity | **100% match** (600 txns × 22 features) |
| Docker stack | 8 services healthy, serving the real model |
| ruff | clean; **mypy: 23 errors remain** in `training/` (open) |

---

## 5. How to run everything (Windows PowerShell)

Run all commands from the repo root.

```powershell
# 0. Setup (once)
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[ml,serving,streaming,monitoring,dev]"
Copy-Item .env.example .env          # then set GRAFANA_ADMIN_PASSWORD in .env

# Optional helper verbs (PowerShell equivalent of the Makefile)
. .\scripts\dev.ps1; Show-FsHelp

# 1. Tests
.venv\Scripts\python.exe -m pytest
.\scripts\e2e_pipeline.ps1           # end-to-end pipeline test on tiny data (~35 s)

# 2. Generate data (optional; training can generate its own)
.venv\Scripts\python.exe -m fraudshield.data.generator --n-users 2000 --days 30 --out data/raw/transactions.parquet

# 3. Train + register + promote (the real run took about 2 minutes)
.venv\Scripts\python.exe -m fraudshield.training.train --dataset synthetic --n-users 5000 --days 60 --n-trials 30
.venv\Scripts\mlflow.exe ui --backend-store-uri sqlite:///mlflow.db   # browse runs at http://127.0.0.1:5000

# 4. Serve the API locally (in-memory features, local model bundle)
.venv\Scripts\python.exe -m uvicorn fraudshield.serving.app:app --port 8000
# docs: http://127.0.0.1:8000/docs   live dashboard: http://127.0.0.1:8000/live/

# 5. Full Docker stack (Kafka, Redis, MLflow, API, consumer, Prometheus, Grafana)
docker compose up -d --build
docker compose --profile demo run --rm producer python -m fraudshield.streaming.producer --limit 2000 --rate 200 --rebase-time --labels-out /app/data/stream_labels.csv
# API :8000 | MLflow :5000 | Prometheus :9090 | Grafana :3000
docker compose --profile demo down -v

# 6. Load test (use 127.0.0.1, NOT localhost, on Windows)
.venv\Scripts\python.exe -m locust -f loadtest/locustfile.py --host http://127.0.0.1:8000 --headless -u 50 -r 10 -t 1m --csv reports/loadtest

# 7. Drift check + retrain on drift
.venv\Scripts\python.exe -m fraudshield.monitoring.drift --reference data/raw/transactions.parquet --current data/predictions.jsonl --out reports/drift.html
.venv\Scripts\python.exe pipelines/retrain_on_drift.py --reference data/raw/transactions.parquet --current data/predictions.jsonl --api-url http://127.0.0.1:8000
#   add --force to retrain regardless, or --serve to schedule it hourly with Prefect
```

**Why 127.0.0.1 for Locust on Windows:** `localhost` first tries IPv6, then falls back to IPv4.
In the first run this caused a stall of about 21 s on new connections. That stall came from the
client, not the API.

**Using real data (PaySim):** download the Kaggle PaySim CSV and run
`.venv\Scripts\python.exe -m fraudshield.training.train --dataset paysim --data-path <path-to-csv>`.
The loader maps it to the same schema. PaySim has no device or country columns, so those are
filled with per-user constants and the device/geo features will carry no signal.

---

## 6. Repo map

```
src/fraudshield/
  config.py  schemas.py  model_artifact.py
  data/        generator.py loaders.py validation.py
  features/    compute.py (FeatureComputer) state.py (InMemory/Redis) offline.py
  training/    train.py evaluate.py tune.py registry.py
  serving/     app.py model_loader.py metrics.py prediction_logger.py live.py static/live.html
  streaming/   producer.py consumer.py
  monitoring/  drift.py
pipelines/     training_flow.py retrain_on_drift.py
infra/         docker/ prometheus/ grafana/ k8s/
tests/         unit tests + integration/test_pipeline_e2e.py
loadtest/      locustfile.py
scripts/       dev.ps1 e2e_pipeline.ps1
reports/       training_run.log  e2e/INTEGRATION_REPORT.md  e2e/locust_*.csv
docs/          LIVE_DASHBOARD_PLAN.md  FraudShield_Project_Report.docx  images/
```

---

## 7. Key design decisions and why

1. **One feature implementation for offline and online.** Train/serve skew is the most common
   silent failure in production ML. Training replays history through the same
   `FeatureComputer` with an in-memory store. Serving uses Redis. A parity test enforces that
   both give the same output.
2. **Time-based split, never random.** Fraud evolves, so a random split leaks future patterns
   into training. The test window is the most recent period.
3. **PR-AUC as the primary metric.** At 0.15% fraud, ROC-AUC looks excellent for almost any
   model (0.996 here). PR-AUC shows the precision cost of each recall point.
4. **Cost-sensitive threshold.** The threshold maximises `caught fraud $ − $5 × false
   positives`, not 0.5. The result is 0.384.
5. **MLflow aliases with champion/challenger.** A new model is promoted only if its PR-AUC on the
   same test window is at least the champion's (tolerance 0.002). The champion is re-scored on
   that window, so the comparison is fair.
6. **Drift on the prediction log, not only raw features.** Many features are scale-free (ratios,
   flags), so even a 3× amount shift moves only 4-5 of 22 features. The prediction-score PSI is
   the more sensitive signal.
7. **Prefect over Airflow.** It is pure Python, light, and needs no scheduler cluster for a
   project of this size.
8. **Kafka keyed by user_id.** All of a user's events go to one partition, so they stay in
   order. Stateful features (counts, last-seen) need that ordering.
9. **Pinned model libraries** (`constraints.txt`). The serving image must unpickle the model
   with the exact library versions used to train it.

---

## 8. Live dashboard: "Pipeline Control Room" (`/live/`)

<!-- LIVE-DASHBOARD-SECTION -->
The API serves a single self-contained page at `/live/` (58 KB of HTML with inline CSS/JS, no
CDN, no build step). It shows the whole pipeline running in real time and is the demo to open
in an interview. Plan and UX research: `docs/LIVE_DASHBOARD_PLAN.md`. Code:
`src/fraudshield/serving/live.py`, `src/fraudshield/serving/static/live.html`. Tests:
`tests/test_live.py`. The full suite is green, including 26 live/API tests.

![Live dashboard](docs/images/live_dashboard.png)

*Screenshot in SIMULATOR mode. Docker was not running, so Kafka, the consumer, MLflow,
Prometheus and Grafana honestly show "not running".*

**What is on the page**

- **Animated pipeline map with health lights.** Producer → Kafka → Consumer → [Feature store →
  Model → Decision ≥ 0.384] → Alerts topic, plus a control-plane rail: Simulator, Retrain flow,
  MLflow registry, Drift monitor, Prometheus, Grafana. The moving dots are real scored
  transactions, and flagged ones are red. Simulator traffic enters the API directly and never
  pretends to pass through Kafka.
- **Live feed** with probability bars and context chips (abroad, new merchant, night, ×N usual
  amount). Flagged rows show **SHAP risk chips**, the top TreeSHAP contributions from XGBoost
  `pred_contribs` for that prediction (for example "Txns in the last hour: 6 +3.83"). Missed fraud
  gets "Looked legit because…" chips. A "Flagged and missed" filter turns the feed into a triage
  queue.
- **"What the model catches and misses" scoreboard:** a live confusion matrix, recall,
  precision, net $ saved after $5 per review, fraud $ caught vs missed, and detection by fraud
  pattern. This needs the labels that only simulated traffic carries.
- **Throughput/latency** (scored/s, p50, p99, flagged share, score histogram), a **champion model
  card** and a **drift gauge**.
- **Controls:** start/stop the simulator, rate 10/25/60/150 txn/s, and **"Inject drift (amounts
  ×3)"**, which really pushes drift into retrain territory.
- A **mode badge** (Simulator vs Live stack) and a **connection-lost banner**, so stale numbers
  are never shown as live.

**Endpoints**

| Endpoint | What it does |
|---|---|
| `GET /live/` | the page |
| `GET /live/stream` | SSE tail of the prediction log: a "hello" backfill, then batches every 0.25 s and a heartbeat every 5 s |
| `GET /live/status` | 14 components, real probes, 1 s timeout, 2 s cache; an unreachable component shows "not running", never a fake green light |
| `GET /live/explain/{id}` | XGBoost `pred_contribs` (TreeSHAP) risk signals, including "Looked legit because…" for missed fraud |
| `GET /live/drift` | PSI of the latest n vs the first n logged predictions |
| `POST /live/simulate` | start/stop, `rate`, `victim_rate`, `amount_shift`; scores through the same code path as `/predict` |
| `GET /live/summary` | requests/s and p50/p99 from Prometheus buckets over the last 30 s, confusion counts, $ caught/missed, per-pattern detection |

**Measured in simulator runs** (real XGBoost v1, synthetic traffic):

- 25 txn/s, with in-API latency of p50 about 0.5 ms and p99 about 2.3 ms.
- One run scored 1,512 labelled transactions with recall 95.2% and precision 100%. Across runs,
  precision ranged from 0.91 to 1.0 and recall from 0.74 to 0.95.
- **Do not quote these as model performance.** The simulator attacks 12% of users, compared
  with 4% in the training data, so precision runs higher than in production. Use the held-out
  test metrics in section 4.
- **By fraud pattern:** card testing was caught (32 of 33 in one run) and account takeover was
  caught (8 of 8). **Stealth fraud is mostly missed** (0 of the 1-7 cases per run). This is a
  real model weakness. Stealth fraud is built to look like normal spending: one or two
  moderately high payments from a known device. The next step is sequence or graph features, or
  merchant-risk features.

**UX patterns adopted** (from research into Stripe Radar, Datadog service maps and Data Streams
Monitoring, and Grafana Live):

- a health-coloured service map with directional traffic
- separate producer, queue and consumer lanes
- "down" shown separately from "not running"
- Radar-style risk signals, with explanations for misses as well as alerts
- a triage filter
- visible staleness
- every number labelled with its source and time window

**Run it**

```powershell
$env:FRAUDSHIELD_PREDICTION_LOG_PATH="$env:TEMP\live\p.jsonl"
.venv\Scripts\python.exe -m uvicorn fraudshield.serving.app:app --port 8010
# open http://127.0.0.1:8010/live/ and click "Start simulator"
```

With the Docker stack running, the page is at http://127.0.0.1:8000/live/. There the Kafka,
MLflow, Prometheus and Grafana lights go green, and the feed shows the stream traffic.
<!-- /LIVE-DASHBOARD-SECTION -->

---

## 9. Bugs found and fixed (good interview stories)

| Bug | How it was found | Fix |
|---|---|---|
| **Train/serve feature skew.** Code that unwrapped enum values (`.value`) also matched `pd.Timestamp`, whose `.value` is an integer of nanoseconds, so time features were computed differently online and offline. | The online/offline **parity test** failed on day one, before any model was trained. | Unwrap only real `Enum` instances. Parity is now 100% (600 txns × 22 features in the e2e test). |
| **Drift trigger never fired.** With amount ×3 and fraud rate ×5, only 4 of 22 features drifted (share 0.18 < 0.30), and score PSI was 0.134 < 0.25. | The end-to-end test, pinned as a strict `xfail`. | Recalibrated `drift_share_threshold` from 0.30 to 0.15 (about 3 of 22 features). The xfail was removed and the test now passes. |
| **Library version skew.** The training env had xgboost 3.4.1 / scikit-learn 1.10.0. The Docker image had 3.2.0 / 1.9.1 on Python 3.11, and XGBoost warned when unpickling. | Container logs during the Docker stage. | Images moved to `python:3.13-slim`. `constraints.txt` pins the model-critical libraries, and the CI matrix now includes 3.13. |
| **Stream replay skewed `hour_of_day`.** The producer's `--rebase-time` shifted timestamps by an arbitrary offset, so replayed transactions had different hours of day from training. | Building the live dashboard. | Rebase by whole days only, so the time-of-day features are preserved. |
| **MLflow 3 rejects `file:` stores.** | First training run. | Default tracking URI changed to `sqlite:///mlflow.db`. |
| **Windows Locust stall (~21 s).** | First load test. | Use `127.0.0.1`. This was client-side only. |

---

## 10. Limitations and honest caveats

- **Synthetic data.** The fraud patterns come from rules the generator follows (the SHAP top
  feature `is_new_merchant` mirrors that). Real fraud is noisier and adversarial. To test on
  real-world-like data, swap in PaySim with `--dataset paysim`.
- **Small positive count.** The test window has only 134 fraud cases, so the metrics have wide
  confidence intervals. No bootstrap CIs are reported yet.
- **Single-worker throughput.** One uvicorn process saturates at 50 users (`/predict` p99
  310 ms client-side, 93 ms server-side). Running more workers is easy, but the per-user lock is
  per process. Correct multi-worker ordering needs a Redis-side lock or Kafka key affinity per
  worker.
- **mypy.** 23 type errors remain in `training/evaluate.py` and `training/tune.py`. The CI mypy
  job fails until they are fixed.
- **Flaky guard.** A check in `tests/test_training.py` that `artifacts/` is untouched can fail
  if a real training run writes there at the same time.
- **Untuned LightGBM collapse** was not root-caused.
- **Stealth fraud is mostly missed.** In live-dashboard simulator runs, 0 of the 1-7 stealth
  cases per run were caught (card testing and account takeover were caught). Stealth fraud
  looks like normal spending, so the current per-transaction features cannot separate it.
- Not deployed to a public URL. The k8s manifests have been written but not applied to a cluster.

## 11. Next steps

1. Train and evaluate on PaySim or IEEE-CIS. Report bootstrap confidence intervals.
2. Multiple uvicorn workers with a Redis-based per-user lock, then re-run Locust.
3. Fix the mypy errors so the type-check job is blocking.
4. Add sequence, graph or merchant-risk features to target stealth fraud.
5. Root-cause the LightGBM collapse (learning curves, class-weight sweep).
6. Shadow deployment and delayed-label feedback (chargebacks) for true online performance.
7. Deploy the k8s manifests to a managed cluster (or the API to a free host) for a public demo.

---

## 12. Interview talking points

**Q1. Why PR-AUC and not accuracy or ROC-AUC?**
At 0.15% fraud, predicting "legit" every time is 99.85% accurate. ROC-AUC is 0.996 here, but it
is inflated by the huge number of true negatives. PR-AUC (0.885 vs 0.670 baseline) measures what
the business feels: how many alerts are real fraud at each recall level. I also report recall at
1% FPR (0.918), because a fraud team has a fixed review capacity.

**Q2. How did you prevent train/serve skew?**
Both paths use one `FeatureComputer` class. Only the state store differs: in-memory for training,
Redis for serving. A parity test streams transactions through the API and compares the logged
features with the offline build. It caught a real bug on day one. A `pd.Timestamp` has a `.value`
attribute, so my enum-unwrapping code turned timestamps into integers in one path only. Without
that test, the model would have scored on subtly different features in production.

**Q3. How did you choose the threshold?**
I chose it on economics. Each alert costs about $5 of analyst time, and each caught fraud saves
its amount. I swept thresholds and picked the one with the highest net value: 0.384. On the test
window that gives 126 alerts, 111 of them real, and 95.8% of fraud dollars caught, for $19,941
net. If the review cost or team capacity changes, the threshold changes too. It is a business
parameter, not a fixed constant.

**Q4. Why a time-based split?**
Production always predicts the future from the past. A random split leaks future fraud patterns
and user history into training and overstates performance. I train on the earliest period, tune
on the next, and test on the latest 91K transactions.

**Q5. How does retraining work, and what went wrong?**
PSI is computed per feature and on the prediction score from the prediction log. Retraining runs
if more than 15% of features drift or the score PSI exceeds 0.25. The Prefect flow retrains, runs
champion/challenger on the same test window, promotes via an MLflow alias, and hot-reloads the
API. In testing, the end-to-end test showed the trigger never fired, because my features are
mostly scale-free ratios and flags. A 3× amount shift moved only 4 of 22 features. I recalibrated
the threshold and learned that score drift is often the more sensitive signal.

**Q6. How would you scale it?**
Unloaded latency is 3.4 ms p50 / 5.3 ms p99. Under 50 concurrent users, a single worker reached
164.5 req/s with 0 failures, but p99 rose to 310 ms client-side. Next I would run multiple
workers or pods (the HPA manifest exists). The catch is the per-user lock, which keeps a user's
feature updates in order but only within one process. Across workers I'd use Kafka partition
affinity (already keyed by user_id) or a Redis lock.

**Q7. Tell me about a production bug you caught.**
I'd pick library-version skew. The model was trained with xgboost 3.4.1 but the Docker image
installed 3.2.0, and XGBoost warned when it unpickled the model. Nothing crashed, which is why
this kind of bug is dangerous. I pinned the model-critical libraries in `constraints.txt`, used
them for both training and the images, and moved the image to the same Python version.

**Q8. Your metrics look very good. Should I trust them?**
Only partly, and I say so. The data is synthetic, so the patterns are cleaner than real fraud,
and there are only 134 fraud cases in the test window, so the confidence intervals are wide. The
value of the project is the system: parity, time-aware evaluation, cost-based thresholds,
monitoring and automated retraining. My next step is to run it on PaySim.

---

## 13. Resume bullets (measured numbers only)

- Built an end-to-end real-time fraud detection platform (Kafka → FastAPI → Redis online
  features → XGBoost served from the MLflow registry), containerised as an 8-service Docker
  Compose stack with Prometheus/Grafana, GitHub Actions CI and Kubernetes manifests.
- Trained and compared logistic regression, LightGBM (30-trial Optuna) and XGBoost on a
  time-split synthetic dataset of 607K transactions. XGBoost reached **PR-AUC 0.885 vs 0.670
  baseline (+32%)** and **91.8% recall at 1% FPR** on a held-out future window, and a
  cost-optimised threshold caught **95.8% of fraud dollars**.
- Eliminated train/serve skew by sharing one feature pipeline between training and serving. A
  parity test (**100% match, 600 txns × 22 features**) caught a real skew bug before deployment.
- Served predictions at **p50 3.4 ms / p99 5.3 ms** (unloaded). Sustained **164.5 req/s (~900
  txns/s with batching)** with 0 failures in a 50-user Locust test.
- Automated drift detection (PSI) and a Prefect retrain flow with champion/challenger promotion
  and model hot-reload through an admin endpoint. End-to-end tests exposed and fixed a miscalibrated drift
  trigger and train/serve library-version skew.

(Say "synthetic data" if asked about the dataset. Do not quote the metrics as real-world fraud
performance.)
