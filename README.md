# FraudShield: Real-time Fraud Detection with End-to-End MLOps

<!-- Badges: replace OWNER/REPO after pushing to GitHub -->
![CI](https://img.shields.io/badge/CI-GitHub_Actions-blue)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)
![Coverage](https://img.shields.io/badge/coverage-83%25-brightgreen)
<!-- add a LICENSE file and a license badge before publishing -->

FraudShield scores payment transactions for fraud in real time and covers the full model
lifecycle. Transactions stream through **Kafka** to a **FastAPI** scorer. The scorer computes 22
behavioural features with the *same code* used in training (per-user state in **Redis**), scores
with an **XGBoost** model from the **MLflow** registry, and flags fraud at a cost-optimised
threshold. Predictions are logged and checked for **drift (PSI)**, and a **Prefect** flow
retrains, runs champion/challenger, promotes, and hot-reloads the API. Everything runs in
**Docker Compose**, with **Prometheus/Grafana**, **GitHub Actions** CI, **Kubernetes** manifests
and a **Locust** load test.

> All model metrics below come from **synthetic data** produced by the project's generator
> (3 injected fraud patterns). They show that the pipeline works, not real-world fraud
> performance.

## Architecture

![FraudShield architecture](docs/images/architecture.png)

```mermaid
flowchart LR
  P[Producer] --> K[(Kafka: transactions)] --> C[Consumer] -->|/predict| A[FastAPI scorer<br/>shared features + XGBoost]
  A <--> R[(Redis feature state)]
  A --> KA[(Kafka: fraud-alerts)]
  A --> PR[Prometheus / Grafana]
  A -->|prediction log| D[PSI drift] --> F[Prefect retrain flow] --> M[(MLflow registry @champion)]
  M -->|load| A
```

## Results (synthetic data, held-out future test window)

| Metric | Value |
|---|---|
| PR-AUC, XGBoost vs logistic-regression baseline | **0.885 vs 0.670 (+32%)** |
| Recall @ 1% false-positive rate | **0.918** |
| Precision / recall at $-optimal threshold 0.384 | 0.881 / 0.828 |
| Fraud $ caught / net $ saved (after $5 per false alert) | **95.8%** / $19,941 |
| Feature parity, online vs offline | **100%** (600 txns × 22 features) |
| `/predict` latency, unloaded | **p50 3.4 ms, p99 5.3 ms** |
| Throughput, Locust 50 users, 1 worker, 0 failures | **164.5 req/s** (~900 txns/s with batches) |
| Tests | 67 unit passed (83% coverage) + end-to-end pipeline test |

Test window: 91,030 transactions with only **134 fraud cases**, so the confidence intervals are
wide. Details, plots and caveats: [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md).

<p>
<img src="docs/images/pr_curve.png" width="45%"> <img src="docs/images/shap_summary.png" width="45%">
</p>

## Live dashboard: "Pipeline Control Room"

![Live pipeline dashboard](docs/images/live_dashboard.png)

`/live/` on the API is a self-contained real-time page (58 KB, no CDN). It shows:

- an animated pipeline map with real health probes (a component that is not running is shown
  as "not running", never as a fake green light)
- a live feed with SHAP risk signals (XGBoost `pred_contribs`)
- a "what the model catches and misses" scoreboard by fraud pattern
- latency and throughput
- a champion model card and a drift gauge
- an "Inject drift" toggle

It has a built-in traffic simulator, so it needs no Docker:

```powershell
$env:FRAUDSHIELD_PREDICTION_LOG_PATH="$env:TEMP\live\p.jsonl"
.venv\Scripts\python.exe -m uvicorn fraudshield.serving.app:app --port 8010
# open http://127.0.0.1:8010/live/ and click "Start simulator"
```

The simulator surfaced a real weakness: card testing and account takeover are caught, but
**stealth fraud is mostly missed**. See [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md) section 8.

## Quick start (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[ml,serving,streaming,monitoring,dev]"
.venv\Scripts\python.exe -m pytest                                    # tests
.venv\Scripts\python.exe -m fraudshield.training.train --dataset synthetic --n-users 5000 --days 60 --n-trials 30
.venv\Scripts\python.exe -m uvicorn fraudshield.serving.app:app --port 8000
# open http://127.0.0.1:8000/docs  and the live dashboard at http://127.0.0.1:8000/live/
```

Full stack (Kafka, Redis, MLflow, API, consumer, Prometheus, Grafana):

```powershell
Copy-Item .env.example .env        # set GRAFANA_ADMIN_PASSWORD
docker compose up -d --build
docker compose --profile demo run --rm producer python -m fraudshield.streaming.producer --limit 2000 --rate 200 --rebase-time
.venv\Scripts\python.exe -m locust -f loadtest/locustfile.py --host http://127.0.0.1:8000 --headless -u 50 -r 10 -t 1m
```

On Windows, use `127.0.0.1` rather than `localhost` for Locust. Otherwise the IPv6 fallback
stalls the first connections. macOS/Linux users can use the `Makefile`. Windows users can
dot-source `scripts\dev.ps1`.

## Tech stack

| Area | Tools |
|---|---|
| Modelling | XGBoost, LightGBM, scikit-learn, Optuna, SHAP |
| Tracking / registry | MLflow 3 (SQLite backend, aliases) |
| Serving | FastAPI, pydantic v2, uvicorn, Redis |
| Streaming | Kafka (KRaft), confluent-kafka producer/consumer |
| Monitoring | PSI drift, Evidently, Prometheus, Grafana |
| Orchestration | Prefect 3 |
| Infra / CI | Docker Compose, Kubernetes (kustomize, HPA, PDB), GitHub Actions, Trivy, Locust |

## Documentation

- [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md): everything you should know, including how to run
  it, design decisions, bugs fixed, limitations, interview Q&A and resume bullets
- [docs/FraudShield_Project_Report.docx](docs/FraudShield_Project_Report.docx): the full
  project report
- [reports/e2e/INTEGRATION_REPORT.md](reports/e2e/INTEGRATION_REPORT.md): integration and
  load-test results
- [docs/LIVE_DASHBOARD_PLAN.md](docs/LIVE_DASHBOARD_PLAN.md): the live "Pipeline Control Room"
