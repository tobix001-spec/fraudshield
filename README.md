# FraudShield: Real-time Fraud Detection with End-to-End MLOps and an AI Investigation Copilot

<!-- Badges: replace OWNER/REPO after pushing to GitHub -->
![CI](https://img.shields.io/badge/CI-GitHub_Actions-blue)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)
![Coverage](https://img.shields.io/badge/coverage-87%25-brightgreen)
![mypy](https://img.shields.io/badge/mypy-strict%20clean-blue)
<!-- add a LICENSE file and a license badge before publishing -->

FraudShield scores payment transactions for fraud in real time and runs the whole model lifecycle
around that. Transactions stream through **Kafka** to a **FastAPI** scorer. The scorer computes
27 behavioural features with the *same code* used in training (per-user state in **Redis**, kept
consistent by per-user locks), scores them with a tuned **LightGBM** model from the **MLflow**
registry, and flags fraud at a cost-optimised threshold. Predictions are logged and checked for
**drift (PSI)**. A **Prefect** flow then retrains the model, runs a champion/challenger test,
promotes the winner and hot-reloads the API.

Flagged cases can be handed to an **LLM investigation copilot**: a tool-using agent with RAG that
writes an evidence-backed case report. It runs on Claude, on a local model (Ollama), or offline.
The stack also includes **Docker Compose**, **Prometheus/Grafana**, **GitHub Actions** CI,
**Kubernetes** manifests, horizontal scaling behind **nginx**, and a live **control-room
dashboard**.

> All model metrics come from **synthetic data** made by the project's generator (3 injected
> fraud patterns). They show that the pipeline works, not real-world fraud performance.

![Live control room with the full stack running](docs/images/live_dashboard_full_stack.png)

## Architecture

![FraudShield architecture](docs/images/architecture.png)

```mermaid
flowchart LR
  P[Producer] --> K[(Kafka: transactions)] --> C[Consumer] -->|/predict| A[FastAPI scorer x N<br/>shared features + LightGBM]
  A <--> R[(Redis feature state<br/>per-user locks)]
  A --> KA[(Kafka: fraud-alerts)]
  A --> PR[Prometheus / Grafana]
  A -->|prediction log| D[PSI drift] --> F[Prefect retrain flow] --> M[(MLflow registry @champion)]
  M -->|reload| A
  A -->|flagged case| CP[AI copilot<br/>tools + RAG + guardrail]
```

## Results (synthetic data, held-out future test window)

### Model

| Metric | First release (XGBoost, 22 features) | **Champion (LightGBM, 27 features)** |
|---|---|---|
| PR-AUC (logistic-regression baseline: 0.670) | 0.885 | **0.907** |
| Recall at a 1% false-positive rate | 0.918 | **0.940** |
| Precision / recall at the $-optimal threshold | 0.881 / 0.828 | 0.873 / **0.873** |
| Fraud $ caught / net $ saved (after $5 per review) | 95.8% / $19,941 | 95.0% / $19,779 |

The test window holds only about 134 fraud cases, so confidence intervals are wide. The
first-release vs champion PR-AUC gap is **not** statistically significant on its own (bootstrap
95% CI −0.011 to +0.017). What did improve is recall at a 1% false-positive rate and recall for
each fraud pattern: card testing went from 89.9% to 94.2%, and account takeover from 94.4% to
96.3%.

### Platform

| Metric | Value |
|---|---|
| Train/serve feature parity (offline vs in-memory vs Redis) | **100%** exact |
| `/predict` latency with no load | p50 3.4 ms, p99 5.3 ms |
| Locust, 50 users, 60 s, 0 failures: **1 replica** | 77 req/s, p99 470 ms |
| Locust, 50 users, 60 s, 0 failures: **3 replicas + nginx** | **218 req/s (2.8×)**, p99 **100 ms** |
| Full Docker stack | all 13 pipeline components healthy with live Kafka traffic |
| Tests | full suite incl. live-stack integration tests, **87% coverage**; ruff + mypy clean |

### AI investigation copilot (golden set of 50 cases)

| | Offline (rules) | Local (Qwen3 8B)* | Claude Haiku |
|---|---|---|---|
| Recommended an acceptable action | 90% | 82% | **96%** |
| Escalated actual fraud | 84% | n/a | **94%** |
| Faithfulness (no invented evidence) | 100% | 100% | 100% |
| p50 latency per case | 19 ms | 23 s | 9.2 s |
| Cost | $0 | $0 (local GPU) | **$0.14 for the whole eval** |

\* The local-model column comes from the earlier 22-feature run. Details: [evals/README.md](evals/README.md).

## Engineering highlights (good interview stories)

- **The parity test caught a real train/serve skew bug.** `pd.Timestamp.value` was mistaken for
  an Enum value, so the online features silently differed from training. One feature
  implementation is now shared by training and serving, and the parity test enforces it.
- **The LightGBM collapse, root-caused.** Untuned PR-AUC was 0.0068. A leaf value is −G/(H+λ).
  LightGBM's defaults (λ=0, `min_child_weight`=1e-3) combined with `scale_pos_weight`≈725 drove
  the hessians to about 0, so the leaves blew up. Setting λ=1, `min_child_weight`=1 and a class
  weight of √(neg/pos) brought it to 0.890. A regression test covers it.
- **An honest limit: stealth fraud.** Inside the stealth profile there are about 2,943 legitimate
  look-alikes for every 7 stealth transactions. A dedicated model reaches about 4% precision,
  against a 4.3% break-even. It is not profitably detectable with per-transaction features; the
  next step is sequence or graph features. ([docs/ML_QUALITY_REPORT.md](docs/ML_QUALITY_REPORT.md))
- **Production incident, fixed.** The Docker retrain job had its own empty MLflow registry, so a
  weak challenger "won" and overwrote the served model. Promotion now requires beating both the
  registry champion **and the model actually being served**, on the same test window, with at
  least 100 fraud cases in that window. It was verified in Docker: a tiny-data challenger was
  refused.
- **Correct under concurrency.** A Redis per-user lock (`SET NX PX` token, fenced WATCH/MULTI
  writes, compare-and-delete release) keeps feature state exact across replicas.
- **The LLM stays out of the hot path.** Scoring takes about 5 ms. The copilot runs only on
  flagged or requested cases, a guardrail rejects any claim not backed by a tool result, and a
  daily dollar budget caps Claude spend.

## Live dashboard: "Pipeline Control Room"

| Attack launcher | Case drawer + AI copilot |
|---|---|
| ![attack](docs/images/live_dashboard_attack.png) | ![copilot](docs/images/live_dashboard_copilot.png) |

`/live/` is a self-contained real-time page (no CDN). It shows:

- a KPI strip with sparklines
- a pipeline map with **real** health probes: anything not running says so, never a fake green light
- an alert-first feed with SHAP reason chips, including "looked legit because…" for missed fraud
- a case drawer with a TreeSHAP waterfall and **AI copilot investigations**
- an **attack launcher** (account takeover, card testing, stealth) to watch the model catch or
  miss each attack live
- drift bars per feature

It has a built-in traffic simulator, so it works without Docker:

```powershell
.venv\Scripts\python.exe -m uvicorn fraudshield.serving.app:app --port 8010
# open http://127.0.0.1:8010/live/ and click "Run live demo"
```

## Quick start (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[ml,serving,streaming,monitoring,ai,dev]"
.venv\Scripts\python.exe -m pytest
.venv\Scripts\python.exe -m fraudshield.training.train --dataset synthetic --n-users 5000 --days 60 --n-trials 30
.venv\Scripts\python.exe -m uvicorn fraudshield.serving.app:app --port 8000
# API docs: http://127.0.0.1:8000/docs   dashboard: http://127.0.0.1:8000/live/
```

Full stack (Kafka, Redis, MLflow, API, consumer, Prefect + retrain worker, Prometheus, Grafana):

```powershell
Copy-Item .env.example .env        # set GRAFANA_ADMIN_PASSWORD (optional: ANTHROPIC_API_KEY)
docker compose up -d --build
docker compose --profile demo run --rm producer python -m fraudshield.streaming.producer --rate 50 --limit 20000 --rebase-time
# scaled: 3 API replicas behind nginx
docker compose -f docker-compose.yml -f docker-compose.scale.yml up -d --build
.venv\Scripts\python.exe -m locust -f loadtest/locustfile.py --host http://127.0.0.1:8000 --headless -u 50 -r 10 -t 1m
```

| Service | URL |
|---|---|
| Live dashboard | http://127.0.0.1:8000/live/ |
| Grafana | http://127.0.0.1:3000 |
| Prefect (retrain flow) | http://127.0.0.1:4200 |
| MLflow | http://127.0.0.1:5000 |
| Prometheus | http://127.0.0.1:9090 |

**Copilot provider** (`.env`): `FRAUDSHIELD_COPILOT_PROVIDER=local|offline|claude`. Claude needs
`ANTHROPIC_API_KEY` and is capped by `FRAUDSHIELD_COPILOT_MAX_USD_PER_DAY` (default 0.50).

On Windows, use `127.0.0.1` rather than `localhost` for Locust, or the IPv6 fallback stalls the
first connections.

## Tech stack

| Area | Tools |
|---|---|
| Modelling | LightGBM, XGBoost, scikit-learn, Optuna, SHAP |
| Tracking / registry | MLflow 3 (aliases, champion/challenger gate) |
| Serving | FastAPI, pydantic v2, uvicorn, Redis (per-user locks), nginx |
| Streaming | Kafka (KRaft), confluent-kafka |
| Monitoring | PSI drift, Evidently, Prometheus, Grafana |
| Orchestration | Prefect 3 |
| LLM / AI | Claude (tool use, prompt caching, budget guard), Ollama (Qwen3 8B), BM25 RAG, golden-set evals |
| Infra / CI | Docker Compose, Kubernetes (kustomize, HPA, PDB), GitHub Actions, Trivy, Locust, mypy |

## Documentation

- [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md): how to run it, design decisions, interview Q&A,
  resume bullets
- [docs/FraudShield_Project_Report.docx](docs/FraudShield_Project_Report.docx): the full report;
  chapter 13 has the final results
- [reports/e2e/FINAL_RESULTS.md](reports/e2e/FINAL_RESULTS.md): final integration, load test and
  copilot eval results
- [docs/ML_QUALITY_REPORT.md](docs/ML_QUALITY_REPORT.md): the LightGBM root cause, the stealth
  analysis and the v1/v2 A/B test
- [evals/README.md](evals/README.md): copilot evaluation methodology and results
- [docs/LIVE_DASHBOARD_PLAN.md](docs/LIVE_DASHBOARD_PLAN.md): the dashboard design and UX research
