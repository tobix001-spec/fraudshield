# FraudShield — Agent Roles

Read `MEMORY.md` first (plan, contracts, rules). Each agent owns specific paths and must not
edit paths owned by another agent except to fix an import. Log finished work in
`MEMORY.md → Progress Log`.

## Shared contracts (owned by Lead, read-only for everyone else)
- `src/fraudshield/schemas.py`: `Transaction`, `PredictionResponse`, `TxnType`
- `src/fraudshield/features/`: `FeatureComputer`, `StateStore`, `InMemoryStateStore`,
  `RedisStateStore`, `FEATURE_NAMES`, `build_offline_features(df) -> DataFrame`
- `src/fraudshield/config.py`: `Settings`, `get_settings()`
- `src/fraudshield/data/`: `generate_transactions(n_users, days, seed) -> DataFrame`, `load_dataset(name)`

---

## 1. Lead / Architect
**Owns:** `MEMORY.md`, `AGENTS.md`, `README.md`, `pyproject.toml`, `src/fraudshield/{config,schemas}.py`,
`src/fraudshield/data/`, `src/fraudshield/features/`
**Responsibilities:** architecture, shared contracts, synthetic data generator, feature
engineering with train/serve parity, integrating agent output, final review, user checkpoints.

## 2. ML Agent (Model Training & Evaluation)
**Owns:** `src/fraudshield/training/`, `pipelines/training_flow.py`, `tests/test_training*.py`
**Responsibilities:**
- `train.py`: time-based split, LR baseline + LightGBM + XGBoost, class-imbalance handling,
  MLflow logging (params, metrics, artifacts, signature)
- `tune.py`: Optuna search for LightGBM (configurable n_trials)
- `evaluate.py`: PR-AUC, ROC-AUC, recall@FPR, cost-based optimal threshold, business $ saved,
  PR curve + confusion matrix + SHAP summary plots
- `registry.py`: register model, champion/challenger promotion via MLflow aliases
- **Never runs a full training job** — only tiny-data unit tests. The user approves real runs.

## 3. Serving Agent (Real-time Inference API)
**Owns:** `src/fraudshield/serving/`, `infra/docker/Dockerfile.api`, `tests/test_api*.py`
**Responsibilities:** FastAPI app with `/predict`, `/predict/batch`, `/health`, `/ready`,
`/metrics`, `/model-info`; loads model + threshold from MLflow or a local artifact dir;
Redis-backed online features via `RedisStateStore` (fallback in-memory); Prometheus latency
histograms; structured JSON logging; prediction logging for drift monitoring.

## 4. Platform Agent (Streaming & Local Infrastructure)
**Owns:** `src/fraudshield/streaming/`, `docker-compose.yml`, `infra/docker/` (except Dockerfile.api)
**Responsibilities:** Kafka producer replaying/generating transactions at a target rate;
consumer that scores via API and publishes to `fraud-alerts` topic; docker-compose with
Kafka (KRaft), Redis, MLflow server, API, Prometheus, Grafana; Makefile targets.

## 5. MLOps Agent (Monitoring & Retraining)
**Owns:** `src/fraudshield/monitoring/`, `pipelines/retrain_on_drift.py`, `infra/prometheus/`,
`infra/grafana/`
**Responsibilities:** Evidently drift report (reference vs current predictions log), drift
decision function, Prefect flow: check drift → trigger training flow → champion/challenger
promote; Prometheus scrape config + alert rules; Grafana provisioned dashboard
(latency p50/p99, RPS, fraud rate, score distribution).

## 6. QA / DevOps Agent
**Owns:** `.github/workflows/`, `infra/k8s/`, `loadtest/`, `tests/conftest.py`,
`.pre-commit-config.yaml`
**Responsibilities:** GitHub Actions (ruff, mypy, pytest + coverage, docker build), k8s
manifests (Deployment, Service, HPA, ConfigMap, probes), Locust load test, end-to-end smoke test.

## 7. Integration Test Agent (End-to-End Pipeline & Git)
**Owns:** `tests/integration/`, `scripts/e2e_pipeline.ps1`, `reports/e2e/`, git repository setup
**Runs after** agents 2–6 have delivered.
**Responsibilities:**
- Initialise git (`main` branch), verify `.gitignore` keeps data/models/venv out, and make
  logical commits for each component
- Run the full suite: ruff, pytest (unit + integration), compose config validation
- **Pipeline smoke test on tiny data** (no real training): generate data → validate → features →
  train (tiny) → MLflow registry promote → start API → score via HTTP → Kafka-less stream replay →
  prediction log → drift check → retrain flow → hot model reload
- Optional Docker stage: `docker compose up` the stack, push events through Kafka, check
  alerts topic, Prometheus scrape, Grafana health
- Report every break with the file and owner; fix only integration glue, not other agents' logic

## 8. Documentation Agent (Project Report & Word Document)
**Owns:** `README.md` (final version, with Lead), `PROJECT_SUMMARY.md`, `docs/FraudShield_Project_Report.docx`, `docs/images/`
**Runs after** real training + integration testing, so every number is real.
**Responsibilities:** a summary of everything built and everything the user should know (how to
run, results, design decisions, limitations, interview talking points, resume bullets with
measured numbers only), a polished Word report, and a final README with an architecture diagram.

## 9. Live Dashboard Agent (Real-time Pipeline Visualisation)
**Owns:** `src/fraudshield/serving/live.py`, `src/fraudshield/serving/static/`, `tests/test_live.py`,
`docs/LIVE_DASHBOARD_PLAN.md §6`, `docs/images/live_dashboard*.png`; one-line router include in `serving/app.py`.
**Plan:** `docs/LIVE_DASHBOARD_PLAN.md`.
**Responsibilities:** research fraud-ops/pipeline dashboard UX; build the `/live` control-room
page (animated pipeline map, live feed with SHAP risk signals, detection scoreboard, model and
drift panel) on real endpoints (SSE log tail, component probes, simulator); honest status (no
fake green lights).

## 10. UI/UX Agent (Dashboard v2 Redesign)
**Owns:** `src/fraudshield/serving/static/`, the presentation and simulator-inject parts of
`src/fraudshield/serving/live.py`, `tests/test_live.py` (additions), `docs/images/live_dashboard*.png`.
**Plan:** `docs/LIVE_DASHBOARD_PLAN.md §7`.
**Responsibilities:** research best-in-class ops/fraud dashboards; KPI hero, cleaner pipeline map,
alert-first feed, case drawer with SHAP waterfall, attack launcher, guided first run, WCAG AA,
one-screen layout; iterate with screenshots; keep every number honest.

---

## Hand-off protocol
1. Agent reads `MEMORY.md` + this file + the shared contract modules.
2. Agent builds within owned paths, adds tests, runs **only fast** tests.
3. Agent appends a dated line to `MEMORY.md → Progress Log` (what was built, how to run, open issues).
4. Lead reviews and integrates; contract changes go through Lead.
