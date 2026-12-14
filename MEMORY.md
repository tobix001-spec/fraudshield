# FraudShield — Project Memory & Plan

> Single source of truth for plan, decisions, and progress. Every agent reads this first
> and appends to the **Progress Log** when it finishes work.

## 1. Goal
Production-grade, real-time **credit-card / payment fraud detection system** with a complete
MLOps lifecycle, built as a resume portfolio project for ML Engineer roles.

**Headline story:** "Streaming transactions → shared online/offline features → gradient-boosted
model tracked in MLflow → low-latency FastAPI scoring → drift monitoring → automated retraining,
all containerised with CI/CD."

## 2. Success Metrics (what goes on the resume)
| Category | Metric | Target |
|---|---|---|
| Model | PR-AUC (primary, imbalanced data) | beat logistic-regression baseline by ≥ 20% |
| Model | Recall @ 1% false-positive rate | report value |
| Business | Net $ saved = fraud $ caught − (FP count × review cost) | report value |
| Serving | p99 latency (single prediction, incl. features) | < 50 ms |
| Serving | Throughput (Locust load test) | report req/s |
| Quality | Train/serve feature parity test | 100% match |
| Ops | Drift → retrain → promote, end to end | automated, < 30 min |

## 3. Architecture
```
 ┌──────────────┐   ┌─────────┐   ┌──────────────────┐   ┌──────────────────┐
 │ Txn simulator│──▶│  Kafka  │──▶│ Stream consumer  │──▶│ FastAPI scorer   │
 │ (producer)   │   │ topic:  │   │ (calls /predict, │   │ - Redis online   │
 └──────────────┘   │ txns    │   │  writes results) │   │   feature state  │
                    └─────────┘   └──────────────────┘   │ - model from     │
                                                          │   MLflow registry│
 ┌─────────────────────────── offline ───────────────┐   │ - /metrics       │
 │ raw data → validate → features (same code as      │   └────────┬─────────┘
 │ online) → train LGBM/XGB + Optuna → evaluate →    │            │
 │ register in MLflow → promote if beats champion    │   Prometheus + Grafana
 └───────────────────────────────────────────────────┘   Evidently drift reports
                 ▲                                                │
                 └──────── Prefect retrain flow ◀── drift detected┘
```

## 4. Key Design Decisions
1. **One feature implementation for offline and online** (`src/fraudshield/features/`).
   `FeatureComputer` + a pluggable `StateStore` (in-memory for training, Redis for serving).
   This eliminates train/serve skew; enforced by a parity test.
2. **Data**: pluggable loaders. Default = built-in synthetic generator with realistic
   fraud patterns (account takeover bursts, card testing, geo/device anomalies) so the whole
   pipeline runs offline with zero downloads. Optional real dataset (PaySim / IEEE-CIS via Kaggle)
   — **decision pending with user before training**.
3. **Model**: LightGBM (primary) vs XGBoost vs Logistic Regression baseline; Optuna tuning;
   threshold chosen to maximise business value (cost-sensitive), not 0.5.
4. **Time-based split** (train on past, validate/test on future) — never random split.
5. **Tracking/registry**: MLflow (local file store by default, server in docker-compose).
   Champion/challenger: new model promoted only if PR-AUC ≥ champion on same test window.
6. **Serving**: FastAPI + pydantic v2, model loaded once at startup, Prometheus metrics.
7. **Orchestration**: Prefect (lighter than Airflow, pure Python).
8. **Monitoring**: Evidently for data/prediction drift; Prometheus + Grafana for system metrics.
9. **Infra**: Docker Compose for local stack; Kubernetes manifests for deploy story;
   GitHub Actions for CI (lint, type check, tests, docker build).
10. Python 3.11 in Docker images (widest library compatibility); local dev on 3.11–3.13.

## 5. Repository Layout
```
src/fraudshield/
  config.py              # settings (pydantic-settings, env vars)
  schemas.py             # Transaction / Prediction pydantic models  (SHARED CONTRACT)
  data/                  # generator.py, loaders.py, validation.py
  features/              # state.py (StateStore), compute.py (FeatureComputer), offline.py
  training/              # train.py, evaluate.py, tune.py, registry.py
  serving/               # app.py, model_loader.py, metrics.py
  streaming/             # producer.py, consumer.py
  monitoring/            # drift.py
pipelines/               # Prefect flows: training_flow.py, retrain_on_drift.py
infra/                   # docker/, prometheus/, grafana/, k8s/
tests/                   # unit + parity + API tests
loadtest/                # locustfile.py
.github/workflows/ci.yml
```

## 5b. Integration Contracts (agents must follow exactly)
| Contract | Producer → Consumer | Definition |
|---|---|---|
| Transaction / PredictionResponse / PredictionLogRecord | all | `src/fraudshield/schemas.py` |
| Features | Lead → all | `FeatureComputer.compute_and_update(txn, store)`, `FEATURE_NAMES`, `build_offline_features(df)` |
| Model bundle | ML → Serving | `src/fraudshield/model_artifact.py`: `save_bundle`, `load_bundle`, `load_bundle_from_mlflow`; dir = `model.joblib` + `metadata.json`; logged to MLflow run under `bundle/`; registry alias `champion` |
| Training entrypoint | ML → MLOps | `fraudshield.training.train.run_training_pipeline(dataset="synthetic", data_path=None, n_trials=0, promote=True, **dataset_kwargs) -> dict{run_id, model_version, metrics, promoted}` |
| Prediction log | Serving → MLOps | JSONL at `settings.prediction_log_path`, one `PredictionLogRecord` per line |
| Prometheus metrics | Serving → MLOps (Grafana) | `fraudshield_predictions_total{outcome="fraud"\|"legit"}` counter, `fraudshield_prediction_latency_seconds` histogram, `fraudshield_fraud_probability` histogram, `fraudshield_model_info{model_version}` gauge=1 |
| Docker images | Serving → Platform/QA | `infra/docker/Dockerfile.api` (context = repo root, serves on :8000) |
| Compose services/ports | Platform → all | api:8000, redis:6379, kafka:9092 (internal kafka:29092), mlflow:5000, prometheus:9090, grafana:3000 |
| Monitoring config paths | MLOps → Platform | `infra/prometheus/prometheus.yml`, `infra/prometheus/alerts.yml`, `infra/grafana/provisioning/{datasources,dashboards}/`, `infra/grafana/dashboards/*.json` |

Venv: `.venv\Scripts\python.exe` (Windows). All extras pre-installed. Run tests: `.venv\Scripts\python.exe -m pytest`.

## 6. Phases
| # | Phase | Owner (see AGENTS.md) | Status |
|---|---|---|---|
| 0 | Plan, agent roles, repo scaffold | Lead | ✅ done |
| 1 | Shared core: config, schemas, synthetic data, features, parity | Lead | ✅ done |
| 2 | Training pipeline code (train/eval/tune/registry) | ML Agent | ✅ done |
| 3 | Serving API + Dockerfile | Serving Agent | ✅ done |
| 4 | Streaming (Kafka producer/consumer) + docker-compose stack | Platform Agent | ✅ done |
| 5 | Monitoring (Evidently, Prometheus, Grafana) + Prefect retrain flow | MLOps Agent | ✅ done |
| 6 | CI/CD, tests, k8s, load test | QA/DevOps Agent | ✅ done |
| 6b | End-to-end pipeline test (tiny data) + git repo + Docker stack test | Integration Test Agent | ✅ done |
| 7 | ~~USER CHECKPOINT~~ → user approved; synthetic dataset chosen as default | User | ✅ |
| 9b | Live "Pipeline Control Room" HTML dashboard (`/live/`) | Live Dashboard Agent | ✅ done |
| 10 | Project report: PROJECT_SUMMARY.md + Word document | Documentation Agent | ✅ done |
| 11 | Dashboard v2 UI/UX redesign (plan §7) | UI/UX Agent | ✅ done |
| 12A | AI Investigation Copilot (LLM agent + RAG + evals; offline fallback) | Copilot Agent | ✅ done |
| 12B | Platform hardening (Redis lock, scaling, Prefect in compose) | Platform Hardening Agent | ✅ done |
| 12D | ML quality (LightGBM collapse, mypy, stealth-fraud features, retrain) | ML Quality Agent (worktree) | ✅ merged; v2 champion promoted |
| 12E | Final integration: copilot in UI, ALL nodes green in docker, load test | Integration Agent | after A–D |
| 12F | Final docs + Word refresh | Documentation Agent | after E |
| 8 | Train, evaluate, record real metrics | ML Agent + User | ✅ done |
| 9 | End-to-end run, load test, screenshots, README + resume bullets | Lead | ⏳ |

## 7. Rules for All Agents
- Do **not** run model training, large downloads, or anything that takes > 2 min without
  the user's approval. Write the code + unit tests on tiny data only.
- Import shared types from `fraudshield.schemas` and features from `fraudshield.features`.
  Do not redefine them. If a contract must change, note it in the Progress Log.
- Every module gets tests in `tests/`. Keep tests fast (< 10 s total per module).
- No secrets in code; use env vars via `fraudshield.config.Settings`.

## 8. Open Questions for User
- [ ] Dataset: synthetic only, PaySim (Kaggle, 6.3M rows), or IEEE-CIS (Kaggle, 590K rows)?
- [ ] Deploy target for live demo: Render / HF Spaces / AWS free tier / local only?
- [ ] GitHub repo name & whether to push.

## 8b. ▶ RESUME HERE (handoff for a new session)
Session budget ran low on 2026-12-14. State at handoff:
- DONE & committed: everything in phases 0–12D; the v2 champion (LightGBM, 27 feats) is in artifacts/ + mlflow.db;
  dashboard v2 + copilot in the case drawer; compose wiring; the docker base stack is RUNNING (api :8000/live/,
  grafana :3000, prefect :4200, mlflow :5000); a local dashboard server may still run on :8030 (background).
- Final Integration Agent was told to wrap up: screenshots, 1 Locust run, pytest, and
  reports/e2e/FINAL_RESULTS.md. Check `git log` + that file to see what landed.
- REMAINING (do in a new session, cheapest first):
  1. Docs refresh (README, PROJECT_SUMMARY.md, Word report docs/FraudShield_Project_Report.docx):
     new champion numbers (PR-AUC 0.907, recall@1%FPR 0.940), ML-quality story (LightGBM collapse root
     cause, stealth analysis), Platform hardening, AI copilot + evals (offline/local/claude table + $),
     dashboard v2 screenshots, FINAL_RESULTS numbers. Use prompt.md §8 as the brief.
  2. Optional (skipped for budget): Docker end-to-end retrain test, Locust 1-vs-3 replicas, local-LLM judge.
- Anthropic budget: $1.85 spent before guards + the integration eval spend (see data/copilot/spend.jsonl);
  user cap is $5 total after the top-up.

- 2026-12-14 FINAL: integration done (see reports/e2e/FINAL_RESULTS.md). All 13 nodes green; Locust 1 vs 3 replicas: 77 -> 218 rps, p99 470 -> 100 ms; Claude Haiku eval 50 cases: 96% acceptable action, 100% faithful, spend $0.1436 (total Claude spend ~$1.99). INCIDENT: the hourly Prefect retrain DID overwrite artifacts/model with a small compose-trained XGBoost (PR-AUC 0.775, 18k rows): compose MLflow has its own registry, so champion/challenger compared against the wrong baseline. Fixed by the Lead: restored the host-registry champion (LightGBM v2, PR-AUC 0.907) into artifacts/model + reloaded the API; retrain-worker container STOPPED (Retrain node shows grey). TODO next session: make the docker retrain compare against the champion in ./artifacts (or share one registry) before re-enabling it. The v2 champion is backed up at artifacts/model_v2_champion_backup (restore: copy it back to artifacts/model, then POST /admin/reload-model).

- 2026-12-14 (session 2) — Lead: **docker retrain fixed & re-enabled** (8c10603): promotion baseline = best of registry champion AND served bundle re-scored on the challenger's window, plus an evidence gate (>= 100 test frauds to replace an existing model); verified in docker (tiny-data challenger refused, 11 frauds). RETRAIN_DATASET_KWARGS={n_users:5000,days:60}. README rewritten with final numbers. Remaining: PROJECT_SUMMARY.md refresh, optional Word chapters 1-12 rewrite, push to GitHub (user to provide repo).

## 9. Progress Log
- 2026-12-14 — Lead: plan + AGENTS.md written. Starting Phase 1.
- 2026-12-14 — Lead: Phase 1 done. Synthetic generator (3 fraud patterns, drift knobs), loaders
  (synthetic/PaySim/parquet), validation gate, shared FeatureComputer (22 features) with
  in-memory + Redis state. **Parity test caught & fixed a real train/serve skew bug**
  (pd.Timestamp `.value` mistaken for Enum). 10/10 core tests pass. Feature build ≈ 60k rows/s.
  Model bundle + prediction-log contracts added. Launching agents for phases 2–6 in parallel.
- 2026-12-14 — QA/DevOps: CI (lint/typecheck/test matrix), docker.yml (GHCR + Trivy), k8s
  (Deployment/Service/HPA/PDB/Redis/kustomize), Locust load test, e2e smoke test (skips w/o server).
  Flagged ruff issues across modules → Lead to fix at integration.
- 2026-12-14 — Serving: FastAPI `/predict`, `/predict/batch`, `/health`, `/ready`, `/model-info`,
  `/metrics`, `/admin/reload-model` (optional X-Admin-Token). Per-app Prometheus registry, JSONL
  prediction log, per-user locking. In-process p99 = 2.6 ms (tiny LR model). 24 tests pass.
  Open: confirm batch body format vs locustfile; compose must set MLFLOW_TRACKING_URI.
- 2026-12-14 — MLOps: PSI drift (quantile bins, unseen bin, feature drifted if PSI > 0.2) +
  optional Evidently HTML; `should_retrain` = drift share > 0.3 OR prediction-score PSI > 0.25.
  Prefect `retrain_on_drift` flow (drift → train → promote → POST reload). Prometheus alerts
  (APIDown, HighP99Latency, FraudRateSpike, NoTraffic) + 14-panel Grafana dashboard. 23 tests pass.
  **Finding:** amount_shift=3 drifts only 4–5/22 features (ratio/flag features are scale-free) →
  retrain is triggered by prediction-score PSI (~0.76), so drift checks should run on the
  prediction log (which has fraud_probability), not raw features alone.
- 2026-12-14 — ML: evaluate (PR-AUC, recall@1%FPR, $-optimal threshold, plots incl. SHAP),
  Optuna LightGBM tuning, LR/LGBM/XGB with time split, MLflow nested runs + bundle + registry,
  champion/challenger (re-scores champion on same test window, tolerance 0.002), Prefect
  training_flow. 18 tests pass. No real training run.
  Real-run command: `.venv\Scripts\python.exe -m fraudshield.training.train --dataset synthetic --n-users 5000 --days 60 --n-trials 30`
- 2026-12-14 — Lead: MLflow 3.18 rejects `file:` stores → default tracking URI changed to
  `sqlite:///<repo>/mlflow.db` (gitignored). MLflow 3 registers from `models:/m-...`; bundle
  still resolved via `mv.run_id`.
- 2026-12-14 — Platform: Kafka producer (keyed by user_id, rate/replay/rebase-time, labels kept
  out of messages) + consumer (httpx retries, at-least-once, alerts topic), docker-compose (kafka
  KRaft, kafka-init, redis, mlflow, api, consumer, producer[demo], prometheus, grafana),
  Dockerfile.worker, Makefile + scripts/dev.ps1, .env.example (GRAFANA_ADMIN_PASSWORD required).
  32 tests pass; `docker compose config -q` OK.
- 2026-12-14 — Lead: repo-wide ruff fix + format (TxnType → StrEnum), all tests green.
  **User approved Docker stack + real training and asked for fully autonomous completion.**
  Real training started (synthetic, 5000 users × 60 days, 30 Optuna trials) → reports/training_run.log.
  Integration Test Agent launched (git + lint + tiny e2e + docker stack + Locust).
- 2026-12-14 — Lead: **REAL TRAINING DONE** (synthetic, 5000 users × 60 days, 30 Optuna trials).
  Winner: **XGBoost**, registered `fraudshield-classifier` v1 → @champion (run e45668bd…).
  Held-out *future* test window (91,030 txns, 0.15% fraud, 134 fraud cases):
  PR-AUC **0.885** vs LR baseline 0.670 (**+32%**), ROC-AUC 0.996, recall@1%FPR **0.918**,
  precision 0.881 / recall 0.828 at $-optimal threshold 0.384, **95.8% of fraud $ caught**,
  net **$19,941 saved** on the test window, alert rate 0.14% (126 alerts, 15 false positives).
  Caveat: only 134 positive test cases → metrics have wide CIs; data is synthetic.
- 2026-12-14 — Integration Test: ALL 5 STAGES PASS. Git on `main` (10 commits, no secrets/data).
  Unit 67 passed / 2 skipped, 83% coverage. Tiny e2e (35 s): train → promote → serve → stream →
  drift → retrain v2 → hot reload → MLflow-mode serving; online/offline feature parity 100%
  (600 txns × 22 feats). Docker: 8 services healthy with real XGBoost v1; 2000 Kafka events,
  lag 0, 13 alerts on `fraud-alerts`, Prometheus + Grafana OK. Locust 60 s / 50 users, 0 failures:
  /predict p50 120 ms / p99 310 ms @ 149 rps; aggregate 164.5 rps (~900 txns/s incl. batch);
  in-API per-txn latency under load p50 25 ms / p99 93 ms; unloaded /predict p50 3.4 / p99 5.3 ms.
  (Windows note: use 127.0.0.1, not localhost, for Locust.) Report: reports/e2e/INTEGRATION_REPORT.md
- 2026-12-14 — Lead fixes from integration: (1) drift_share_threshold 0.30 → 0.15 (retrain never
  triggered; e2e xfail removed, now passes); (2) train/serve LIBRARY skew (image had xgboost 3.2 /
  sklearn 1.9 on py3.11 vs 3.4.1 / 1.10 in training) → images moved to python:3.13-slim +
  `constraints.txt` pins model-critical libs; CI matrix adds 3.13.
  Open (low): single uvicorn worker limits throughput (per-user lock is per-process; multi-worker
  needs Redis-side locking); 23 mypy errors in training/; test_training artifacts check is
  racy with a concurrent real training run.
- 2026-12-14 — User asked for a live real-time pipeline visualisation → plan in
  docs/LIVE_DASHBOARD_PLAN.md, Live Dashboard Agent (role 9) launched.
- 2026-12-14 — Live Dashboard: `/live/` Pipeline Control Room (58 KB self-contained HTML, no CDN):
  animated pipeline map with real probes (14 components; unreachable = "not running"), SSE feed
  with TreeSHAP risk signals (incl. explanations for misses), catches/misses scoreboard per fraud
  pattern, latency + score histogram, model card, drift gauge, in-process simulator, inject-drift
  toggle. 26 live+api tests pass; screenshot docs/images/live_dashboard.png.
  Simulator run (real XGBoost v1, synthetic, 12% victim rate): recall 95.2%, precision 100% on
  1,512 labelled txns; in-API p99 ≈ 2.3 ms. **Stealth fraud mostly missed**: a real model weakness.
- 2026-12-14 — Lead integration: package-data ships serving/static in the image; compose api gets
  probe URLs (FRAUDSHIELD_KAFKA_HEALTH_ADDR/MLFLOW_URL/PROMETHEUS_URL/GRAFANA_URL); producer
  --rebase-time now shifts whole days (it skewed hour_of_day vs training). Full suite green.
- 2026-12-14 — Documentation: PROJECT_SUMMARY.md, README.md (GitHub-facing), 16-page Word report
  docs/FraudShield_Project_Report.docx (validated, opened in Word), plots + architecture.png in
  docs/images/. Commit d88cbf9. Open issue it surfaced: **untuned LightGBM collapsed (test
  PR-AUC 0.0068)**, cause not investigated (XGBoost won anyway).
- 2026-12-14 — Lead: GET / now redirects to /live/ (user hit 404 on root); deflaked simulator
  drift test (hub tails log asynchronously). User asked for a better dashboard UI/UX → v2
  redesign plan in docs/LIVE_DASHBOARD_PLAN.md §7; UI/UX Agent (role 10) launched.
- 2026-12-14 — User: "I want everything perfect with the pipeline and all" + an AI/LLM layer.
  Final phase planned in docs/FINAL_PHASE_PLAN.md (workstreams A–F). No ANTHROPIC_API_KEY on the
  machine → copilot has an offline (no-LLM) provider; Claude mode turns on when the key is in .env.
  Launched Copilot Agent (A) + Platform Hardening Agent (B) in parallel with the UI/UX Agent.
- 2026-12-14 — User added ANTHROPIC_API_KEY to .env (gitignored, verified). Copilot Agent told to
  load it from .env (never log it) and run the golden-set eval with the real Claude provider too.
  TODO for final integration: pass `ANTHROPIC_API_KEY: ${ANTHROPIC_API_KEY:-}` to the compose api service.
- 2026-12-14 — UI/UX: dashboard v2 committed (2c5a7fe). 1080p one-screen layout, KPI hero strip
  with sparklines, folded idle services, alert-first feed with SHAP chips, case drawer with a
  TreeSHAP waterfall, **attack launcher** (`POST /live/simulate {action:"inject", pattern}`),
  guided first run, WCAG AA, 5 screenshot self-critique rounds. Demo shows stealth 0/4 caught.
- 2026-12-14 — ML Quality Agent launched in an ISOLATED GIT WORKTREE (feature-set changes would
  break the running copilot evals/served model). The Lead merges its branch + retrains/promotes
  during final integration.
- 2026-12-14 — Platform Hardening (05abfe1): Redis per-user lock (SET NX PX token, fenced
  WATCH/MULTI writes, compare-and-delete release; StateLockTimeout → 503 + Retry-After), 9
  contention tests. Scaling = 1 uvicorn process per container × replicas (prometheus_client
  multiprocess mode avoided); `docker-compose.scale.yml` runs 3 api replicas behind nginx
  (/live/ pinned to one replica). prefect-server (:4200) + retrain-worker (Dockerfile.pipelines,
  hourly retrain_on_drift; skips if < 200 log rows or no reference). Fixed: API image lacked
  httpx (live.py) → installs .[serving,ml,ai]; worker image lacked constraints.txt.
  **Final-integration TODOs:** (a) compose api `ANTHROPIC_API_KEY: ${ANTHROPIC_API_KEY:-}`;
  (b) copy `knowledge/` into the API image for the copilot; (c) retrained models only land in
  MLflow → run the api with FRAUDSHIELD_MODEL_SOURCE=mlflow (or sync artifacts) so a reload
  serves the new champion; (d) Grafana queries need sum() across replicas; (e) create
  data/raw/transactions.parquet (drift reference) so the retrain flow has a reference;
  (f) the merged ML-quality feature set means the docker model must be retrained before bring-up.
- 2026-12-14 — ML Quality (branch `worktree-agent-a25395efa4fa4e69d`, 5 commits, merge-tree clean):
  **LightGBM collapse root cause:** leaf = −G/(H+λ) with LightGBM defaults λ=0, min_child_weight=1e-3
  plus scale_pos_weight≈725 → negative-class hessians ≈ 0 → leaves ~4e6 → saturated 0/1 scores.
  Fix: reg_lambda=1, min_child_weight=1, class weight sqrt(neg/pos) → untuned PR-AUC 0.0068 → 0.890
  (+ regression test). **mypy src: 0 issues** (was 27; pydantic plugin; CI mypy now blocking).
  New parity-safe features (22 → 27): amount_log_zscore (Welford), amount_to_max_ratio,
  merchant_txn_share, txn_type_share, merchant_global_share (global counters).
  Fair A/B (same data/split/trials; tuned LightGBM won both): PR-AUC 0.905 → 0.907 (bootstrap CI
  −0.011..+0.017, NOT significant), recall@1%FPR 0.925 → 0.940, card-testing recall 0.899 → 0.942,
  ATO 0.944 → 0.963, **stealth 0/11 in both** (3.0% → 3.8% on a 471-case stealth set).
  Stealth analysis: ~2,943 legit look-alikes per 7 stealth txns in its profile; a dedicated model
  hits ~4% precision @10% recall vs a ~4.3% break-even → **not profitably detectable with
  per-transaction features**: an honest, documented limitation (next: graph/sequence features).
  Decision (Lead): merge all after the Copilot Agent finishes (the feature change invalidates the
  current champion), then retrain → promote v2 LightGBM. Add FEATURE_LABELS for the 5 new
  features in live.py. Warm Redis merchant counters by replay after deploy.
- 2026-12-14 — User: minimise Anthropic credit use → copilot defaults to local Ollama, Claude
  only on explicit opt-in, ≤ 15-case Haiku-class eval, $0.50 caps, budget guard.
- 2026-12-14 — Copilot (84da619): /copilot/* router (async jobs, feedback, status), 5 tools,
  BM25 RAG over knowledge/, guardrail (evidence must match tool output), providers
  local(default, qwen3:8b) → offline, claude opt-in only (Haiku-class, max_tokens 1024, ≤ 6 req,
  cache, $0.50/day guard). Eval on 50 cases: offline 68%/88% exact/acceptable action agreement,
  local 68%/82% (18% fell back, p50 23 s), claude 80%/90% on 20 cases (p50 18 s); faithfulness
  100% for all. **Claude spend: $1.85 total**, ALL before the spend guards (eval on Opus-class
  $1.53 + Sonnet judge $0.16 + smoke test $0.16) because the Lead's first brief said "most
  capable model"; the run stopped at "credit balance is too low". No further Claude calls.
- 2026-12-14 — Lead: merged ML quality (372383c); lint/format/mypy (46 files)/full suite green.
  FEATURE_LABELS for the 5 new features. Retraining the 27-feature champion (same data/settings)
  → reports/training_run_v2.log.
- 2026-12-14 — Lead: **NEW CHAMPION v2 = tuned LightGBM, 27 features** (auto-promoted; old
  champion couldn't be re-scored on the new feature set → compared via its pr_auc tag).
  Test (same synthetic window): PR-AUC **0.907** (v1 0.885), recall@1%FPR **0.940** (v1 0.918),
  precision/recall 0.873/0.873, $19,779 saved, 95.0% fraud $ caught, threshold 0.0756.
  Final Integration Agent (12E) launched: copilot UI, compose wiring, all-green bring-up,
  Claude 50-case Haiku eval (≤ $1), Locust 1 vs 3 replicas; leaves the base stack running.
- 2026-12-14 — User topped up Anthropic credits: Claude use allowed, **hard cap $5 total** from now
  (tracked in data/copilot/spend.jsonl). Plan: full 50-case Claude eval on Haiku (~$0.15 est.)
  during final integration; estimate before every run.
- 2026-12-14 — Lead: prompt.md written (best prompt per agent role, incl. lessons learned).
- 2026-12-14 — User requested an Integration Test Agent (role 7) for full-pipeline + git testing;
  launches after ML, Platform, MLOps agents finish.
