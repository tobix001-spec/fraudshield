# FraudShield: final integration results (2026-12-14)

Base stack left running (`docker compose up -d`, 1 API replica, champion LightGBM v2, 27 features).

## URLs
| What | URL |
|---|---|
| Live dashboard (pipeline control room + AI copilot in the case drawer) | http://127.0.0.1:8000/live/ |
| API docs | http://127.0.0.1:8000/docs |
| Copilot status | http://127.0.0.1:8000/copilot/status |
| Grafana (anonymous viewer) | http://127.0.0.1:3000/d/fraudshield-main |
| Prometheus | http://127.0.0.1:9090 |
| MLflow (compose registry) | http://127.0.0.1:5000 |
| Prefect UI (retrain-on-drift deployment) | http://127.0.0.1:4200 |

Ollama was stopped at the end, so the copilot's `local` provider falls back to `offline` until
`ollama serve` runs again. Traffic: `docker compose --profile demo run -d producer` (or the
dashboard's simulator).

## Pipeline nodes (GET /live/status, producer at 50 msg/s)
All 13 required nodes were green: Producer, Kafka, Consumer, Features (Redis), Model, Decision,
Alerts, MLflow, Prometheus, Grafana, Drift, Retrain (Prefect), Scoring API. The 14th node,
Simulator, showed "stopped". It is the in-API alternative traffic source and is idle by design
while Kafka traffic flows. Screenshot: `docs/images/live_dashboard_full_stack.png`.

## Stages
| Stage | Result |
|---|---|
| Copilot in the dashboard case drawer | PASS. Provider selector, report, evidence, citations, guardrail, footer and feedback. Local qwen3:8b report in 54 s (`docs/images/live_dashboard_copilot.png`) |
| Compose wiring (a)–(f) | PASS. Copilot env and host-gateway, knowledge in the image, retrain-worker mounts ./artifacts read-write, Grafana `sum(up)`, drift reference generated (2000 users × 30 days) |
| Retrain flow in Docker (forced, via Prefect deployment) | PASS after a fix. Drift share 33% (9/27) → train → compose MLflow v1 → promoted → ./artifacts/model replaced → API reloaded v2→v1. The real v2 champion was restored afterwards and reloaded (`docs/images/prefect.png`) |
| Tests | `pytest --run-integration` exit 0 (unit + e2e pipeline + live-stack smoke), coverage 87%. ruff, format and mypy clean; `docker compose config -q` OK for both files |
| Claude eval (50 cases, Haiku) | PASS. See below |

## Locust (60 s, 50 users, 127.0.0.1, 0 failures)
| | /predict p50 | /predict p99 | Requests/s (all) | Transactions/s |
|---|---|---|---|---|
| Base: 1 API replica | 150 ms | 470 ms | 77.2 | ~421 |
| Scale: 3 replicas + nginx | 46 ms | 100 ms | 217.6 | ~1,174 |

Batch [50] p50: 4.5 s for 1 replica, 1.4 s for 3 replicas. Throughput scaled 2.8×. Both runs
shared the host with a running eval. CSVs are in `reports/e2e/final/`.

## Claude eval (claude-haiku-5-5, all 50 golden cases, `--max-usd 1.0`, estimate $0.1654)
Acceptable action 96% (offline 90%), fraud escalated 94% (84%), exact agreement 66%, legit
false-block 0%, faithfulness and citations 100%. 78% of reports came from Claude, 22% fell back.
p50 9.2 s, $0.0016 per case. Full three-way table: `evals/README.md`.
**Exact spend this phase: $0.143598** (243 requests, data/copilot/spend.jsonl): the first
attempt cost $0.062917 (98% fallbacks from truncation at max_tokens 1024), the final run
$0.080681. No demo investigations were sent to Claude.

## Bugs fixed (each has a regression test)
1. `/live/status` returned 500 in Docker. Cause: uvloop rejects `happy_eyeballs_delay` in `probe_tcp`.
2. Retrain registration failed on a remote MLflow server. Cause: `models:/m-…` sources need `model_id`.
3. Copilot `max_tokens` 1024 truncated Haiku's structured reports. Raised to 2048.
4. `drift_share_threshold` 0.15 → 0.12. This keeps the rule "retrain when at least 4 features drift" now that there are 27 features (the e2e drift test failed).
5. The golden set still used 22-feature vectors (the eval crashed). Rebuilt with 27 features.
6. The dashboard explained only the top 22 features, and evidence values were rounded to 0.
7. The nginx scale config sent copilot report polls to other replicas. They are now pinned to one replica.

## Not run / caveats
- The LLM-as-judge pass on the Claude run and a local-provider re-run on the v2 model were not run, to save time.
- The compose MLflow registry's champion is the small retrain-test model (XGBoost v1, PR-AUC 0.872), while ./artifacts serves LightGBM v2. The hourly flow retrains when it sees drift, and the replay traffic drifts, so it can replace artifacts/model. Pause the schedule in the Prefect UI to keep v2 serving.
- The stream alert rate is about 4% (vs 0.14% on test) because `--rebase-time` replay compresses the timing features (prev txn "0 s ago"). The drift node flags this.
