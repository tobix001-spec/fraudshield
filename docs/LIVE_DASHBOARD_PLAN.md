# FraudShield Live Pipeline Dashboard — Plan

**Goal:** one HTML page, the "Pipeline Control Room", that shows the entire FraudShield pipeline
running in real time: every stage, whether it is healthy, what is flowing through it, and what
the model is detecting (and missing). It is the demo you open in an interview or screen-record
for LinkedIn/GitHub.

## 1. What the page shows

### A. Pipeline map (hero section)
An animated left-to-right flow diagram of the real architecture. Each node shows a status light
(🟢 healthy / 🟠 degraded / 🔴 down / ⚪ not running), its throughput, and a one-line description:

```
Producer → Kafka (transactions) → Consumer → Feature Store (Redis) → Model (XGBoost v1)
         → Decision (threshold 0.384) → Alerts (Kafka fraud-alerts)
Side rail: MLflow Registry (champion) · Prometheus/Grafana · Drift Monitor (PSI) · Retrain Flow (Prefect)
```
Packets (dots) animate along the edges as transactions are scored; fraud packets turn red.
Clicking a node opens a detail drawer: what it does, the tech used, live numbers, and its config.

### B. Live transaction feed: "what's detecting"
A scrolling table of the latest scored transactions: time, user, amount, type, country/device
flags, fraud probability bar, decision. Flagged rows are highlighted with **risk signals**, the
top contributing features for that prediction (XGBoost `pred_contribs` / SHAP values, so these
are real model explanations, not hand-written rules).

### C. Detection scoreboard
- When ground truth is known (simulated traffic carries hidden labels): a live confusion matrix
  (TP/FP/FN/TN), precision, recall, **fraud $ caught vs missed**, and detections by fraud pattern
  (account takeover / card testing / stealth). This shows *what* the model catches and *what it misses*.
- Always: requests/sec, p50/p99 latency, alert rate, a score distribution histogram.

### D. Model & MLOps panel
Champion model card (type, version, trained_at, test PR-AUC/recall/$ saved from metadata),
a drift gauge (PSI on recent predictions vs an early baseline window, with the retrain threshold
marked), and the last retrain status.

## 2. Real-time data sources (no fake numbers)

| Need | Source | New? |
|---|---|---|
| Health of API/model/Redis | `/ready`, `/model-info` | existing |
| Throughput, latency, alert counts | `/metrics` (Prometheus text, parsed server-side) | existing |
| Live scored transactions | **SSE stream** `GET /live/stream`, which tails the JSONL prediction log | new |
| Kafka / consumer / MLflow / Prometheus / Grafana status | **`GET /live/status`**: server-side probes with short timeouts (TCP connect for Kafka, HTTP health for MLflow `/health`, Prometheus `/-/ready`, Grafana `/api/health`); URLs come from env vars | new |
| Risk signals for flagged txns | **`GET /live/explain/{transaction_id}`**: top features by XGBoost contribution, recomputed from the logged features | new |
| Drift | **`GET /live/drift`**: PSI of the latest N vs the first N logged predictions (reuses `fraudshield.monitoring.drift`) | new |
| Traffic when Kafka isn't running | **`POST /live/simulate`** (start/stop, rate): a background task generates synthetic transactions (with fraud attacks), scores them through the *same* predict path, and keeps the hidden labels for the scoreboard | new |

**Two modes, always labelled on screen:**
1. **LIVE STACK**: traffic comes from the Kafka producer → consumer → API (docker compose).
2. **SIMULATOR**: traffic comes from `/live/simulate` inside the API (no Docker needed).

**Honesty rule:** the page never invents a metric. When a component is unreachable it shows
⚪ "not running", never a fake green light.

## 3. Implementation

| File | Purpose |
|---|---|
| `src/fraudshield/serving/live.py` | FastAPI `APIRouter(prefix="/live")`: `/` (serves the HTML), `/stream` (SSE), `/status`, `/explain/{id}`, `/drift`, `/simulate`, `/summary` |
| `src/fraudshield/serving/static/live.html` | A single self-contained page (inline CSS/JS, no build step, no CDN required; an optional small chart lib is fine only if it is vendored) |
| `src/fraudshield/serving/app.py` | ONE minimal edit: `app.include_router(live_router)` |
| `src/fraudshield/config.py` | Optional new settings: `kafka_health_addr`, `mlflow_url`, `prometheus_url`, `grafana_url` (Lead approves) |
| `tests/test_live.py` | Router tests: status shape, SSE yields logged records, explain returns top features, simulate produces scored txns, the page is served |
| `docs/images/live_dashboard.png` | A screenshot for README/report (headless browser if available) |

**Design:** a dark "operations control room" look. It must be readable from across a room, use
colour only with meaning (red = fraud/down, green = healthy), give no chart-junk, and stay
responsive. Use the `frontend-design` and `dataviz` skills.

**Performance:** SSE batches events (≤ 10 updates/s to the browser), the feed is capped at 200
rows, and `/live/*` must not slow down `/predict` (separate task, no locks on the hot path).

## 4. Acceptance criteria
1. `uvicorn fraudshield.serving.app:app --port 8010`, then open http://localhost:8010/live/ and
   click "Start simulator": within 5 s packets flow, the feed fills, the scoreboard updates, and
   flagged rows show risk signals.
2. With the docker stack running: Kafka/Redis/MLflow/Prometheus/Grafana lights are green and the
   feed shows stream traffic; stopping a container turns its light red/grey within 10 s.
3. Every number on screen can be traced to an endpoint. Tests pass and ruff is clean.
4. The page works offline (no CDN) and takes ≤ 1 MB of JS/CSS.

## 5. Research to do first (agent)
Look at real-world fraud ops / streaming pipeline dashboards (e.g. Stripe Radar review UI,
Grafana streaming panels, Confluent Control Center, Datadog service maps) and the UX patterns for
alert triage, explanation display (reason codes) and live flow animation. Summarise the 5–8
patterns adopted in `docs/LIVE_DASHBOARD_PLAN.md §6`.

## 6. Research: patterns adopted (Live Dashboard Agent)

Sources reviewed: Stripe Radar review queue and risk-insights docs, Datadog Service Map and
Data Streams Monitoring docs, Grafana Live docs and community reports on live-panel stalls.

1. **Health-coloured service map with directional traffic (Datadog Service Map).** Nodes are
   real components; the border and light carry health state; edges animate only when real
   requests flow. Packets are real records from the prediction log (sampled to 30/s); flagged
   ones are red. Simulator traffic enters the API directly and never pretends to pass Kafka.
2. **Producer / queue / consumer roles in the topology (Datadog Data Streams Monitoring).** The
   map separates the streaming lane (producer, Kafka, consumer, alerts topic) from the scoring
   API group and the control-plane rail (MLflow, drift, retrain, Prometheus, Grafana).
3. **Distinct "down" vs "not running" (honest status).** A failed probe for a component never
   seen up in this process is grey/dashed "not running"; if it was up earlier it turns red
   "down". Producer/consumer health has no endpoint, so it is shown as *inferred* from stream
   records in the log, and the drawer says so.
4. **Risk score plus the signals behind it (Stripe Radar risk insights).** Flagged rows list the
   top 3 TreeSHAP contributions as reason chips; "Show all insights" becomes a click-through
   drawer with a diverging contribution chart (log-odds, fraud right / legit left).
5. **Explain the misses too.** Missed fraud (simulated ground truth) is highlighted in orange
   with "Looked legit because…" chips: the most negative contributions.
6. **Prioritised triage view (Stripe review queue).** A "Flagged and missed" filter turns the
   live feed into a review list, rebuilt from the last 3,000 received records.
7. **Staleness made visible (Grafana Live stall reports).** A heartbeat every 5 s; no message for
   12 s shows a "connection lost" banner, freezes and greys the page, and states when the numbers
   stopped. EventSource reconnects every 3 s.
8. **Label every number's source and window.** Each panel names its endpoint and window
   (lifetime vs last 30 s; simulated vs stream); the mode badge says where the traffic comes
   from, avoiding the "live and non-live data mixed" confusion Grafana users report.