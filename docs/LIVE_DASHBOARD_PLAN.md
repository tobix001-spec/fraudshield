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

## 7. v2 UI/UX redesign plan (user request: "make dashboard better UI and UX")

### 7.1 Critique of v1 (from docs/images/live_dashboard.png)
| # | Problem | Impact |
|---|---|---|
| 1 | No "headline": the key outcome (fraud caught, $ saved, system healthy) is buried in the right column below the fold | A recruiter can't tell in 5 s what this does or how well it works |
| 2 | In simulator mode 9 of 14 map nodes are grey "not running" boxes at full size | The map reads as "mostly broken"; visual noise outweighs the live path |
| 3 | The simulator → feature-store curve crosses the retrain node; side-rail edges and labels overlap | Feels cluttered and amateur |
| 4 | The feed is ~95% identical "0.000 Passed Legit" rows; flagged rows are rare and their risk-signal sub-row gets cut off | The interesting events scroll away and the signal-to-noise ratio is poor |
| 5 | The page is long (~2 screens); you can't see map + feed + scoreboard together | Bad for screen recording and live demos |
| 6 | No first-run guidance: a visitor lands on an idle page with small controls | Most visitors won't press "Start simulator" |
| 7 | You can't *cause* a specific attack and watch it get caught | Misses the most compelling demo moment |
| 8 | Small grey text on navy has low contrast; status is partly colour-only | Accessibility (WCAG AA) |
| 9 | No case-level view: one click from a transaction should show the full story (user history, SHAP waterfall, decision) | Weak "analyst workflow" story |

### 7.2 Goals (measurable)
- **5-second test:** a newcomer can say what the system does and how well it performs within 5 s.
- **One screen:** at 1920×1080, the KPIs, pipeline map, alert feed and scoreboard are all visible without scrolling; 1366×768 needs at most one scroll; ≥ 1024 px wide has no horizontal scroll.
- **Demo in one click:** "Run demo" starts traffic and, a few seconds later, an attack you can watch being caught.
- **WCAG AA** contrast for all text; no colour-only meaning (icons/labels alongside colours); keyboard-navigable drawers; `prefers-reduced-motion` respected.
- **Still honest:** every number traceable to an endpoint; nothing faked.

### 7.3 Changes
1. **KPI hero strip** at the top: Fraud caught (recall), Precision, $ saved (net), Alerts/min, p99 latency, System health (n/14 up), each with a 60 s sparkline and its source in a tooltip.
2. **Pipeline map v2:** the active path is emphasised, and idle components fold into a compact "Not running in this mode (9)" chip row (expandable) instead of full-size boxes. Clean orthogonal edge routing with no crossings, per-edge throughput labels, a smooth packet animation (canvas or SVG with requestAnimationFrame), and a brief pulse on the Decision node when a fraud is flagged.
3. **Alert-first feed:** a split view with "Alerts & misses" (cards with SHAP reason chips, always visible) as the primary pane, plus a compact "All traffic" ticker (dense one-line rows, or a counter + sparkline). New alerts animate in. Pause on hover.
4. **Case drawer:** clicking any transaction shows a full explanation, a SHAP waterfall (base value → contributions → final score vs threshold), the user's recent activity (from the feature values: txns in 1h/24h, avg amount, new device/merchant/country), the decision and the ground truth.
5. **Attack launcher** (simulator mode): buttons "Account takeover", "Card testing", "Stealth" inject that specific attack for a fresh victim right now (backend: extend POST /live/simulate with `{action:"inject", pattern}`, reusing the generator's attack code). The dashboard follows the attack's packets and shows a toast "Caught: card testing on u_000123 in 1.2 ms" or "Missed: stealth…", an honest demo of strengths and weaknesses.
6. **Guided first run:** an empty state with a single prominent "Run live demo" CTA plus a 3-step dismissible coach-mark tour (map → alerts → scoreboard); a "?" button reopens it.
7. **Layout:** a 12-column responsive grid sized for one 1080p screen; panels with consistent headers, units and source labels; a tabular-numbers font for metrics; a refined dark palette (neutral graphite base, a single accent, semantic red/amber/green tuned for contrast), 8-px spacing scale, subtle depth instead of heavy borders.
8. **Model & drift:** a compact model card; the drift gauge becomes a PSI bar per top feature with the threshold line, plus a "retrain recommended" state that links to the retrain flow status.
9. **Polish:** skeleton loaders, number-roll transitions, a connection state chip, keyboard shortcuts (Space = pause, D = demo, ? = help), light print/screenshot mode optional.
10. **Performance:** ≤ 60 DOM row updates/s, the feed is virtualised/capped, animations pause in hidden tabs, the page stays self-contained (no CDN) and ≤ 1.5 MB.

### 7.4 Acceptance
Before/after screenshots at 1920×1080 and 1366×768 (`docs/images/live_dashboard_v1.png` = old,
`live_dashboard.png` = new, plus `live_dashboard_case.png` with the case drawer open and
`live_dashboard_attack.png` mid-attack). All /live tests pass, plus new tests for `inject`. ruff clean.
The agent self-reviews its own screenshots against 7.1/7.2 and iterates at least twice.

### 7.5 Research takeaways (UI/UX Agent)
Sources: dashboard UX guidance (5-second rule, real-time dashboard UX in Smashing Magazine 2025,
operations-dashboard practice), Sift Console / evaluation guide (score + positive and negative
signals), Material dark-theme guidance (elevation by lighter surfaces, AA on every surface),
plus Stripe Radar, Datadog service map and Linear/Vercel-style polish already noted in §6.
1. **Status and exceptions first.** Ops views answer "is anything wrong / what did we catch" at
   a glance: a KPI strip leads the page; detail sits one click away (drawers, tooltips).
2. **Progressive disclosure.** Not-running components fold into one chip row; full SHAP lives in
   the case drawer; simulator rate/drift live in a "Traffic settings" popover.
3. **Show positive *and* negative signals** (Sift): alert cards say "Why:" for catches and
   "Looked legit:" for misses; the waterfall shows both directions from the baseline.
4. **An empty screen is a call to action.** The idle page offers one prominent "Run live demo"
   (traffic, then an account takeover, card testing and stealth attack), plus a 3-step tour.
5. **Too-fast updates hurt decisions.** Renders are capped at 10/s, alerts pause on hover and on
   Space, numbers roll instead of jumping, and the connection chip states freshness.
6. **Dark theme done right.** Graphite surfaces get lighter with elevation instead of heavy
   borders; all text is ≥ 4.5:1 on the lightest surface it sits on; one accent (periwinkle) for
   interactive things; red/green/amber/yellow only for fraud, caught, missed and false alarms,
   always with an icon and a word.

### 7.6 Delivered (UI/UX Agent)
- `POST /live/simulate {"action": "inject", "pattern": "account_takeover"|"card_testing"|"stealth"}`:
  `build_attack()` draws one-user populations from the unchanged generator until it picks the
  pattern, warms the victim's history into the feature store, then replays the attack through
  `_Services.score` 0.45 s apart. Progress and verdict (caught / partly caught / missed, $ blocked,
  per-txn latency) appear in `simulator.attacks` of `GET /live/summary`.
- SSE `hello` now also carries `alerts` (latest 30 flagged or fraudulent records).
- Page URL flags (screenshots and demos): `?tour=0` skips the first-run tour, `?demo=1` starts
  the demo on load, `?open=case` opens the newest caught case once it appears.
- Keyboard: `D` demo start/stop, `1`-`3` attacks, `Space` pause alerts, `?` tour, `Esc` close.
- Screenshots: `docs/images/live_dashboard.png` (1920×1080), `live_dashboard_laptop.png`
  (1366×768), `live_dashboard_case.png`, `live_dashboard_attack.png`; v1 kept as
  `live_dashboard_v1.png`.