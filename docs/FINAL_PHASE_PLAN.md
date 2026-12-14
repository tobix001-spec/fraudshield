# FraudShield — Final Phase Plan ("make everything perfect")

Goal: close every open issue, add an AI-engineering layer (an LLM investigation copilot with RAG
and evaluation), and finish with a full stack where every pipeline component is green, then
refresh all docs with the final measured numbers.

## Workstreams

| # | Workstream | Agent | Depends on | Touches |
|---|---|---|---|---|
| A | **AI Investigation Copilot**: backend, RAG, evaluation | Copilot Agent | none (start now) | new `src/fraudshield/copilot/`, `knowledge/`, `evals/`, `tests/test_copilot*.py`, 1 line in `serving/app.py` |
| B | **Platform hardening**: Prefect server in compose, Redis-side per-user locking → multi-worker API, healthchecks | Platform Hardening Agent | none (code now; stack bring-up happens in E) | `docker-compose.yml`, `infra/docker/*`, `features/state.py` (lock API), `serving/app.py` (lock use) |
| C | Dashboard v2 UI/UX | UI/UX Agent | running | `serving/static/`, `serving/live.py` |
| D | **ML quality**: investigate the LightGBM collapse, fix the 23 mypy errors, attack the **stealth-fraud** weakness (new parity-safe features, e.g. merchant-popularity / amount-vs-user-percentile / type-mix deviation), retrain → champion/challenger | ML Quality Agent | C done (retraining changes the served model) | `training/`, `features/` (Lead-approved), `tests/` |
| E | **Final integration**: copilot in the dashboard case drawer, full `docker compose up` with **all components green** incl. Prefect, Kafka demo traffic, load test with N workers, rerun e2e | Integration Agent (re-run) | A, B, C, D | glue only |
| F | **Docs refresh**: README, PROJECT_SUMMARY, Word report, resume bullets with final numbers + the AI section | Documentation Agent (re-run) | E | docs only |

## A. AI Investigation Copilot (design)

**Principle:** the LLM is never in the 5 ms scoring path. It runs asynchronously, only for flagged
or analyst-selected transactions (~0.14% of traffic), so cost and latency stay bounded.

- `copilot/tools.py`: deterministic tools over real data: `get_transaction`, `get_user_history`
  (from the prediction log), `explain_prediction` (TreeSHAP), `find_similar_cases` (kNN on
  feature vectors from the log + labelled simulator cases), `search_policies` (RAG).
- `copilot/rag.py`: a small fraud-ops knowledge base in `knowledge/*.md` (written for this project:
  review SOP, fraud pattern playbooks, escalation and customer-contact policy, all clearly
  fictional/internal to FraudShield), chunked + embedded with a local embedding model, or
  TF-IDF/BM25 when none is available (no network needed); citations are returned with ids.
- `copilot/agent.py`: a Claude tool-use loop (the latest Claude model; model id from settings)
  → **structured output** `CaseReport {summary, evidence[{claim, source_tool, feature/value}],
  policy_citations[], recommended_action: block|review|allow, confidence, uncertainty_notes}`.
  **Guardrail:** every evidence item must reference a real tool result/feature; otherwise the
  report is rejected and retried, then falls back to offline.
- **Providers:** `claude` (when ANTHROPIC_API_KEY is set) and `offline` (a deterministic rule-based
  report from the same tools, labelled "offline — no LLM"). The page and tests work without a key.
- API: `POST /copilot/investigate/{transaction_id}` (async job), `GET /copilot/report/{id}`,
  `POST /copilot/feedback/{id}` (analyst approve/override, stored in JSONL; it becomes eval data).
- Observability: Prometheus `fraudshield_copilot_*` (latency, tokens, cost estimate, guardrail
  rejections); optional MLflow tracing of agent runs.
- **Evals** (`evals/`): a golden set of ≥ 40 labelled cases across all fraud patterns + hard
  legit cases; metrics = action agreement, faithfulness (0 invented features), citation validity,
  p50/p95 latency, $ / case; an LLM-as-judge rubric for report quality; results logged to MLflow
  as an experiment so prompt versions are compared like models. CLI:
  `python -m fraudshield.copilot.evals --provider offline|claude`.

## Definition of done (whole project)
1. All tests green (unit + integration), ruff clean, **mypy clean**, CI workflow valid.
2. `docker compose up` → **every** dashboard node green with live Kafka traffic (Retrain flow
   via Prefect included).
3. Stealth-fraud recall measurably improved, or the analysis documented if not achievable, with a
   champion/challenger decision on the same test window.
4. Copilot works in both modes, the eval report is committed, and the cost/latency are measured.
5. Docs and the Word report reflect final numbers; resume bullets use measured values only.
