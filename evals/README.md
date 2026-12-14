# Copilot evals

Golden set: `golden_cases.jsonl`, 50 synthetic cases (seed 20261214) built by
`python -m fraudshield.copilot.golden`:

| Group | Cases | Expected (acceptable) |
|---|---|---|
| Account takeover | 12 | block (block, review) |
| Card testing | 12 | block (block, review) |
| Stealth fraud | 8 | review (review, block) |
| Hard legit (travel, big-ticket, new phone, stealth look-alike) | 12 | allow (allow, review) |
| Plain legit | 6 | allow |

Each case is scored with the production model, then investigated by one provider. The metrics are:

- **Action agreement.** Exact match, and whether the action is acceptable.
- **Fraud escalation recall.** Share of fraud cases sent to block or review.
- **Legit false-block rate.**
- **Faithfulness.** Share of evidence items whose tool, field and value match what the tools actually returned.
- **Citation validity.** Cited policy ids exist in `knowledge/`.
- **Guardrail retries, schema failures and fallbacks.**
- **Latency.** p50 and p95.
- **Tokens and dollars per case.**
- **LLM-as-judge rubric (optional).** Uses the local model by default.

Results go to `results/<provider>_<stamp>.json` and to the MLflow experiment `fraudshield-copilot`. The model registry is not touched.

## Final results (2026-12-14, scoring model = LightGBM v2 champion, 27 features)

The golden set was rebuilt with 27-feature vectors (same 50 cases and labels). Claude ran on
all 50 cases with the Haiku-class default (`claude-haiku-5-5`, thinking off, effort low,
`max_tokens` 2048, `--max-usd 1.0`; printed estimate $0.1654).

| Metric | offline (v2) | local qwen3:8b (v1 model, earlier run) | claude-haiku-5-5 (v2) |
|---|---|---|---|
| Action agreement (exact) | 66% | 68% | 66% |
| Acceptable action | 90% | 82% | **96%** |
| Fraud escalated (block/review) | 84% | 75% | **94%** |
| Model flag recall (baseline) | 62% | 62% | 62% |
| Legit wrongly blocked | 0% | 0% | 0% |
| Faithfulness / citation validity | 100% / 100% | 100% / 100% | 100% / 100% |
| Reports by the requested provider | 100% | 82% | 78% |
| Retry rate / schema-failure rate | 0% / n/a | 22% / 17% | 36% / 14% |
| Fallback | 0% | 18% | 22% (to local, then offline) |
| Latency p50 / p95 | 14 ms / 15 ms | 23.1 s / 67.5 s | 9.2 s / 42.5 s |
| $ / case | $0 | $0 | $0.0016 |

Files: `results/offline_20261214T161323Z.json`, `results/claude_20261214T165954Z.json`
(MLflow run `3a6661e1`). The local column is the earlier run on the v1 model (not re-run).
The LLM-as-judge pass was not run for this Claude run (time budget).

First attempt (`results/claude_20261214T163932Z.json`, $0.0629): with `max_tokens` 1024,
35 of 50 Haiku reports were truncated and 98% fell back. The default cap is now 2048.

**Exact Claude spend in this phase (data/copilot/spend.jsonl, 243 requests): $0.143598**
($0.062917 first attempt + $0.080681 final run). No other Claude calls were made.

## Earlier results (2026-12-14, scoring model = XGBoost v1, 22 features)

| Metric | offline | local (qwen3:8b) | claude (opus-5-5, partial) |
|---|---|---|---|
| Action agreement (exact) | 68% | 68% | 70% * |
| Acceptable action | 88% | 82% | 90% * |
| Fraud escalated (block/review) | 81% | 75% | 84% * |
| Model flag recall (baseline) | 62% | 62% | 62% |
| Legit wrongly blocked | 0% | 0% | 0% |
| Faithfulness (final reports) | 100% | 100% | 100% |
| Citation validity | 100% | 100% | 100% |
| Reports by the requested provider | 100% | 82% | 40% (credit ran out) |
| Retry rate (>=1 guardrail rejection) | 0% | 22% | 0% |
| Schema-failure rate (per attempt) | n/a | 17% | 0% |
| Fallback to offline | 0% | 18% | 60% |
| Latency p50 / p95 | 19 ms / 20 ms | 23.1 s / 67.5 s | 18.1 s / 23.9 s ** |
| $ / case | $0 | $0 (GPU power not counted) | $0.076 ** |

\* This column is overall as served, including the 30 cases that fell back to offline after the credit error.
\*\* Measured on the 20 cases Claude actually answered.

Same 20 cases (g001–g020: 12 account takeover, 8 card testing), compared head to head:

| | offline | local | claude |
|---|---|---|---|
| Exact agreement | 75% | 80% | 80% |
| Acceptable agreement | 90% | 90% | 90% |
| Fraud escalated | 90% | 90% | 90% |

Claude reports judged by `claude-sonnet-5-5` (1–5 scale, 20 cases):

| Grounding | Reasoning | Actionability | Clarity | Overall |
|---|---|---|---|---|
| 3.2 | 3.65 | 4.4 | 3.55 | 3.5 |

Offline and local were not judged. A future judge run defaults to the local model at no cost: `--judge` or `--judge-file`.

Files and MLflow runs:

- `results/offline_20261214T152620Z.json`, MLflow run `b684072c`.
- `results/local_20261214T155357Z.json`, MLflow run `38d6be95`. 50 cases took 27 min on a local GPU.
- `results/claude_20261214T153506Z.json`, MLflow run `a25f6a2b`. The file is annotated with `partial`, `metrics_claude_cases` and `comparison_same_cases`.

### Why the Claude run is partial

After 20 cases the API returned
`BadRequestError (HTTP 400): Your credit balance is too low to access the Anthropic API`.
The remaining 30 cases fell back to offline. The guardrail and the fallback worked as designed: every case still got a grounded report. The run was not repeated, because the instruction was to spend as little Anthropic credit as possible.

### Anthropic spend (exact, from response `usage`)

| Run | Model | Input | Output | Cache read | Cache write | $ |
|---|---|---|---|---|---|---|
| Smoke test, 1 case | opus-5-5 (effort medium) | 12 | 3,703 | 34,138 | 15,133 | 0.1566 |
| Golden eval, 21 billed cases | opus-5-5 (effort medium) | 164 | 39,475 | 584,193 | 125,150 | 1.5327 |
| LLM judge, 20 cases | sonnet-5-5 (effort low) | n/a | n/a | n/a | n/a | 0.1572 |
| **Total** | | | | | | **$1.8466** |

Prices per 1M tokens (input / output / cache read / cache write):

- opus-5-5: $4 / $20 / $0.20 / $5.
- sonnet-5-5: $2 / $10 / $0.10 / $2.50.

Judge token counts were not stored, only the dollar cost.

These runs happened before the spend guards existed. The copilot now defaults to:

- The `local` provider.
- `claude-haiku-5-5` with thinking off and effort low.
- `max_tokens` 1024, at most 6 requests per attempt, and 1 guardrail retry.
- A $0.50/day budget.

The same 15 cases on Haiku are estimated at about **$0.05** (`estimate_claude_cost`).

## Which provider to use when

- **offline** (rules, no LLM). Use it for CI, demos without a GPU, and bulk triage. It is instant, free and fully deterministic. It covers patterns already in the playbooks, but its summaries are templated. It is also the fallback for every other provider.
- **local** (Ollama, default). Use it for analyst-facing narratives with no data leaving the host and no per-case cost. On this golden set it matches offline on exact agreement, with free-text reasoning. It is slow on a consumer GPU (p50 23 s) and needs the guardrail more: 22% of cases needed a retry and 18% fell back. It is best for on-demand investigation of single flagged cases.
- **claude** (opt-in). Use it when you need the most reliable tool use and structured output, with no schema failures and no retries in this run, and the best report quality. Data leaves the host and it costs money. Enable it only with `FRAUDSHIELD_COPILOT_PROVIDER=claude`; a key in `.env` alone does nothing. On Haiku with the guards above, expect a few cents per case. The daily budget switches it to local or offline automatically.

None of these run on `/predict`. Investigations run only when someone explicitly calls `POST /copilot/investigate/{id}`. There is no bulk or automatic investigation of alerts.

## How to run

```bash
python -m fraudshield.copilot.golden                       # rebuild golden_cases.jsonl
python -m fraudshield.copilot.evals --provider offline
python -m fraudshield.copilot.evals --provider local       # needs `ollama serve` + qwen3:8b
python -m fraudshield.copilot.evals --provider local --judge        # + local LLM judge ($0)
# Claude: needs FRAUDSHIELD_COPILOT_PROVIDER=claude and ANTHROPIC_API_KEY; prints an estimate
# and aborts above --max-usd (default: the daily budget). Keep it small:
python -m fraudshield.copilot.evals --provider claude --limit 15 --max-usd 0.50
python -m fraudshield.copilot.evals --judge-file results/<file>.json  # judge afterwards
```
