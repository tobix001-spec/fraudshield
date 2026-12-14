"""Evaluate the copilot on the golden set and log the run to MLflow.

    python -m fraudshield.copilot.evals --provider offline
    python -m fraudshield.copilot.evals --provider claude --limit 15 --max-usd 0.50
    python -m fraudshield.copilot.evals --provider local
    python -m fraudshield.copilot.evals --judge-file evals/results/offline_<stamp>.json

Metrics
    action_agreement          recommended action == expected action
    acceptable_agreement      recommended action in the case's acceptable set
    fraud_escalation_recall   fraud cases sent to block or review (vs. model_flag_recall: the
                              model's own flag), legit_false_block_rate, legit_allow_rate
    faithfulness              share of final evidence items grounded in this run's tool facts;
                              invented_features = items naming a field no tool returned
    citation_validity         share of cited section ids that exist in the knowledge base
    schema_failure_rate, retry_rate, fallback_rate   guardrail behaviour of LLM providers
    latency p50/p95, tokens and $ per case (list prices; local = $0, GPU power not counted)
    judge_*                   optional LLM-as-judge rubric (1-5); local Ollama model by default

Results go to evals/results/<provider>_<UTC stamp>.json and to the MLflow experiment
"fraudshield-copilot" (a separate experiment: the model registry is not touched).
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fraudshield.config import PROJECT_ROOT, get_settings
from fraudshield.copilot.agent import Copilot, Investigation
from fraudshield.copilot.claude import cost_usd, describe_api_error, make_client, usage_of
from fraudshield.copilot.config import CopilotSettings
from fraudshield.copilot.golden import GOLDEN_PATH
from fraudshield.copilot.guardrail import faithfulness
from fraudshield.copilot.offline import PATTERN_PLAYBOOK
from fraudshield.copilot.rag import KnowledgeBase
from fraudshield.copilot.tools import CopilotResources, InMemoryCaseStore, SimilarCaseIndex
from fraudshield.features import FEATURE_NAMES
from fraudshield.model_artifact import load_bundle
from fraudshield.schemas import PredictionLogRecord

EXPERIMENT = "fraudshield-copilot"
RESULTS_DIR = PROJECT_ROOT / "evals" / "results"
JUDGE_DIMENSIONS = ("grounding", "reasoning", "actionability", "clarity", "overall")

JUDGE_SYSTEM = """\
You grade case reports written by a fraud-investigation copilot for a human analyst. You see
the facts the copilot's tools returned (model score, threshold, feature values, top feature
contributions) and the report. Score each dimension from 1 (poor) to 5 (excellent):
- grounding: every claim is supported by the facts; nothing invented or misread.
- reasoning: the evidence logically supports the recommended action; conflicting evidence is
  weighed, and uncertainty is acknowledged where it exists.
- actionability: an analyst can act on it quickly (clear action, the key reasons first).
- clarity: concise, specific, well organised; no filler.
- overall: your overall judgement of the report's usefulness to an analyst.
You do not know the true label; judge the report's quality, not whether the case is fraud.
Reply with JSON only."""

JUDGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        **{d: {"type": "integer", "enum": [1, 2, 3, 4, 5]} for d in JUDGE_DIMENSIONS},
        "comment": {"type": "string"},
    },
    "required": [*JUDGE_DIMENSIONS, "comment"],
    "additionalProperties": False,
}


# =========================================================================== data
def load_golden(path: Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def build_case_store(cases: list[dict[str, Any]], model: Any, meta: Any) -> InMemoryCaseStore:
    """Score every golden transaction (and its history) with the model under test."""
    raw: dict[str, dict[str, Any]] = {}
    for case in cases:
        for rec in [*case["history"], case["transaction"]]:
            raw[rec["transaction_id"]] = rec
    items = list(raw.values())
    frame = pd.DataFrame(
        [[r["features"][n] for n in FEATURE_NAMES] for r in items], columns=FEATURE_NAMES
    )
    probs = np.asarray(model.predict_proba(frame))[:, 1]
    threshold = float(meta.threshold)
    records = []
    for rec, p in zip(items, probs, strict=True):
        ts = datetime.fromisoformat(rec["txn_timestamp"])
        records.append(
            PredictionLogRecord(
                transaction_id=rec["transaction_id"],
                user_id=rec["user_id"],
                txn_timestamp=ts,
                scored_at=ts,
                fraud_probability=float(p),
                is_fraud=bool(p >= threshold),
                model_version=str(meta.model_version),
                features=rec["features"],
            )
        )
    return InMemoryCaseStore(records)


# =========================================================================== metrics
def _pct(values: list[float], q: float) -> float | None:
    return float(np.percentile(values, q)) if values else None


def _mean(values: list[float]) -> float | None:
    return float(statistics.fmean(values)) if values else None


def case_result(case: dict[str, Any], inv: Investigation, knowledge: KnowledgeBase) -> dict:
    report = inv.report
    faith, invented = faithfulness(report, inv.toolbox)
    cited = [c.id for c in report.policy_citations]
    valid = [c for c in cited if c in knowledge]
    retrieved = [c for c in cited if c in inv.toolbox.retrieved_policy_ids]
    playbook = PATTERN_PLAYBOOK.get(case["pattern"], "").split("#")[0]
    return {
        "case_id": case["case_id"],
        "category": case["category"],
        "pattern": case["pattern"],
        "detail": case.get("detail"),
        "expected_action": case["expected_action"],
        "acceptable_actions": case["acceptable_actions"],
        "action": report.recommended_action,
        "exact": report.recommended_action == case["expected_action"],
        "acceptable": report.recommended_action in case["acceptable_actions"],
        "suspected_pattern": report.suspected_pattern,
        "fraud_probability": round(report.fraud_probability, 4),
        "flagged": report.flagged,
        "produced_by": report.produced_by,
        "fallback_reason": report.guardrail.fallback_reason,
        "attempts": report.guardrail.attempts,
        "rejections": report.guardrail.rejections,
        "schema_failures": report.guardrail.schema_failures,
        "rejection_errors": report.guardrail.errors[:5],
        "faithfulness": round(faith, 4),
        "invented_features": invented,
        "n_evidence": len(report.evidence),
        "n_citations": len(cited),
        "valid_citations": len(valid),
        "retrieved_citations": len(retrieved),
        "playbook_cited": bool(playbook) and any(c.startswith(playbook + "#") for c in cited),
        "latency_ms": report.latency_ms,
        "llm_turns": report.llm_turns,
        "tool_calls": len(report.tool_calls),
        "usage": report.usage.model_dump(),
        "cost_usd": report.cost_usd,
        "report": report.model_dump(
            mode="json",
            include={
                "summary",
                "suspected_pattern",
                "evidence",
                "policy_citations",
                "recommended_action",
                "confidence",
                "uncertainty_notes",
                "label",
            },
        ),
    }


def aggregate(results: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [r for r in results if "error" not in r]
    fraud = [r for r in ok if r["category"] == "fraud"]
    legit = [r for r in ok if r["category"] != "fraud"]
    attempts = sum(r["attempts"] for r in ok)
    n_cit = sum(r["n_citations"] for r in ok)
    lat = [r["latency_ms"] for r in ok]
    usage = {k: [r["usage"][k] for r in ok] for k in (ok[0]["usage"] if ok else {})}

    def rate(rows: list[dict[str, Any]], pred: Any) -> float | None:
        return sum(1 for r in rows if pred(r)) / len(rows) if rows else None

    by_group: dict[str, Any] = {}
    for key in sorted({r["pattern"] if r["category"] == "fraud" else r["category"] for r in ok}):
        rows = [
            r for r in ok if (r["pattern"] if r["category"] == "fraud" else r["category"]) == key
        ]
        by_group[key] = {
            "n": len(rows),
            "action_agreement": rate(rows, lambda r: r["exact"]),
            "acceptable_agreement": rate(rows, lambda r: r["acceptable"]),
            "actions": dict(Counter(r["action"] for r in rows)),
            "model_flagged": rate(rows, lambda r: r["flagged"]),
        }
    out: dict[str, Any] = {
        "n_cases": len(results),
        "n_errors": len(results) - len(ok),
        "action_agreement": rate(ok, lambda r: r["exact"]),
        "acceptable_agreement": rate(ok, lambda r: r["acceptable"]),
        "fraud_escalation_recall": rate(fraud, lambda r: r["action"] in ("block", "review")),
        "model_flag_recall": rate(fraud, lambda r: r["flagged"]),
        "legit_false_block_rate": rate(legit, lambda r: r["action"] == "block"),
        "legit_allow_rate": rate(legit, lambda r: r["action"] == "allow"),
        "faithfulness": _mean([r["faithfulness"] for r in ok]),
        "fully_faithful_cases": rate(ok, lambda r: r["faithfulness"] == 1.0),
        "invented_features": sum(r["invented_features"] for r in ok),
        "citation_validity": sum(r["valid_citations"] for r in ok) / n_cit if n_cit else None,
        "citation_retrieved_rate": (
            sum(r["retrieved_citations"] for r in ok) / n_cit if n_cit else None
        ),
        "playbook_citation_rate": rate(fraud, lambda r: r["playbook_cited"]),
        "provider_report_rate": rate(ok, lambda r: r["fallback_reason"] is None),
        "fallback_rate": rate(ok, lambda r: r["fallback_reason"] is not None),
        "retry_rate": rate(ok, lambda r: r["rejections"] > 0),
        "schema_failure_rate": (
            sum(r["schema_failures"] for r in ok) / attempts if attempts else None
        ),
        "guardrail_rejections": sum(r["rejections"] for r in ok),
        "latency_ms_p50": _pct(lat, 50),
        "latency_ms_p95": _pct(lat, 95),
        "latency_ms_mean": _mean(lat),
        "llm_turns_mean": _mean([r["llm_turns"] for r in ok]),
        "cost_usd_per_case": _mean([r["cost_usd"] for r in ok]),
        "cost_usd_total": round(sum(r["cost_usd"] for r in ok), 6),
        "tokens_per_case": {k: _mean([float(x) for x in v]) for k, v in usage.items()},
        "by_group": by_group,
    }
    judged = [
        r["judge"] for r in ok if isinstance(r.get("judge"), dict) and "overall" in r["judge"]
    ]
    if judged:
        out["judge"] = {d: _mean([float(j[d]) for j in judged]) for d in JUDGE_DIMENSIONS}
        out["judge"]["n"] = len(judged)
    return out


# =========================================================================== judge
def _judge_content(case_result: dict[str, Any], facts: dict[str, Any]) -> str:
    return (
        "Facts returned by the tools:\n"
        + json.dumps(facts, separators=(",", ":"))
        + "\n\nReport:\n"
        + json.dumps(case_result["report"], separators=(",", ":"))
    )


class LocalJudge:
    """LLM-as-judge on the local Ollama model (default: costs no API credits)."""

    def __init__(self, settings: CopilotSettings, http: Any | None = None) -> None:
        import httpx

        self.model = f"{settings.local_model} (ollama)"
        self._name = settings.local_model
        self._num_ctx = settings.local_num_ctx
        self.http = http or httpx.Client(
            base_url=settings.ollama_url, timeout=settings.local_request_timeout_s
        )
        self.usage_cost = 0.0

    def __call__(self, case_result: dict[str, Any], facts: dict[str, Any]) -> dict[str, Any]:
        body = {
            "model": self._name,
            "stream": False,
            "think": False,
            "format": JUDGE_SCHEMA,
            "options": {"temperature": 0, "seed": 0, "num_ctx": self._num_ctx},
            "messages": [
                {"role": "system", "content": JUDGE_SYSTEM},
                {"role": "user", "content": _judge_content(case_result, facts)},
            ],
        }
        try:
            resp = self.http.post("/api/chat", json=body)
            resp.raise_for_status()
            verdict: dict[str, Any] = json.loads(resp.json()["message"]["content"])
        except Exception as exc:  # judge failures are recorded, never fatal
            return {"error": f"{type(exc).__name__}: {exc}"[:300]}
        return verdict


def make_judge(settings: CopilotSettings) -> Any:
    """Local judge by default; the Claude judge only when explicitly configured."""
    if settings.copilot_judge_provider == "claude":
        return Judge(settings)
    return LocalJudge(settings)


# Rough per-case Claude token profile used for the pre-run cost estimate (measured on the
# smoke run: ~4 turns, cached system prompt, <=max_tokens output per turn).
EST_TURNS_PER_CASE = 4
EST_FRESH_INPUT_PER_TURN = 2500


def estimate_claude_cost(settings: CopilotSettings, knowledge: KnowledgeBase, n: int) -> float:
    """Upper-ish estimate of a Claude eval run in USD, priced from settings and pricing."""
    from fraudshield.copilot.claude import CHARS_PER_TOKEN, PRICING
    from fraudshield.copilot.prompts import system_prompt

    p_in, p_out, p_read, p_write = PRICING.get(
        settings.copilot_claude_model, PRICING["claude-opus-5-5"]
    )
    sys_tokens = len(system_prompt(knowledge, include_full_knowledge=True)) / CHARS_PER_TOKEN
    per_case = (
        sys_tokens * p_read * EST_TURNS_PER_CASE
        + EST_FRESH_INPUT_PER_TURN * p_in * EST_TURNS_PER_CASE
        + settings.copilot_max_tokens * p_out * EST_TURNS_PER_CASE
    ) / 1e6
    first_write = sys_tokens * p_write / 1e6
    return round(first_write + per_case * n, 4)


class Judge:
    """LLM-as-judge (Anthropic). Opt-in only (copilot_judge_provider=claude); cheap model."""

    def __init__(self, settings: CopilotSettings, client: Any | None = None) -> None:
        self.model = settings.copilot_judge_model
        self.client = client or make_client(settings)
        self.usage_cost = 0.0
        self.max_tokens = settings.copilot_max_tokens

    def __call__(self, case_result: dict[str, Any], facts: dict[str, Any]) -> dict[str, Any]:
        import anthropic

        content = _judge_content(case_result, facts)
        try:
            resp = self.client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=[
                    {"type": "text", "text": JUDGE_SYSTEM, "cache_control": {"type": "ephemeral"}}
                ],
                messages=[{"role": "user", "content": content}],
                output_config={
                    "effort": "low",
                    "format": {"type": "json_schema", "schema": JUDGE_SCHEMA},
                },
            )
        except anthropic.APIError as exc:
            return {"error": describe_api_error(exc)}
        self.usage_cost += cost_usd(self.model, usage_of(resp))
        if resp.stop_reason != "end_turn":
            return {"error": f"judge stop_reason={resp.stop_reason}"}
        text = next((b.text for b in resp.content if getattr(b, "type", None) == "text"), "{}")
        verdict: dict[str, Any] = json.loads(text)
        return verdict


def judge_facts(store: InMemoryCaseStore, case: dict[str, Any], threshold: float) -> dict:
    rec = store.get(case["transaction"]["transaction_id"])
    assert rec is not None
    return {
        "transaction_id": rec.transaction_id,
        "fraud_probability": round(rec.fraud_probability, 4),
        "threshold": round(threshold, 4),
        "flagged": rec.is_fraud,
        "features": {k: round(v, 4) for k, v in rec.features.items()},
    }


# =========================================================================== runner
def run_eval(
    provider: str,
    golden_path: Path = GOLDEN_PATH,
    model_dir: Path | None = None,
    out_dir: Path = RESULTS_DIR,
    limit: int | None = None,
    judge: bool = False,
    log_mlflow: bool = True,
    tracking_uri: str | None = None,
    settings: CopilotSettings | None = None,
    copilot: Copilot | None = None,
    judge_fn: Any | None = None,
    max_usd: float | None = None,
) -> dict[str, Any]:
    """Run the golden set through one provider; write and return the result document.

    For provider=claude the run is refused up front when the estimated cost exceeds
    `max_usd` (default: the daily budget); the BudgetGuard also caps actual spend.
    """
    settings = settings or CopilotSettings()
    cases = load_golden(golden_path)[: limit or None]
    if settings.resolve_provider(provider) == "claude":
        if not settings.claude_enabled:
            raise SystemExit("Claude is opt-in: set FRAUDSHIELD_COPILOT_PROVIDER=claude first")
        cap = settings.copilot_max_usd_per_day if max_usd is None else max_usd
        est = estimate_claude_cost(
            settings, KnowledgeBase.from_dir(settings.knowledge_dir), len(cases)
        )
        print(f"estimated Claude cost for {len(cases)} cases: ${est:.4f} (cap ${cap:.2f})")
        if est > cap:
            raise SystemExit(f"aborting: estimated ${est:.4f} exceeds cap ${cap:.2f}")
    model, meta = load_bundle(model_dir or get_settings().artifacts_dir / "model")
    store = build_case_store(cases, model, meta)
    knowledge = KnowledgeBase.from_dir(settings.knowledge_dir)
    if copilot is None:
        resources = CopilotResources(
            store=store,
            model_getter=lambda: (model, meta),
            knowledge=knowledge,
            similar_factory=lambda: SimilarCaseIndex.from_simulator(
                settings.similar_cases_users,
                settings.similar_cases_days,
                settings.similar_cases_seed,
            ),
        )
        copilot = Copilot(settings, resources)
    resolved = settings.resolve_provider(provider)
    copilot.resources.similar  # noqa: B018 - build the k-NN library before timing cases
    judge_impl = judge_fn or (make_judge(settings) if judge else None)

    results: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for i, case in enumerate(cases, start=1):
        tid = case["transaction"]["transaction_id"]
        try:
            inv = copilot.run(tid, resolved)
        except Exception as exc:
            results.append(
                {
                    "case_id": case["case_id"],
                    "category": case["category"],
                    "pattern": case["pattern"],
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            print(f"[{i}/{len(cases)}] {case['case_id']} ERROR {type(exc).__name__}: {exc}")
            continue
        res = case_result(case, inv, knowledge)
        if judge_impl is not None:
            res["judge"] = judge_impl(res, judge_facts(store, case, float(meta.threshold)))
        results.append(res)
        print(
            f"[{i}/{len(cases)}] {res['case_id']} {res['category']:<10} {res['pattern']:<16} "
            f"expected={res['expected_action']:<6} got={res['action']:<6} "
            f"by={res['produced_by']:<7} rej={res['rejections']} {res['latency_ms']:.0f} ms"
        )

    backend_model = None if resolved == "offline" else copilot.backend(resolved).model
    doc: dict[str, Any] = {
        "provider": resolved,
        "model": backend_model,
        "prompt_version": "offline-rules-v1" if resolved == "offline" else _prompt_version(),
        "effort": settings.copilot_effort if resolved == "claude" else None,
        "judge_model": getattr(judge_impl, "model", None),
        "judge_cost_usd": round(getattr(judge_impl, "usage_cost", 0.0), 6) or None,
        "scoring_model_version": str(meta.model_version),
        "scoring_model_type": meta.model_type,
        "golden_set": str(Path(golden_path).relative_to(PROJECT_ROOT))
        if Path(golden_path).is_relative_to(PROJECT_ROOT)
        else str(golden_path),
        "run_at": datetime.now(UTC).isoformat(),
        "wall_time_s": round(time.perf_counter() - t0, 1),
        "metrics": aggregate(results),
        "cases": results,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{resolved}_{datetime.now(UTC):%Y%m%dT%H%M%SZ}.json"
    out_path.write_text(json.dumps(doc, indent=2, default=str), encoding="utf-8")
    doc["path"] = str(out_path)
    if log_mlflow:
        doc["mlflow_run_id"] = log_to_mlflow(doc, tracking_uri)
    return doc


def _prompt_version() -> str:
    from fraudshield.copilot.prompts import PROMPT_VERSION

    return PROMPT_VERSION


def _flat_metrics(metrics: dict[str, Any], prefix: str = "") -> dict[str, float]:
    out: dict[str, float] = {}
    for k, v in metrics.items():
        if isinstance(v, dict):
            out.update(_flat_metrics(v, f"{prefix}{k}."))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[f"{prefix}{k}"] = float(v)
    return out


def log_to_mlflow(doc: dict[str, Any], tracking_uri: str | None = None) -> str | None:
    """Log one eval run to the `fraudshield-copilot` experiment (registry untouched)."""
    import mlflow

    mlflow.set_tracking_uri(tracking_uri or get_settings().mlflow_tracking_uri)
    mlflow.set_experiment(EXPERIMENT)
    name = f"{doc['provider']}:{doc['model'] or 'rules'}:{doc['prompt_version']}"
    with mlflow.start_run(run_name=name) as run:
        mlflow.log_params(
            {
                k: doc[k]
                for k in (
                    "provider",
                    "model",
                    "prompt_version",
                    "effort",
                    "judge_model",
                    "scoring_model_version",
                    "golden_set",
                )
            }
            | {"n_cases": doc["metrics"]["n_cases"]}
        )
        mlflow.log_metrics(_flat_metrics(doc["metrics"]))
        mlflow.log_dict({k: v for k, v in doc.items() if k != "path"}, "eval_result.json")
        return str(run.info.run_id)


def judge_file(path: Path, settings: CopilotSettings | None = None) -> dict[str, Any]:
    """Add LLM-judge scores to an existing results file (reports are stored per case)."""
    settings = settings or CopilotSettings()
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    cases = {c["case_id"]: c for c in load_golden(PROJECT_ROOT / doc["golden_set"])}
    model, meta = load_bundle(get_settings().artifacts_dir / "model")
    store = build_case_store(list(cases.values()), model, meta)
    judge = make_judge(settings)
    for res in doc["cases"]:
        if "error" not in res:
            res["judge"] = judge(res, judge_facts(store, cases[res["case_id"]], meta.threshold))
    doc["judge_model"] = judge.model
    doc["judge_cost_usd"] = round(judge.usage_cost, 6)
    doc["metrics"] = aggregate(doc["cases"])
    Path(path).write_text(json.dumps(doc, indent=2, default=str), encoding="utf-8")
    return doc


def _summary_line(doc: dict[str, Any]) -> str:
    m = doc["metrics"]
    keys = (
        "action_agreement",
        "acceptable_agreement",
        "fraud_escalation_recall",
        "legit_false_block_rate",
        "faithfulness",
        "citation_validity",
        "fallback_rate",
        "latency_ms_p50",
        "latency_ms_p95",
        "cost_usd_per_case",
    )
    parts = [f"{k}={m[k]:.3f}" if isinstance(m.get(k), float) else f"{k}={m.get(k)}" for k in keys]
    return " ".join(parts)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--provider", choices=["auto", "offline", "claude", "local"], default="offline")
    p.add_argument("--max-usd", type=float, default=None, help="abort claude runs above this")
    p.add_argument("--golden", type=Path, default=GOLDEN_PATH)
    p.add_argument("--model-dir", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--judge", action="store_true", help="LLM-as-judge (local model by default)")
    p.add_argument("--judge-file", type=Path, default=None, help="judge an existing results file")
    p.add_argument("--no-mlflow", action="store_true")
    p.add_argument("--tracking-uri", default=None)
    a = p.parse_args()
    if a.judge_file is not None:
        doc = judge_file(a.judge_file)
        print(f"judged {a.judge_file}: {doc['metrics'].get('judge')}")
        return
    doc = run_eval(
        a.provider,
        a.golden,
        a.model_dir,
        a.out_dir,
        a.limit,
        judge=a.judge,
        log_mlflow=not a.no_mlflow,
        tracking_uri=a.tracking_uri,
        max_usd=a.max_usd,
    )
    print(_summary_line(doc))
    print(f"results -> {doc['path']}  mlflow run: {doc.get('mlflow_run_id')}")


if __name__ == "__main__":
    main()
