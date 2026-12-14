"""Unit tests for the investigation copilot (no network: Anthropic and Ollama are mocked)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pandas as pd
import pytest

from fraudshield.config import PROJECT_ROOT
from fraudshield.copilot.agent import CaseNotFoundError, Copilot
from fraudshield.copilot.claude import ClaudeBackend, cost_usd
from fraudshield.copilot.config import CopilotSettings
from fraudshield.copilot.evals import aggregate, run_eval
from fraudshield.copilot.golden import build_golden_cases, write_jsonl
from fraudshield.copilot.guardrail import faithfulness, validate_report
from fraudshield.copilot.local import OllamaBackend
from fraudshield.copilot.offline import OFFLINE_LABEL, decide, pattern_hypothesis
from fraudshield.copilot.rag import KnowledgeBase
from fraudshield.copilot.schemas import CaseReportBody, UsageStats
from fraudshield.copilot.tools import (
    CopilotResources,
    InMemoryCaseStore,
    SimilarCaseIndex,
    ToolBox,
)
from fraudshield.data import generate_transactions
from fraudshield.features import FEATURE_NAMES, build_offline_features
from fraudshield.model_artifact import ModelMetadata, save_bundle
from fraudshield.schemas import PredictionLogRecord

KNOWLEDGE_DIR = PROJECT_ROOT / "knowledge"
TID = "t_case"


# =========================================================================== fixtures
@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return build_offline_features(generate_transactions(n_users=80, days=5, victim_rate=0.3))


@pytest.fixture(scope="module")
def bundle(frame: pd.DataFrame, tmp_path_factory: pytest.TempPathFactory):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    model.fit(frame[FEATURE_NAMES], frame["is_fraud"])
    meta = ModelMetadata(model_version="cop-lr-1", threshold=0.5, model_type="logistic_regression")
    model_dir = tmp_path_factory.mktemp("bundle") / "model"
    save_bundle(model, meta, model_dir)
    return model, meta, model_dir


@pytest.fixture(scope="module")
def knowledge() -> KnowledgeBase:
    return KnowledgeBase.from_dir(KNOWLEDGE_DIR)


@pytest.fixture(scope="module")
def similar() -> SimilarCaseIndex:
    return SimilarCaseIndex.from_simulator(n_users=60, days=5, seed=3)


def _features(**overrides: float) -> dict[str, float]:
    f = dict.fromkeys(FEATURE_NAMES, 0.0)
    f.update(
        amount=480.0,
        log_amount=6.17,
        hour_of_day=13.0,
        type_TRANSFER=1.0,
        user_total_txns=20.0,
        user_avg_amount=60.0,
        amount_to_avg_ratio=8.0,
        seconds_since_last_txn=300.0,
        user_txn_count_1h=1.0,
        user_txn_count_24h=3.0,
        user_amount_sum_1h=400.0,
        user_amount_sum_24h=520.0,
        is_new_merchant=1.0,
        is_new_device=1.0,
        user_n_devices=1.0,
        is_foreign=1.0,
        is_new_country=1.0,
    )
    f.update(overrides)
    return f


@pytest.fixture
def store(bundle) -> InMemoryCaseStore:
    model, meta, _ = bundle
    t0 = datetime(2026, 2, 1, 12, tzinfo=UTC)
    records = []
    for i, feats in enumerate(
        [_features(amount=40.0, amount_to_avg_ratio=0.7, is_new_device=0.0), _features()]
    ):
        p = float(
            model.predict_proba(pd.DataFrame([feats], columns=FEATURE_NAMES)[FEATURE_NAMES])[0, 1]
        )
        records.append(
            PredictionLogRecord(
                transaction_id="t_prev" if i == 0 else TID,
                user_id="u_1",
                txn_timestamp=t0 + timedelta(minutes=10 * i),
                scored_at=t0 + timedelta(minutes=10 * i),
                fraud_probability=p,
                is_fraud=p >= meta.threshold,
                model_version=meta.model_version,
                features=feats,
            )
        )
    return InMemoryCaseStore(records)


@pytest.fixture
def resources(store, bundle, knowledge, similar) -> CopilotResources:
    model, meta, _ = bundle
    return CopilotResources(store, lambda: (model, meta), knowledge, lambda: similar)


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> CopilotSettings:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    return CopilotSettings(
        _env_file=None,
        copilot_provider="offline",
        knowledge_dir=KNOWLEDGE_DIR,
        copilot_max_retries=1,
        ollama_url="http://127.0.0.1:9",  # nothing listens: local fallback fails fast
        copilot_spend_path=tmp_path / "spend.jsonl",
        similar_cases_users=60,
        similar_cases_days=5,
        similar_cases_seed=3,
        copilot_reports_path=tmp_path / "reports.jsonl",
        copilot_feedback_path=tmp_path / "feedback.jsonl",
    )


def grounded_report(store: InMemoryCaseStore, action: str = "block") -> dict[str, Any]:
    rec = store.get(TID)
    assert rec is not None
    return {
        "summary": "Large transfer from a new device abroad, scored high.",
        "suspected_pattern": "account_takeover",
        "evidence": [
            {
                "claim": "Score is high",
                "source_tool": "get_transaction",
                "feature": "fraud_probability",
                "value": round(rec.fraud_probability, 4),
            },
            {
                "claim": "Amount is 8x the user's average",
                "source_tool": "get_transaction",
                "feature": "amount_to_avg_ratio",
                "value": 8.0,
            },
            {
                "claim": "New device",
                "source_tool": "get_transaction",
                "feature": None,
                "value": None,
            },
        ],
        "policy_citations": [
            {"id": "playbook_account_takeover#key-signals", "reason": "ATO signals"}
        ],
        "recommended_action": action,
        "confidence": 0.85,
        "uncertainty_notes": ["synthetic data"],
    }


def invented_report(store: InMemoryCaseStore) -> dict[str, Any]:
    report = grounded_report(store)
    report["evidence"].append(
        {
            "claim": "Merchant risk score is high",
            "source_tool": "get_transaction",
            "feature": "merchant_risk_score",
            "value": 0.97,
        }
    )
    return report


# =========================================================================== settings
def test_settings_reads_key_alias_and_resolves_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-not-a-real-key")
    s = CopilotSettings(_env_file=None)
    assert s.has_anthropic_key
    # A key alone never enables Claude: the default is local, auto means local.
    assert not s.claude_enabled
    assert s.resolve_provider(None) == "local" and s.resolve_provider("auto") == "local"
    assert s.copilot_claude_model == "claude-haiku-5-5" and s.copilot_max_tokens <= 2048
    assert s.copilot_max_usd_per_day == 0.50 and s.copilot_max_tool_turns <= 6
    assert s.max_retries_for("claude") == 1
    assert "sk-test" not in repr(s) and "sk-test" not in s.model_dump_json()
    assert CopilotSettings(_env_file=None, copilot_provider="claude").claude_enabled
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    s = CopilotSettings(_env_file=None)
    assert s.resolve_provider("local") == "local"
    with pytest.raises(ValueError):
        s.resolve_provider("gpt")


# =========================================================================== retrieval
def test_knowledge_base_chunks_and_search(knowledge: KnowledgeBase) -> None:
    assert len(knowledge.documents) >= 6
    assert "escalation_policy#decision-matrix" in knowledge
    hits = knowledge.search("rapid tiny payments at new merchants card testing", top_k=3)
    assert hits and hits[0][0].doc == "playbook_card_testing"
    ato = knowledge.search("burst of large transfers from a new device abroad", top_k=3)
    assert any(c.doc == "playbook_account_takeover" for c, _ in ato)
    assert knowledge.search("zzzz qqqq", top_k=3) == []
    assert "fictional" not in knowledge.full_text().lower()  # disclaimer lines are not chunked


# =========================================================================== tools
def test_tool_dispatch_records_calls_and_facts(resources: CopilotResources) -> None:
    tb = ToolBox(resources)
    txn = tb.call("get_transaction", {"transaction_id": TID})
    assert txn["features"]["amount_to_avg_ratio"] == 8.0 and txn["threshold"] == 0.5
    hist = tb.call("get_user_history", {"transaction_id": TID, "limit": 5})
    assert hist["history_count"] == 1 and hist["transactions"][0]["transaction_id"] == "t_prev"
    expl = tb.call("explain_prediction", {"transaction_id": TID, "top_k": 4})
    assert len(expl["contributions"]) == 4 and expl["units"] == "log-odds"
    sim = tb.call("find_similar_cases", {"transaction_id": TID, "k": 5})
    assert sim["k"] == 5 and 0.0 <= sim["similar_fraud_share"] <= 1.0
    pol = tb.call("search_policies", {"query": "account takeover", "top_k": 2})
    assert pol["results"] and tb.retrieved_policy_ids

    missing = tb.call("get_transaction", {"transaction_id": "nope"})
    unknown = tb.call("drop_tables", {})
    bad_args = tb.call("get_transaction", {"txn": TID})
    assert all("error" in r for r in (missing, unknown, bad_args))
    assert [c.ok for c in tb.calls] == [True] * 5 + [False] * 3
    assert tb.facts["get_transaction"]["amount_to_avg_ratio"] == [8.0]
    assert "similar_fraud_share" in tb.facts["find_similar_cases"]
    # Every returned field counts as a fact, incl. booleans and nested numeric dicts.
    assert tb.facts["get_transaction"]["flagged"] in ([0.0], [1.0])
    assert sum(tb.facts["find_similar_cases"]["pattern_counts"]) == 5
    assert "txn_type" in tb.facts["get_transaction"]  # non-numeric field: name only
    top = expl["contributions"][0]
    assert tb.facts["explain_prediction"][top["feature"]][-2:] == [
        top["value"],
        top["contribution"],
    ]


# =========================================================================== guardrail
def test_guardrail_accepts_grounded_and_rejects_invented(resources, store, knowledge) -> None:
    tb = ToolBox(resources)
    tb.call("get_transaction", {"transaction_id": TID})
    ok = validate_report(json.dumps(grounded_report(store)), tb, knowledge)
    assert ok.ok, ok.errors

    bad = validate_report(invented_report(store), tb, knowledge)
    assert not bad.ok and not bad.schema_failure
    assert any("merchant_risk_score" in e for e in bad.errors)

    wrong_value = grounded_report(store)
    wrong_value["evidence"][1]["value"] = 3.0
    assert any("does not match" in e for e in validate_report(wrong_value, tb, knowledge).errors)

    uncalled = grounded_report(store)
    uncalled["evidence"][0]["source_tool"] = "find_similar_cases"
    assert any("not called" in e for e in validate_report(uncalled, tb, knowledge).errors)

    bad_cite = grounded_report(store)
    bad_cite["policy_citations"] = [{"id": "made_up#policy", "reason": ""}]
    assert any("made_up#policy" in e for e in validate_report(bad_cite, tb, knowledge).errors)

    schema = validate_report("not json at all", tb, knowledge)
    assert schema.schema_failure and schema.report is None
    fenced = validate_report(
        "```json\n" + json.dumps(grounded_report(store)) + "\n```", tb, knowledge
    )
    assert fenced.ok

    report = CaseReportBody.model_validate(invented_report(store))
    share, invented = faithfulness(report, tb)
    assert invented == 1 and share == pytest.approx(3 / 4)


# =========================================================================== offline
def test_offline_rules() -> None:
    assert pattern_hypothesis(_features()) == "account_takeover"
    burst = _features(
        is_new_device=0.0,
        is_foreign=0.0,
        user_txn_count_1h=2.0,
        type_TRANSFER=0.0,
        type_CASH_OUT=1.0,
    )
    assert pattern_hypothesis(burst) == "account_takeover"
    ct = _features(type_TRANSFER=0.0, type_PAYMENT=1.0, user_txn_count_1h=4.0, is_new_device=0.0)
    assert pattern_hypothesis(ct) == "card_testing"
    stealth = _features(
        type_TRANSFER=0.0,
        type_PAYMENT=1.0,
        amount_to_avg_ratio=2.5,
        is_new_device=0.0,
        is_foreign=0.0,
        is_new_country=0.0,
        user_txn_count_1h=0.0,
    )
    assert pattern_hypothesis(stealth) == "stealth"
    assert decide(0.95, 0.4, "account_takeover", 3, 0.9) == "block"
    assert decide(0.5, 0.4, "none", 0, 0.1) == "review"
    assert decide(0.01, 0.4, "stealth", 1, 0.2) == "review"
    assert decide(0.01, 0.4, "none", 1, 0.1) == "allow"


def test_offline_report_is_grounded_and_deterministic(resources, settings) -> None:
    copilot = Copilot(settings, resources)
    a = copilot.run(TID, "offline")
    b = copilot.run(TID, "offline")
    assert a.report.label == OFFLINE_LABEL and a.report.produced_by == "offline"
    assert a.report.model is None and a.report.cost_usd == 0.0
    assert a.report.recommended_action == b.report.recommended_action
    assert [e.claim for e in a.report.evidence] == [e.claim for e in b.report.evidence]
    assert faithfulness(a.report, a.toolbox) == (1.0, 0)
    assert all(c.id in resources.knowledge for c in a.report.policy_citations)
    assert {c.tool for c in a.report.tool_calls} == {
        "get_transaction",
        "explain_prediction",
        "get_user_history",
        "find_similar_cases",
        "search_policies",
    }
    with pytest.raises(CaseNotFoundError):
        copilot.run("unknown", "offline")


# =========================================================================== claude (mocked)
def _usage(i: int = 100, o: int = 20, r: int = 0, w: int = 0) -> SimpleNamespace:
    return SimpleNamespace(
        input_tokens=i, output_tokens=o, cache_read_input_tokens=r, cache_creation_input_tokens=w
    )


def _tool_turn(*calls: tuple[str, dict[str, Any]]) -> SimpleNamespace:
    content = [
        SimpleNamespace(type="tool_use", id=f"tu{i}", name=name, input=args)
        for i, (name, args) in enumerate(calls)
    ]
    return SimpleNamespace(stop_reason="tool_use", content=content, usage=_usage(w=900))


def _final(report: dict[str, Any] | str) -> SimpleNamespace:
    text = report if isinstance(report, str) else json.dumps(report)
    return SimpleNamespace(
        stop_reason="end_turn",
        content=[SimpleNamespace(type="text", text=text)],
        usage=_usage(r=900),
    )


class FakeMessages:
    def __init__(self, responses: list[Any]) -> None:
        self.responses = list(responses)
        self.requests: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})
        nxt = self.responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


def _claude(settings, knowledge, responses, budget=None) -> tuple[ClaudeBackend, FakeMessages]:
    fake = FakeMessages(responses)
    client = SimpleNamespace(beta=SimpleNamespace(messages=fake))
    return ClaudeBackend(settings, knowledge, client=client, budget=budget), fake


def test_claude_tool_loop_produces_grounded_report(resources, settings, knowledge, store) -> None:
    backend, fake = _claude(
        settings,
        knowledge,
        [
            _tool_turn(
                ("get_transaction", {"transaction_id": TID}),
                ("explain_prediction", {"transaction_id": TID, "top_k": 5}),
            ),
            _final(grounded_report(store)),
        ],
    )
    report = Copilot(settings, resources, {"claude": backend}).investigate(TID, "claude")
    assert report.produced_by == "claude" and report.label == "claude (claude-haiku-5-5)"
    assert report.recommended_action == "block" and report.guardrail.rejections == 0
    assert report.llm_turns == 2 and [c.tool for c in report.tool_calls] == [
        "get_transaction",
        "explain_prediction",
    ]
    assert report.usage == UsageStats(
        input_tokens=200,
        output_tokens=40,
        cache_read_input_tokens=900,
        cache_creation_input_tokens=900,
    )
    assert report.cost_usd == cost_usd("claude-haiku-5-5", report.usage) > 0
    # The spend lands in the daily budget ledger.
    assert backend.budget.spent_today() == pytest.approx(report.cost_usd, abs=1e-6)

    first, second = fake.requests
    assert first["model"] == "claude-haiku-5-5"
    assert first["max_tokens"] == 2048 and first["output_config"]["effort"] == "low"
    assert first["thinking"] == {"type": "disabled"}  # Haiku: no thinking tokens
    assert "betas" not in first and "fallbacks" not in first  # no server fallback on Haiku
    assert first["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert first["cache_control"] == {"type": "ephemeral"}
    assert first["output_config"]["format"]["type"] == "json_schema"
    assert all(t["strict"] for t in first["tools"])
    assert "escalation_policy#decision-matrix" in first["system"][0]["text"]  # cached knowledge
    # Tool results of one turn go back together in one user message, after the assistant turn.
    results = second["messages"][-1]["content"]
    assert [r["tool_use_id"] for r in results] == ["tu0", "tu1"]
    assert json.loads(results[0]["content"])["transaction_id"] == TID


def test_claude_invented_feature_is_rejected_then_retried(resources, settings, knowledge, store):
    backend, fake = _claude(
        settings,
        knowledge,
        [
            _tool_turn(("get_transaction", {"transaction_id": TID})),
            _final(invented_report(store)),
            _final(grounded_report(store, action="review")),
        ],
    )
    report = Copilot(settings, resources, {"claude": backend}).investigate(TID, "claude")
    assert report.produced_by == "claude" and report.recommended_action == "review"
    assert report.guardrail.attempts == 2 and report.guardrail.rejections == 1
    retry_msg = fake.requests[-1]["messages"][-1]
    assert retry_msg["role"] == "user" and "merchant_risk_score" in retry_msg["content"]


def test_claude_keeps_failing_guardrail_falls_back_to_offline(
    resources, settings, knowledge, store
):
    backend, _ = _claude(
        settings,
        knowledge,
        [
            _tool_turn(("get_transaction", {"transaction_id": TID})),
            _final(invented_report(store)),
            _final("this is not a report"),
        ],
    )
    report = Copilot(settings, resources, {"claude": backend}).investigate(TID, "claude")
    assert report.provider == "claude" and report.produced_by == "offline"
    assert report.label.startswith(OFFLINE_LABEL) and "fallback" in report.label
    # Exactly one retry against Claude, then local (unreachable here), then offline.
    assert report.guardrail.rejections == 2 and report.guardrail.schema_failures == 1
    reason = report.guardrail.fallback_reason or ""
    assert reason.startswith("claude: guardrail rejected 2") and "local:" in reason
    assert report.cost_usd > 0  # tokens were still spent


def test_claude_budget_guard_refuses_calls_and_falls_back(resources, settings, knowledge) -> None:
    from fraudshield.copilot.budget import BudgetGuard

    budget = BudgetGuard(settings.copilot_spend_path, max_usd_per_day=0.01)
    budget.record(0.0099, "claude-haiku-5-5")  # earlier spend today, persisted to the ledger
    assert BudgetGuard(settings.copilot_spend_path, 0.01).spent_today() == pytest.approx(0.0099)
    backend, fake = _claude(settings, knowledge, [], budget=budget)
    report = Copilot(settings, resources, {"claude": backend}).investigate(TID, "claude")
    assert fake.requests == []  # refused before any request was sent
    assert report.produced_by == "offline" and report.cost_usd == 0.0
    assert "budget" in (report.guardrail.fallback_reason or "").lower()


def test_claude_api_error_and_refusal_fall_back(resources, settings, knowledge) -> None:
    import anthropic
    import httpx2

    err = anthropic.APIConnectionError(request=httpx2.Request("POST", "https://api.invalid"))
    backend, _ = _claude(settings, knowledge, [err])
    report = Copilot(settings, resources, {"claude": backend}).investigate(TID, "claude")
    assert report.produced_by == "offline"
    assert "APIConnectionError" in (report.guardrail.fallback_reason or "")

    refusal = SimpleNamespace(
        stop_reason="refusal",
        content=[],
        usage=_usage(),
        stop_details=SimpleNamespace(category="cyber"),
    )
    backend, _ = _claude(settings, knowledge, [refusal])
    report = Copilot(settings, resources, {"claude": backend}).investigate(TID, "claude")
    assert report.produced_by == "offline" and "refused" in (report.guardrail.fallback_reason or "")


# =========================================================================== local (mocked)
def _ollama(settings, knowledge, replies: list[dict[str, Any]]):
    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/chat"
        requests.append(json.loads(request.content))
        msg = replies.pop(0)
        return httpx.Response(
            200, json={"message": msg, "prompt_eval_count": 300, "eval_count": 50, "done": True}
        )

    http = httpx.Client(transport=httpx.MockTransport(handler))
    return OllamaBackend(settings, knowledge, http=http), requests


def test_local_provider_tool_calls_then_schema_constrained_report(
    resources, settings, knowledge, store
) -> None:
    backend, requests = _ollama(
        settings,
        knowledge,
        [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"function": {"name": "get_transaction", "arguments": {"transaction_id": TID}}}
                ],
            },
            {"role": "assistant", "content": "I have what I need."},
            {"role": "assistant", "content": "not json"},  # schema failure -> repair retry
            {"role": "assistant", "content": "Done."},
            {"role": "assistant", "content": json.dumps(grounded_report(store))},
        ],
    )
    report = Copilot(settings, resources, {"local": backend}).investigate(TID, "local")
    assert report.produced_by == "local" and report.label == "local (qwen3:8b via Ollama)"
    assert report.cost_usd == 0.0 and report.usage.input_tokens == 5 * 300
    assert report.guardrail.schema_failures == 1 and report.guardrail.attempts == 2
    tool_req, _, report_req, _, _ = requests
    assert tool_req["tools"] and "format" not in tool_req and tool_req["think"] is False
    assert report_req["format"]["required"][0] == "summary" and "tools" not in report_req
    assert any(
        m["role"] == "tool" and m["tool_name"] == "get_transaction" for m in report_req["messages"]
    )


def test_local_provider_unreachable_falls_back(resources, settings, knowledge) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    backend = OllamaBackend(
        settings, knowledge, http=httpx.Client(transport=httpx.MockTransport(handler))
    )
    report = Copilot(settings, resources, {"local": backend}).investigate(TID, "local")
    assert report.produced_by == "offline" and "Ollama unreachable" in (
        report.guardrail.fallback_reason or ""
    )


# =========================================================================== evals
def test_aggregate_metrics() -> None:
    def row(cat, pattern, expected, action, flagged, faith=1.0, rej=0, lat=10.0, cost=0.0):
        return {
            "case_id": "x",
            "category": cat,
            "pattern": pattern,
            "expected_action": expected,
            "acceptable_actions": [expected, "review"],
            "action": action,
            "exact": action == expected,
            "acceptable": action in (expected, "review"),
            "flagged": flagged,
            "faithfulness": faith,
            "invented_features": 0 if faith == 1 else 1,
            "n_citations": 2,
            "valid_citations": 2,
            "retrieved_citations": 1,
            "playbook_cited": True,
            "fallback_reason": None,
            "rejections": rej,
            "schema_failures": 0,
            "attempts": 1 + rej,
            "latency_ms": lat,
            "llm_turns": 2,
            "cost_usd": cost,
            "usage": {"input_tokens": 10, "output_tokens": 5},
        }

    m = aggregate(
        [
            row("fraud", "card_testing", "block", "block", True, lat=10),
            row("fraud", "stealth", "review", "allow", False, faith=0.5, rej=1, lat=30),
            row("legit", "none", "allow", "allow", False, cost=0.02, lat=20),
            row("hard_legit", "none", "allow", "block", True, lat=40),
        ]
    )
    assert m["action_agreement"] == 0.5 and m["fraud_escalation_recall"] == 0.5
    assert m["model_flag_recall"] == 0.5 and m["legit_false_block_rate"] == 0.5
    assert m["faithfulness"] == pytest.approx(0.875) and m["invented_features"] == 1
    assert m["retry_rate"] == 0.25 and m["citation_validity"] == 1.0
    assert m["latency_ms_p50"] == 25.0 and m["cost_usd_per_case"] == pytest.approx(0.005)
    assert m["by_group"]["stealth"]["actions"] == {"allow": 1}


def test_golden_builder_and_offline_eval_logs_to_mlflow(bundle, settings, tmp_path) -> None:
    import mlflow

    cases = build_golden_cases(seed=11, n_users=120, days=10)
    assert {c["category"] for c in cases} >= {"fraud", "hard_legit", "legit"}
    assert all(c["expected_action"] in c["acceptable_actions"] for c in cases)
    golden = tmp_path / "golden.jsonl"
    write_jsonl(cases[:8], golden)
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    doc = run_eval(
        "offline",
        golden,
        bundle[2],
        tmp_path / "results",
        settings=settings,
        tracking_uri=uri,
    )
    assert doc["metrics"]["n_cases"] == 8 and doc["metrics"]["n_errors"] == 0
    assert doc["metrics"]["faithfulness"] == 1.0 and doc["metrics"]["citation_validity"] == 1.0
    assert Path(doc["path"]).exists() and Path(doc["path"]).name.startswith("offline_")
    mlflow.set_tracking_uri(uri)
    run = mlflow.get_run(doc["mlflow_run_id"])
    assert run.data.params["provider"] == "offline"
    assert "action_agreement" in run.data.metrics


def test_local_judge_and_claude_cost_estimate(settings, knowledge) -> None:
    from fraudshield.copilot.evals import LocalJudge, estimate_claude_cost

    verdict = {"faithfulness": 5, "policy_use": 4, "actionability": 4, "overall": 4}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["format"]["type"] == "object" and "tools" not in body
        return httpx.Response(200, json={"message": {"content": json.dumps(verdict)}})

    http = httpx.Client(base_url="http://ollama.test", transport=httpx.MockTransport(handler))
    judge = LocalJudge(settings, http=http)
    assert judge({"report": {"summary": "x"}}, {"transaction_id": TID}) == verdict
    assert judge.usage_cost == 0.0
    # 15 Haiku cases stay well under the default $0.50 cap; the estimate scales with n.
    est15 = estimate_claude_cost(settings, knowledge, 15)
    assert 0 < est15 < 0.50 and estimate_claude_cost(settings, knowledge, 30) > est15
