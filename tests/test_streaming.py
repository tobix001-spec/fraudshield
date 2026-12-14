"""Streaming layer unit tests: no Kafka broker and no real HTTP server required."""

from __future__ import annotations

import csv
import io
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pandas as pd
import pytest

from fraudshield.data import generate_transactions
from fraudshield.schemas import PredictionResponse, Transaction
from fraudshield.streaming.consumer import (
    MessageProcessor,
    RetryPolicy,
    ScoringError,
    first_offsets,
    make_http_client,
    process_message,
)
from fraudshield.streaming.producer import (
    PrintSink,
    ReplayPacer,
    TokenBucket,
    encode,
    iter_records,
    load_source,
    rebase_timestamps,
    run_producer,
)

NO_RETRY_WAIT = RetryPolicy(max_attempts=3, backoff_base_s=0.0, backoff_max_s=0.0, jitter=0.0)


class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.sleeps.append(s)
        self.t += s


class ListSink:
    def __init__(self) -> None:
        self.messages: list[tuple[bytes, bytes]] = []

    def send(self, key: bytes, value: bytes) -> None:
        self.messages.append((key, value))

    def close(self) -> int:
        return 0


@pytest.fixture(scope="module")
def txns() -> pd.DataFrame:
    return generate_transactions(n_users=40, days=3, seed=3, victim_rate=0.5)


def _txn(**over: object) -> Transaction:
    base: dict[str, object] = dict(
        transaction_id="t_1",
        user_id="u_1",
        merchant_id="m_1",
        amount=42.0,
        timestamp=datetime(2026, 1, 1, tzinfo=UTC),
        txn_type="PAYMENT",
        device_id="d_1",
        country="US",
        home_country="US",
    )
    base.update(over)
    return Transaction.model_validate(base)


def _prediction(txn_id: str = "t_1", is_fraud: bool = True) -> dict[str, object]:
    return dict(
        transaction_id=txn_id,
        fraud_probability=0.93 if is_fraud else 0.02,
        is_fraud=is_fraud,
        threshold=0.5,
        model_version="7",
        latency_ms=3.1,
    )


def _client(handler) -> httpx.Client:  # type: ignore[no-untyped-def]
    return make_http_client("http://api.test", transport=httpx.MockTransport(handler))


# --------------------------------------------------------------------------- producer
def test_messages_strip_label_and_key_by_user(txns: pd.DataFrame) -> None:
    sink = ListSink()
    stats = run_producer(txns, sink, limit=50, log_every=0)
    assert stats.sent == 50 and len(sink.messages) == 50
    for (key, value), (_, row) in zip(sink.messages, txns.head(50).iterrows(), strict=True):
        body = json.loads(value)
        assert "is_fraud" not in body and "fraud_pattern" not in body
        assert key.decode() == row["user_id"] == body["user_id"]
        Transaction.model_validate(body)  # round-trips through the shared contract


def test_labels_written_aside(tmp_path: Path, txns: pd.DataFrame) -> None:
    out = tmp_path / "labels.csv"
    sink = ListSink()
    stats = run_producer(txns, sink, labels_out=out, log_every=0)
    rows = list(csv.DictReader(out.open(encoding="utf-8")))
    assert len(rows) == len(txns) == stats.sent
    assert [r["transaction_id"] for r in rows] == txns["transaction_id"].tolist()
    assert sum(int(r["is_fraud"]) for r in rows) == int(txns["is_fraud"].sum()) == stats.fraud


def test_dry_run_prints_json_lines(txns: pd.DataFrame) -> None:
    buf = io.StringIO()
    run_producer(txns, PrintSink(buf), limit=3, log_every=0)
    lines = buf.getvalue().splitlines()
    assert len(lines) == 3
    assert all("is_fraud" not in json.loads(line) for line in lines)


def test_encode_uses_user_id_key() -> None:
    key, value = encode(_txn(user_id="u_42"))
    assert key == b"u_42"
    assert Transaction.model_validate_json(value).user_id == "u_42"


def test_token_bucket_paces_to_rate() -> None:
    clock = FakeClock()
    bucket = TokenBucket(rate=10, capacity=1, clock=clock, sleep=clock.sleep)
    for _ in range(11):
        bucket.acquire()
    # first token is free (bucket starts full), the next 10 take 1/10 s each
    assert clock.t == pytest.approx(1.0)


def test_token_bucket_allows_burst_up_to_capacity() -> None:
    clock = FakeClock()
    bucket = TokenBucket(rate=100, capacity=20, clock=clock, sleep=clock.sleep)
    for _ in range(20):
        bucket.acquire()
    assert clock.t == 0.0
    bucket.acquire()
    assert clock.t == pytest.approx(0.01)


def test_token_bucket_rejects_bad_args() -> None:
    with pytest.raises(ValueError):
        TokenBucket(rate=0)
    with pytest.raises(ValueError):
        TokenBucket(rate=5, capacity=0.5)


def test_run_producer_rate_limit_end_to_end(txns: pd.DataFrame) -> None:
    clock = FakeClock()
    stats = run_producer(
        txns, ListSink(), rate=50, limit=101, log_every=0, clock=clock, sleep=clock.sleep
    )
    # default capacity = rate/10 = 5 burst tokens, remaining 96 at 50/s
    assert stats.sent == 101
    assert clock.t == pytest.approx(96 / 50)
    assert stats.rate == pytest.approx(101 / clock.t)


def test_replay_pacer_compresses_gaps() -> None:
    clock = FakeClock()
    pacer = ReplayPacer(speed=60, clock=clock, sleep=clock.sleep)
    t0 = datetime(2026, 1, 1, tzinfo=UTC)
    assert pacer.wait(t0) == 0.0
    pacer.wait(t0 + timedelta(minutes=1))
    assert clock.t == pytest.approx(1.0)
    pacer.wait(t0 + timedelta(minutes=1))  # same timestamp: no wait
    assert clock.t == pytest.approx(1.0)
    pacer.wait(t0 + timedelta(hours=1))
    assert clock.t == pytest.approx(60.0)


def test_rebase_time_shifts_to_now_preserving_gaps(txns: pd.DataFrame) -> None:
    now = datetime(2027, 6, 1, 12, 0, tzinfo=UTC)
    out = rebase_timestamps(txns, now)
    first = out["timestamp"].min()
    assert pd.Timestamp(now) - pd.Timedelta(days=1) < first <= pd.Timestamp(now)
    # whole-day shift: time of day (hour_of_day feature) is preserved for every event
    assert (out["timestamp"].dt.hour == pd.to_datetime(txns["timestamp"], utc=True).dt.hour).all()
    pd.testing.assert_series_equal(out["timestamp"].diff(), txns["timestamp"].diff())
    assert out is not txns
    # naive datetimes are treated as UTC
    naive = rebase_timestamps(txns, now.replace(tzinfo=None))
    assert naive["timestamp"].min() == first


def test_rebase_time_does_not_mutate_input(txns: pd.DataFrame) -> None:
    before = txns["timestamp"].copy()
    rebase_timestamps(txns, datetime(2030, 1, 1, tzinfo=UTC))
    pd.testing.assert_series_equal(txns["timestamp"], before)


def test_load_source_parquet_roundtrip(tmp_path: Path, txns: pd.DataFrame) -> None:
    path = tmp_path / "t.parquet"
    txns.sample(frac=1, random_state=0).to_parquet(path, index=False)  # shuffled on disk
    df = load_source(path)
    assert df["timestamp"].is_monotonic_increasing
    assert len(df) == len(txns)
    txn, label = next(iter_records(df))
    assert isinstance(txn, Transaction) and label["transaction_id"] == txn.transaction_id


def test_load_source_rejects_bad_schema(tmp_path: Path) -> None:
    path = tmp_path / "bad.parquet"
    pd.DataFrame({"user_id": ["u"], "timestamp": [pd.Timestamp.now(tz="UTC")]}).to_parquet(path)
    with pytest.raises(ValueError, match="missing columns"):
        load_source(path)


# --------------------------------------------------------------------------- consumer
def test_process_message_success() -> None:
    seen: list[dict[str, object]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        assert req.method == "POST" and req.url.path == "/predict"
        seen.append(json.loads(req.content))
        return httpx.Response(200, json=_prediction("t_9"))

    with _client(handler) as client:
        pred = process_message(_txn(transaction_id="t_9").model_dump_json().encode(), client)
    assert isinstance(pred, PredictionResponse)
    assert pred.is_fraud and pred.transaction_id == "t_9"
    assert seen[0]["transaction_id"] == "t_9" and "is_fraud" not in seen[0]


def test_process_message_retries_5xx_then_succeeds() -> None:
    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(503, json={"detail": "model not ready"})
        return httpx.Response(200, json=_prediction(is_fraud=False))

    sleeps: list[float] = []
    with _client(handler) as client:
        proc = MessageProcessor(client, NO_RETRY_WAIT, sleep=sleeps.append)
        pred = proc.process_message(_txn().model_dump_json().encode())
    assert pred is not None and not pred.is_fraud
    assert calls["n"] == 3 and len(sleeps) == 2
    assert proc.stats.retries == 2 and proc.stats.processed == 1


def test_process_message_retries_connection_errors_then_raises() -> None:
    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        raise httpx.ConnectError("connection refused", request=req)

    with _client(handler) as client:
        proc = MessageProcessor(client, NO_RETRY_WAIT, sleep=lambda _: None)
        with pytest.raises(ScoringError, match="3 attempts"):
            proc.process_message(_txn().model_dump_json().encode())
    assert calls["n"] == 3 and proc.stats.failures == 1


def test_process_message_4xx_is_not_retried() -> None:
    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(422, json={"detail": "bad"})

    with _client(handler) as client:
        proc = MessageProcessor(client, NO_RETRY_WAIT, sleep=lambda _: None)
        assert proc.process_message(_txn().model_dump_json().encode()) is None
    assert calls["n"] == 1 and proc.stats.skipped == 1


@pytest.mark.parametrize("raw", [b"not json", b"{}", b'{"transaction_id": "t", "amount": -1}'])
def test_process_message_skips_malformed_without_http(raw: bytes) -> None:
    def handler(req: httpx.Request) -> httpx.Response:  # pragma: no cover - must not be hit
        raise AssertionError("HTTP must not be called for malformed input")

    with _client(handler) as client:
        assert process_message(raw, client) is None


def test_retry_policy_backoff_is_exponential_and_capped() -> None:
    p = RetryPolicy(backoff_base_s=0.1, backoff_max_s=0.5, jitter=0.0)
    assert [p.delay(a) for a in (1, 2, 3, 4)] == pytest.approx([0.1, 0.2, 0.4, 0.5])


def test_first_offsets_per_partition() -> None:
    class Msg:
        def __init__(self, p: int, o: int) -> None:
            self._p, self._o = p, o

        def topic(self) -> str:
            return "transactions"

        def partition(self) -> int:
            return self._p

        def offset(self) -> int:
            return self._o

    msgs = [Msg(0, 10), Msg(1, 5), Msg(0, 11), Msg(1, 4)]
    assert first_offsets(msgs) == {("transactions", 0): 10, ("transactions", 1): 4}
