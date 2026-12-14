"""Transaction producer: replay a parquet file (or generate synthetic data) onto Kafka.

Messages are `Transaction.model_dump_json()` keyed by `user_id`, so all events of one
user land on the same partition and are scored in order (this also avoids read-modify-write
races on the per-user online feature state in Redis). The `is_fraud` label is never sent;
it can be written aside with `--labels-out` for later evaluation of the live predictions.

Pacing:
  --rate N            token-bucket limit of N events/sec (0 = unlimited)
  --replay-speed X    preserve original inter-event gaps, compressed X times (60 = 1h -> 1min)
  (both may be combined: replay timing, capped at --rate)
  --rebase-time       shift all timestamps by a constant so the first event is "now"
                      (relative gaps, and therefore velocity features, are preserved)

Examples:
  python -m fraudshield.streaming.producer --dry-run --limit 5
  python -m fraudshield.streaming.producer --rate 50 --rebase-time --labels-out data/labels.csv
  python -m fraudshield.streaming.producer --input data/raw/transactions.parquet --replay-speed 3600
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Any, Protocol

import pandas as pd

from fraudshield.config import get_settings
from fraudshield.data.generator import generate_transactions
from fraudshield.schemas import LABEL_COLUMN, RAW_COLUMNS, Transaction

logger = logging.getLogger("fraudshield.producer")

Clock = Callable[[], float]
Sleep = Callable[[float], None]
LABEL_FIELDS = ["transaction_id", LABEL_COLUMN, "fraud_pattern"]
_EPS = 1e-9


# --------------------------------------------------------------------------- pacing
class TokenBucket:
    """Token-bucket rate limiter. `acquire()` blocks until a token is available.

    `capacity` is the maximum burst size; the bucket starts full. Clock and sleep are
    injectable so the pacing maths can be unit-tested without real waiting.
    """

    def __init__(
        self,
        rate: float,
        capacity: float | None = None,
        clock: Clock = time.monotonic,
        sleep: Sleep = time.sleep,
    ) -> None:
        if rate <= 0:
            raise ValueError("rate must be > 0")
        self.rate = float(rate)
        self.capacity = float(capacity) if capacity is not None else max(1.0, self.rate / 10)
        if self.capacity < 1:
            raise ValueError("capacity must be >= 1")
        self._clock = clock
        self._sleep = sleep
        self._tokens = self.capacity
        self._last = clock()

    def _refill(self) -> None:
        now = self._clock()
        self._tokens = min(self.capacity, self._tokens + (now - self._last) * self.rate)
        self._last = now

    def acquire(self, n: float = 1.0) -> float:
        """Take `n` tokens, sleeping as needed. Returns the total time slept."""
        slept = 0.0
        while True:
            self._refill()
            # epsilon: float drift could otherwise leave 0.999...9 tokens and a wait too
            # small to advance the clock, i.e. an endless loop
            if self._tokens >= n - _EPS:
                self._tokens = max(0.0, self._tokens - n)
                return slept
            wait = (n - self._tokens) / self.rate
            self._sleep(wait)
            slept += wait


class ReplayPacer:
    """Reproduces original event spacing, compressed by `speed` (event-time / wall-time)."""

    def __init__(self, speed: float, clock: Clock = time.monotonic, sleep: Sleep = time.sleep):
        if speed <= 0:
            raise ValueError("speed must be > 0")
        self.speed = float(speed)
        self._clock = clock
        self._sleep = sleep
        self._anchor: tuple[float, datetime] | None = None

    def wait(self, event_ts: datetime) -> float:
        """Sleep until `event_ts` is due. Returns the time slept."""
        if self._anchor is None:
            self._anchor = (self._clock(), event_ts)
            return 0.0
        wall0, ts0 = self._anchor
        target = wall0 + (event_ts - ts0).total_seconds() / self.speed
        delay = target - self._clock()
        if delay > 0:
            self._sleep(delay)
            return delay
        return 0.0


# --------------------------------------------------------------------------- data
def load_source(
    input_path: Path | None = None,
    *,
    n_users: int = 500,
    days: int = 7,
    seed: int = 42,
    fraud_rate_multiplier: float = 1.0,
    amount_shift: float = 1.0,
) -> pd.DataFrame:
    """Load a parquet in FraudShield schema, or generate synthetic transactions."""
    if input_path is not None:
        df = pd.read_parquet(input_path)
        missing = set(RAW_COLUMNS) - set(df.columns)
        if missing:
            raise ValueError(f"{input_path} is missing columns: {sorted(missing)}")
    else:
        df = generate_transactions(
            n_users=n_users,
            days=days,
            seed=seed,
            fraud_rate_multiplier=fraud_rate_multiplier,
            amount_shift=amount_shift,
        )
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df.sort_values("timestamp", kind="stable").reset_index(drop=True)


def rebase_timestamps(df: pd.DataFrame, now: datetime | None = None) -> pd.DataFrame:
    """Shift timestamps by a whole number of days so the earliest event lands in the 24 h
    window ending at `now` (UTC).

    Shifting by whole days keeps every event's time-of-day, so `hour_of_day` / `is_night`
    features match the distribution the model was trained on. Gaps between events are kept.
    """
    if df.empty:
        return df.copy()
    now_ts = pd.Timestamp(now if now is not None else datetime.now(UTC))
    now_ts = now_ts.tz_localize("UTC") if now_ts.tzinfo is None else now_ts.tz_convert("UTC")
    out = df.copy()
    ts = pd.to_datetime(out["timestamp"], utc=True)
    out["timestamp"] = ts + pd.Timedelta((now_ts - ts.min()).days, unit="D")
    return out


def iter_records(df: pd.DataFrame) -> Iterator[tuple[Transaction, dict[str, Any]]]:
    """Yield (Transaction without label, label record) pairs in DataFrame order."""
    has_label = LABEL_COLUMN in df.columns
    has_pattern = "fraud_pattern" in df.columns
    for row in df.itertuples(index=False):
        rec = row._asdict()
        ts = rec["timestamp"]
        txn = Transaction(
            **{c: rec[c] for c in RAW_COLUMNS if c != "timestamp"},
            timestamp=ts.to_pydatetime() if isinstance(ts, pd.Timestamp) else ts,
        )
        label = {
            "transaction_id": txn.transaction_id,
            LABEL_COLUMN: int(rec[LABEL_COLUMN]) if has_label else "",
            "fraud_pattern": rec["fraud_pattern"] if has_pattern else "",
        }
        yield txn, label


def encode(txn: Transaction) -> tuple[bytes, bytes]:
    """Kafka (key, value): key = user_id for per-user ordering, value = Transaction JSON."""
    return txn.user_id.encode(), txn.model_dump_json().encode()


# --------------------------------------------------------------------------- sinks
class Sink(Protocol):
    def send(self, key: bytes, value: bytes) -> None: ...

    def close(self) -> int:
        """Flush and return the number of messages that failed delivery."""
        ...


class PrintSink:
    """--dry-run sink: one JSON message per line on a stream."""

    def __init__(self, stream: IO[str] = sys.stdout) -> None:
        self._stream = stream

    def send(self, key: bytes, value: bytes) -> None:
        self._stream.write(value.decode() + "\n")

    def close(self) -> int:
        self._stream.flush()
        return 0


class KafkaSink:
    """Idempotent, acks=all confluent-kafka producer with delivery accounting."""

    def __init__(self, bootstrap_servers: str, topic: str, flush_timeout: float = 30.0) -> None:
        from confluent_kafka import Producer  # deferred: optional dependency

        self.topic = topic
        self.flush_timeout = flush_timeout
        self.delivered = 0
        self.failed = 0
        self._producer = Producer(
            {
                "bootstrap.servers": bootstrap_servers,
                "client.id": "fraudshield-producer",
                "acks": "all",
                "enable.idempotence": True,
                "linger.ms": 5,
                "compression.type": "lz4",
            }
        )

    def _on_delivery(self, err: Any, msg: Any) -> None:
        if err is not None:
            self.failed += 1
            logger.error("delivery failed key=%s: %s", msg.key(), err)
        else:
            self.delivered += 1

    def send(self, key: bytes, value: bytes) -> None:
        while True:
            try:
                self._producer.produce(
                    self.topic, key=key, value=value, on_delivery=self._on_delivery
                )
                break
            except BufferError:  # local queue full: serve delivery callbacks, then retry
                self._producer.poll(0.5)
        self._producer.poll(0)

    def close(self) -> int:
        remaining = self._producer.flush(self.flush_timeout)
        if remaining:
            logger.error("%d messages still undelivered after flush", remaining)
        return self.failed + remaining


# --------------------------------------------------------------------------- run loop
@dataclass
class ProducerStats:
    sent: int = 0
    failed: int = 0
    fraud: int = 0
    elapsed_s: float = 0.0

    @property
    def rate(self) -> float:
        return self.sent / self.elapsed_s if self.elapsed_s > 0 else 0.0


def run_producer(
    df: pd.DataFrame,
    sink: Sink,
    *,
    rate: float = 0.0,
    limit: int | None = None,
    replay_speed: float | None = None,
    labels_out: Path | None = None,
    log_every: float = 5.0,
    clock: Clock = time.monotonic,
    sleep: Sleep = time.sleep,
) -> ProducerStats:
    """Publish `df` rows to `sink` with optional pacing; labels go to `labels_out` only."""
    bucket = TokenBucket(rate, clock=clock, sleep=sleep) if rate > 0 else None
    pacer = ReplayPacer(replay_speed, clock=clock, sleep=sleep) if replay_speed else None
    stats = ProducerStats()
    start = last_log = clock()

    label_fh: IO[str] | None = None
    writer: csv.DictWriter[str] | None = None
    if labels_out is not None:
        labels_out.parent.mkdir(parents=True, exist_ok=True)
        label_fh = labels_out.open("w", newline="", encoding="utf-8")
        writer = csv.DictWriter(label_fh, fieldnames=LABEL_FIELDS)
        writer.writeheader()

    try:
        for txn, label in iter_records(df):
            if limit is not None and stats.sent >= limit:
                break
            if pacer is not None:
                pacer.wait(txn.timestamp)
            if bucket is not None:
                bucket.acquire()
            sink.send(*encode(txn))
            if writer is not None:
                writer.writerow(label)
            stats.sent += 1
            stats.fraud += int(label[LABEL_COLUMN] == 1)
            now = clock()
            if log_every and now - last_log >= log_every:
                logger.info("sent=%d (%.1f msg/s)", stats.sent, stats.sent / max(now - start, 1e-9))
                last_log = now
    except KeyboardInterrupt:
        logger.warning("interrupted, flushing...")
    finally:
        stats.failed = sink.close()
        if label_fh is not None:
            label_fh.close()
        stats.elapsed_s = clock() - start
    return stats


# --------------------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    s = get_settings()
    p = argparse.ArgumentParser(
        prog="python -m fraudshield.streaming.producer",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    src = p.add_argument_group("source")
    src.add_argument("--input", type=Path, help="parquet in FraudShield schema (else: generate)")
    src.add_argument("--n-users", type=int, default=500)
    src.add_argument("--days", type=int, default=7)
    src.add_argument("--seed", type=int, default=s.random_seed)
    src.add_argument("--fraud-rate-multiplier", type=float, default=1.0)
    src.add_argument("--amount-shift", type=float, default=1.0)

    pace = p.add_argument_group("pacing")
    pace.add_argument("--rate", type=float, default=100.0, help="events/sec, 0 = unlimited")
    pace.add_argument("--limit", type=int, default=None, help="stop after N events")
    pace.add_argument(
        "--replay-speed", type=float, default=None, help="replay original gaps at X times real time"
    )
    pace.add_argument(
        "--rebase-time", action="store_true", help="shift timestamps so the first event is now"
    )

    out = p.add_argument_group("output")
    out.add_argument("--bootstrap-servers", default=s.kafka_bootstrap_servers)
    out.add_argument("--topic", default=s.kafka_transactions_topic)
    out.add_argument(
        "--labels-out",
        type=Path,
        default=None,
        help="CSV of transaction_id,is_fraud,fraud_pattern (never sent to Kafka)",
    )
    out.add_argument("--dry-run", action="store_true", help="print JSON instead of producing")
    out.add_argument("--log-level", default="INFO")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=args.log_level.upper(),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        stream=sys.stderr,
    )

    df = load_source(
        args.input,
        n_users=args.n_users,
        days=args.days,
        seed=args.seed,
        fraud_rate_multiplier=args.fraud_rate_multiplier,
        amount_shift=args.amount_shift,
    )
    if args.rebase_time:
        df = rebase_timestamps(df)
    logger.info(
        "loaded %d transactions (%s .. %s)", len(df), df["timestamp"].min(), df["timestamp"].max()
    )

    sink: Sink = PrintSink() if args.dry_run else KafkaSink(args.bootstrap_servers, args.topic)
    stats = run_producer(
        df,
        sink,
        rate=args.rate,
        limit=args.limit,
        replay_speed=args.replay_speed,
        labels_out=args.labels_out,
    )
    logger.info(
        "done: sent=%d failed=%d labelled_fraud=%d in %.1fs (%.1f msg/s)",
        stats.sent,
        stats.failed,
        stats.fraud,
        stats.elapsed_s,
        stats.rate,
    )
    return 1 if stats.failed else 0


if __name__ == "__main__":
    sys.exit(main())
