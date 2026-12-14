"""Scoring consumer: Kafka `transactions` -> POST {api_url}/predict -> `fraud-alerts`.

Delivery semantics: at-least-once. Auto-commit is off; an offset is stored only after its
message has been fully processed (scored and, if fraud, its alert handed to the producer),
and offsets are committed periodically after flushing pending alerts. If the API stays
unavailable after all retries, the partition is rewound to the failed message and retried
after a pause, so no transaction is silently dropped. Malformed messages and 4xx responses
are logged and skipped (poison-pill protection).

Ordering: messages are keyed by user_id and processed sequentially per consumer, so each
user's events are scored in order. Scale out by adding consumers (up to the partition count).

Run:  python -m fraudshield.streaming.consumer [--group-id fraudshield-scorer]
"""

from __future__ import annotations

import argparse
import logging
import random
import signal
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from types import FrameType
from typing import Any

import httpx
from pydantic import ValidationError

from fraudshield.config import get_settings
from fraudshield.schemas import PredictionResponse, Transaction

logger = logging.getLogger("fraudshield.consumer")

RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})


class ScoringError(RuntimeError):
    """The API could not score a message after all retries (transient; do not commit)."""


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 5
    backoff_base_s: float = 0.2
    backoff_max_s: float = 5.0
    jitter: float = 0.1  # fraction of the delay added as random jitter

    def delay(self, attempt: int) -> float:
        """Exponential backoff for the given (1-based) failed attempt."""
        d = min(self.backoff_max_s, self.backoff_base_s * 2 ** (attempt - 1))
        return d * (1 + random.uniform(0, self.jitter))


def make_http_client(
    api_url: str,
    *,
    timeout_s: float = 5.0,
    max_connections: int = 20,
    transport: httpx.BaseTransport | None = None,
) -> httpx.Client:
    """Pooled keep-alive client for the scoring API."""
    return httpx.Client(
        base_url=api_url,
        timeout=httpx.Timeout(timeout_s, connect=2.0),
        limits=httpx.Limits(
            max_connections=max_connections, max_keepalive_connections=max_connections
        ),
        headers={"content-type": "application/json", "user-agent": "fraudshield-consumer"},
        transport=transport,
    )


@dataclass
class Stats:
    processed: int = 0
    alerts: int = 0
    skipped: int = 0
    retries: int = 0
    failures: int = 0
    latency_total_s: float = 0.0
    started: float = field(default_factory=time.monotonic)

    def snapshot(self) -> str:
        elapsed = max(time.monotonic() - self.started, 1e-9)
        avg_ms = 1000 * self.latency_total_s / self.processed if self.processed else 0.0
        return (
            f"processed={self.processed} ({self.processed / elapsed:.1f} msg/s) "
            f"alerts={self.alerts} skipped={self.skipped} retries={self.retries} "
            f"failures={self.failures} avg_score_ms={avg_ms:.1f}"
        )


class MessageProcessor:
    """Kafka-agnostic core: raw message bytes -> PredictionResponse (or None to skip)."""

    def __init__(
        self,
        client: httpx.Client,
        retry: RetryPolicy | None = None,
        sleep: Callable[[float], None] = time.sleep,
        stats: Stats | None = None,
    ) -> None:
        self.client = client
        self.retry = retry or RetryPolicy()
        self.sleep = sleep
        self.stats = stats or Stats()

    def process_message(self, raw: bytes) -> PredictionResponse | None:
        """Validate, score and return the prediction.

        Returns None for messages that can never succeed (malformed payload, 4xx from the
        API); raises ScoringError when the API is unreachable/5xx after all retries.
        """
        try:
            txn = Transaction.model_validate_json(raw)
        except ValidationError as exc:
            self.stats.skipped += 1
            logger.warning("skipping malformed message: %s", exc.errors()[:3])
            return None

        payload = txn.model_dump_json()
        last_err = ""
        for attempt in range(1, self.retry.max_attempts + 1):
            t0 = time.perf_counter()
            try:
                resp = self.client.post("/predict", content=payload)
            except httpx.TransportError as exc:  # connect/read timeouts, refused, reset
                last_err = f"{type(exc).__name__}: {exc}"
            else:
                if resp.status_code < 300:
                    pred = PredictionResponse.model_validate_json(resp.content)
                    self.stats.processed += 1
                    self.stats.latency_total_s += time.perf_counter() - t0
                    return pred
                if resp.status_code not in RETRYABLE_STATUS:
                    self.stats.skipped += 1
                    logger.error(
                        "API rejected %s with %d: %s",
                        txn.transaction_id,
                        resp.status_code,
                        resp.text[:300],
                    )
                    return None
                last_err = f"HTTP {resp.status_code}"
            if attempt < self.retry.max_attempts:
                self.stats.retries += 1
                delay = self.retry.delay(attempt)
                logger.debug(
                    "retry %d for %s in %.2fs (%s)", attempt, txn.transaction_id, delay, last_err
                )
                self.sleep(delay)
        self.stats.failures += 1
        raise ScoringError(
            f"{txn.transaction_id}: gave up after {self.retry.max_attempts} attempts ({last_err})"
        )


def process_message(
    raw: bytes, client: httpx.Client, retry: RetryPolicy | None = None
) -> PredictionResponse | None:
    """Functional wrapper around `MessageProcessor.process_message`."""
    return MessageProcessor(client, retry).process_message(raw)


def first_offsets(messages: list[Any]) -> dict[tuple[str, int], int]:
    """Lowest offset per (topic, partition) among `messages` (Kafka Message-like objects)."""
    out: dict[tuple[str, int], int] = {}
    for m in messages:
        tp = (m.topic(), m.partition())
        out[tp] = min(out.get(tp, m.offset()), m.offset())
    return out


# --------------------------------------------------------------------------- Kafka loop
@dataclass
class ConsumerConfig:
    bootstrap_servers: str
    transactions_topic: str
    alerts_topic: str
    api_url: str
    group_id: str = "fraudshield-scorer"
    batch_size: int = 100
    poll_timeout_s: float = 1.0
    commit_interval_s: float = 5.0
    stats_interval_s: float = 10.0
    failure_backoff_s: float = 5.0
    http_timeout_s: float = 5.0


class ScoringConsumer:
    def __init__(self, cfg: ConsumerConfig, processor: MessageProcessor) -> None:
        from confluent_kafka import Consumer, Producer  # deferred: optional dependency

        self.cfg = cfg
        self.processor = processor
        self._stop = threading.Event()
        self._consumer = Consumer(
            {
                "bootstrap.servers": cfg.bootstrap_servers,
                "group.id": cfg.group_id,
                "client.id": "fraudshield-consumer",
                "enable.auto.commit": False,
                "enable.auto.offset.store": False,
                "auto.offset.reset": "earliest",
                "partition.assignment.strategy": "cooperative-sticky",
            }
        )
        self._producer = Producer(
            {
                "bootstrap.servers": cfg.bootstrap_servers,
                "client.id": "fraudshield-alerts",
                "acks": "all",
                "enable.idempotence": True,
                "linger.ms": 5,
            }
        )
        self._alert_errors = 0
        self._uncommitted = 0

    def stop(self, *_: object) -> None:
        self._stop.set()

    def install_signal_handlers(self) -> None:
        def handler(signum: int, _frame: FrameType | None) -> None:
            logger.info("received signal %d, shutting down", signum)
            self.stop()

        signal.signal(signal.SIGINT, handler)
        signal.signal(signal.SIGTERM, handler)

    def _on_alert_delivery(self, err: Any, msg: Any) -> None:
        if err is not None:
            self._alert_errors += 1
            logger.error("alert delivery failed for key=%s: %s", msg.key(), err)

    def _publish_alert(self, key: bytes | None, pred: PredictionResponse) -> None:
        while True:
            try:
                self._producer.produce(
                    self.cfg.alerts_topic,
                    key=key,
                    value=pred.model_dump_json().encode(),
                    on_delivery=self._on_alert_delivery,
                )
                break
            except BufferError:
                self._producer.poll(0.5)
        self._producer.poll(0)

    def _commit(self) -> None:
        """Flush alerts first so a committed offset never precedes its alert."""
        if not self._uncommitted:
            return
        remaining = self._producer.flush(10.0)
        if remaining or self._alert_errors:
            # Do not commit: the messages will be re-delivered and their alerts re-sent.
            logger.error(
                "not committing: %d alerts undelivered, %d failed", remaining, self._alert_errors
            )
            self._alert_errors = 0
            return
        from confluent_kafka import KafkaException

        try:
            self._consumer.commit(asynchronous=False)
            self._uncommitted = 0
        except KafkaException as exc:
            logger.warning("commit failed (will retry): %s", exc)

    def _rewind(self, unprocessed: list[Any]) -> None:
        """Seek every partition back to its first unprocessed message of the batch."""
        from confluent_kafka import TopicPartition

        for (topic, partition), offset in first_offsets(unprocessed).items():
            self._consumer.seek(TopicPartition(topic, partition, offset))

    def _on_revoke(self, _consumer: Any, partitions: list[Any]) -> None:
        logger.info("partitions revoked: %s", [p.partition for p in partitions])
        self._commit()

    def run(self) -> None:
        from confluent_kafka import KafkaError

        self._consumer.subscribe([self.cfg.transactions_topic], on_revoke=self._on_revoke)
        logger.info(
            "consuming %s -> %s/predict -> %s (group=%s)",
            self.cfg.transactions_topic,
            self.cfg.api_url,
            self.cfg.alerts_topic,
            self.cfg.group_id,
        )
        stats = self.processor.stats
        last_commit = last_stats = time.monotonic()
        try:
            while not self._stop.is_set():
                msgs = self._consumer.consume(self.cfg.batch_size, self.cfg.poll_timeout_s)
                for i, msg in enumerate(msgs):
                    if self._stop.is_set():
                        break  # unstored offsets are re-delivered on the next start
                    err = msg.error()
                    if err is not None:
                        if err.code() != KafkaError._PARTITION_EOF:
                            logger.error("consumer error: %s", err)
                        continue
                    try:
                        pred = self.processor.process_message(msg.value() or b"")
                    except ScoringError as exc:
                        logger.error(
                            "%s; rewinding and backing off %.0fs", exc, self.cfg.failure_backoff_s
                        )
                        self._rewind([m for m in msgs[i:] if m.error() is None])
                        self._stop.wait(self.cfg.failure_backoff_s)
                        break  # the rest of this batch will be re-fetched after the seek
                    if pred is not None and pred.is_fraud:
                        stats.alerts += 1
                        self._publish_alert(msg.key(), pred)
                    self._consumer.store_offsets(message=msg)
                    self._uncommitted += 1

                self._producer.poll(0)
                now = time.monotonic()
                if now - last_commit >= self.cfg.commit_interval_s:
                    self._commit()
                    last_commit = now
                if now - last_stats >= self.cfg.stats_interval_s:
                    logger.info(stats.snapshot())
                    last_stats = now
        finally:
            logger.info("final: %s", stats.snapshot())
            self._commit()
            self._consumer.close()
            self.processor.client.close()


# --------------------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    s = get_settings()
    p = argparse.ArgumentParser(
        prog="python -m fraudshield.streaming.consumer",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--bootstrap-servers", default=s.kafka_bootstrap_servers)
    p.add_argument("--topic", default=s.kafka_transactions_topic)
    p.add_argument("--alerts-topic", default=s.kafka_alerts_topic)
    p.add_argument("--api-url", default=s.api_url)
    p.add_argument("--group-id", default="fraudshield-scorer")
    p.add_argument("--batch-size", type=int, default=100)
    p.add_argument("--commit-interval", type=float, default=5.0)
    p.add_argument("--stats-interval", type=float, default=10.0)
    p.add_argument("--http-timeout", type=float, default=5.0)
    p.add_argument("--max-attempts", type=int, default=5)
    p.add_argument("--log-level", default="INFO")
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    logging.basicConfig(
        level=a.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s %(message)s"
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    cfg = ConsumerConfig(
        bootstrap_servers=a.bootstrap_servers,
        transactions_topic=a.topic,
        alerts_topic=a.alerts_topic,
        api_url=a.api_url,
        group_id=a.group_id,
        batch_size=a.batch_size,
        commit_interval_s=a.commit_interval,
        stats_interval_s=a.stats_interval,
        http_timeout_s=a.http_timeout,
    )
    client = make_http_client(cfg.api_url, timeout_s=cfg.http_timeout_s)
    processor = MessageProcessor(client, RetryPolicy(max_attempts=a.max_attempts))
    consumer = ScoringConsumer(cfg, processor)
    consumer.install_signal_handlers()
    consumer.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
