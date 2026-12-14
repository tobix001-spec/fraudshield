"""Kafka streaming layer: transaction producer and scoring consumer.

`producer` replays or generates transactions onto `settings.kafka_transactions_topic`
(keyed by user_id); `consumer` scores them through the API's `/predict` endpoint and
publishes fraud alerts to `settings.kafka_alerts_topic`.

Kafka client imports are deferred so the pure logic here is importable (and testable)
without a broker or the `confluent-kafka` wheel.
"""
