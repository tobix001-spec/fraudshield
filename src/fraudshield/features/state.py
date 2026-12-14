"""Per-user behavioural state, persisted in a pluggable StateStore.

The same `UserState` is used offline (InMemoryStateStore while building the training set)
and online (RedisStateStore in the API), which is what guarantees train/serve parity.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Protocol

# How much history we keep per user. Must be identical offline and online.
RECENT_WINDOW_SECONDS = 24 * 3600
MAX_TRACKED_MERCHANTS = 200
MAX_TRACKED_DEVICES = 20


@dataclass
class UserState:
    n_txns: int = 0
    sum_amount: float = 0.0
    last_ts: float | None = None
    # (epoch_seconds, amount) pairs within RECENT_WINDOW_SECONDS of the latest txn
    recent: list[list[float]] = field(default_factory=list)
    # Insertion-ordered, most recent last; capped (LRU-ish)
    merchants: list[str] = field(default_factory=list)
    devices: list[str] = field(default_factory=list)
    countries: list[str] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(asdict(self), separators=(",", ":"))

    @classmethod
    def from_json(cls, raw: str | bytes) -> UserState:
        return cls(**json.loads(raw))


class StateStore(Protocol):
    def get(self, user_id: str) -> UserState: ...

    def put(self, user_id: str, state: UserState) -> None: ...


class InMemoryStateStore:
    def __init__(self) -> None:
        self._data: dict[str, UserState] = {}

    def get(self, user_id: str) -> UserState:
        return self._data.get(user_id) or UserState()

    def put(self, user_id: str, state: UserState) -> None:
        self._data[user_id] = state

    def __len__(self) -> int:
        return len(self._data)


class RedisStateStore:
    """Stores each user's state as a JSON blob under `fs:user:<id>` with a TTL.

    Note: get/put is not atomic. Transactions for the same user arriving concurrently could
    race; in production, partition the Kafka topic by user_id so a single consumer owns a user.
    """

    def __init__(self, url: str, ttl_seconds: int = 90 * 24 * 3600, client=None) -> None:
        if client is None:
            import redis  # lazy import: only needed when serving with Redis

            client = redis.Redis.from_url(url)
        self._r = client
        self._ttl = ttl_seconds

    @staticmethod
    def _key(user_id: str) -> str:
        return f"fs:user:{user_id}"

    def get(self, user_id: str) -> UserState:
        raw = self._r.get(self._key(user_id))
        return UserState.from_json(raw) if raw else UserState()

    def put(self, user_id: str, state: UserState) -> None:
        self._r.set(self._key(user_id), state.to_json(), ex=self._ttl)

    def ping(self) -> bool:
        return bool(self._r.ping())
