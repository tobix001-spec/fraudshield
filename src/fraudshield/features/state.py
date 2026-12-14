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
    # --- v2 fields (stealth-fraud features). Old JSON without them still loads (from_json).
    # Welford running mean / M2 of log1p(amount); own count so pre-v2 states restart cleanly.
    n_log_amt: int = 0
    log_amt_mean: float = 0.0
    log_amt_m2: float = 0.0
    max_amount: float = 0.0
    # Txn count per merchant; keys mirror `merchants` (evicted together).
    merchant_counts: dict[str, int] = field(default_factory=dict)
    type_counts: dict[str, int] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), separators=(",", ":"))

    @classmethod
    def from_json(cls, raw: str | bytes) -> UserState:
        data = json.loads(raw)
        if "merchant_counts" not in data:  # pre-v2 state: every known merchant seen once
            data["merchant_counts"] = dict.fromkeys(data.get("merchants", []), 1)
        if "max_amount" not in data:  # best available evidence: the last 24 h
            data["max_amount"] = max((a for _, a in data.get("recent", [])), default=0.0)
        known = cls.__dataclass_fields__
        return cls(**{k: v for k, v in data.items() if k in known})


class StateStore(Protocol):
    def get(self, user_id: str) -> UserState: ...

    def put(self, user_id: str, state: UserState) -> None: ...


class InMemoryStateStore:
    def __init__(self) -> None:
        # Global (all-user) merchant popularity, kept apart from the per-user states.
        self._merchant_counts: dict[str, int] = {}
        self._merchant_total = 0
        self._data: dict[str, UserState] = {}

    def get(self, user_id: str) -> UserState:
        return self._data.get(user_id) or UserState()

    def put(self, user_id: str, state: UserState) -> None:
        self._data[user_id] = state

    def __len__(self) -> int:
        return len(self._data)

    def incr_merchant(self, merchant_id: str) -> tuple[int, int]:
        """Count one txn at `merchant_id`; return (merchant, all) counts BEFORE it."""
        before = self._merchant_counts.get(merchant_id, 0), self._merchant_total
        self._merchant_counts[merchant_id] = before[0] + 1
        self._merchant_total += 1
        return before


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

    MERCHANT_KEY_PREFIX = "fs:merchant:"
    MERCHANT_TOTAL_KEY = "fs:merchants:total"

    def incr_merchant(self, merchant_id: str) -> tuple[int, int]:
        """Count one txn at `merchant_id`; return (merchant, all) counts BEFORE it.

        Global counters (not per user, no TTL) under their own keys; INCR is atomic, so
        concurrent workers each get a distinct, exact "before" count.
        """
        pipe = self._r.pipeline(transaction=True)
        pipe.incr(self.MERCHANT_KEY_PREFIX + merchant_id)
        pipe.incr(self.MERCHANT_TOTAL_KEY)
        merchant_after, total_after = pipe.execute()
        return int(merchant_after) - 1, int(total_after) - 1
