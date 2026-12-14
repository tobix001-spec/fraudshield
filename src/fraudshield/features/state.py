"""Per-user behavioural state, persisted in a pluggable StateStore.

The same `UserState` is used offline (InMemoryStateStore while building the training set)
and online (RedisStateStore in the API), which is what guarantees train/serve parity.
Online read-modify-write cycles are serialised per user with `user_lock(store, user_id)`.
"""

from __future__ import annotations

import hashlib
import json
import random
import threading
import time
import uuid
from collections.abc import Callable, Generator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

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


class StateLockError(RuntimeError):
    """Base class for per-user state lock failures (the request should be retried)."""


class StateLockTimeout(StateLockError, TimeoutError):
    """The per-user lock could not be acquired within the bounded wait."""


class StateLockLost(StateLockError):
    """The lock expired (TTL) before the state was written; the write was refused."""


class _StripedLocks:
    """A fixed pool of re-entrant locks; a user id always maps to the same stripe."""

    def __init__(self, n_stripes: int = 64) -> None:
        self._locks = [threading.RLock() for _ in range(n_stripes)]

    def __call__(self, user_id: str) -> threading.RLock:
        digest = hashlib.blake2b(user_id.encode(), digest_size=4).digest()
        return self._locks[int.from_bytes(digest, "little") % len(self._locks)]


_FALLBACK_LOCKS = _StripedLocks()


def user_lock(store: StateStore, user_id: str) -> AbstractContextManager[object]:
    """Serialise read-modify-write of one user's state: `with user_lock(store, uid): ...`.

    Uses `store.lock(user_id)` when the store provides one (both built-in stores do) and falls
    back to a process-local striped lock otherwise, so third-party `StateStore`
    implementations keep working unchanged (correct within one process).
    """
    lock = getattr(store, "lock", None)
    return lock(user_id) if callable(lock) else _FALLBACK_LOCKS(user_id)


class InMemoryStateStore:
    def __init__(self) -> None:
        self._data: dict[str, UserState] = {}
        self._locks = _StripedLocks()

    def get(self, user_id: str) -> UserState:
        return self._data.get(user_id) or UserState()

    def put(self, user_id: str, state: UserState) -> None:
        self._data[user_id] = state

    @contextmanager
    def lock(self, user_id: str) -> Generator[None, None, None]:
        """Per-user mutual exclusion within this process (re-entrant)."""
        with self._locks(user_id):
            yield

    def __len__(self) -> int:
        return len(self._data)


class RedisStateStore:
    """Stores each user's state as a JSON blob under `fs:user:<id>` with a TTL.

    `get`/`put` alone are not atomic. Callers that read-modify-write a user's state (the API's
    `FeatureComputer.compute_and_update`) wrap it in `with store.lock(user_id):`, which makes the
    update correct across threads, uvicorn workers and API replicas:

    1. A local striped lock first, so at most one thread per process contends in Redis.
    2. A Redis lock `fs:lock:<id>`: `SET key <random token> NX PX lock_ttl_ms`, retried with
       jittered backoff for at most `lock_timeout_s` (then `StateLockTimeout`). The short TTL
       means a crashed holder can block that user for at most `lock_ttl_ms`.
    3. While the lock is held, `put` is *fenced*: it writes only if the lock key still holds
       our token (WATCH/MULTI compare-and-set). If the TTL expired and another process took
       over, the write is refused with `StateLockLost` instead of silently clobbering state.
    4. Release is a compare-and-delete (WATCH/MULTI), so we never delete someone else's lock.

    WATCH/MULTI is used instead of Lua so it also works where EVAL is disabled and with
    fakeredis in tests; both are atomic on the Redis side.
    """

    def __init__(
        self,
        url: str,
        ttl_seconds: int = 90 * 24 * 3600,
        client: Any = None,
        lock_ttl_ms: int = 2000,
        lock_timeout_s: float = 2.0,
    ) -> None:
        if client is None:
            import redis  # lazy import: only needed when serving with Redis

            client = redis.Redis.from_url(url)
        self._r = client
        self._ttl = ttl_seconds
        self._lock_ttl_ms = lock_ttl_ms
        self._lock_timeout_s = lock_timeout_s
        self._local_locks = _StripedLocks()
        self._held = threading.local()  # .tokens: dict[user_id, token] for this thread

    @staticmethod
    def _key(user_id: str) -> str:
        return f"fs:user:{user_id}"

    @staticmethod
    def _lock_key(user_id: str) -> str:
        return f"fs:lock:{user_id}"

    def _tokens(self) -> dict[str, str]:
        tokens: dict[str, str] | None = getattr(self._held, "tokens", None)
        if tokens is None:
            tokens = self._held.tokens = {}
        return tokens

    def get(self, user_id: str) -> UserState:
        raw = self._r.get(self._key(user_id))
        return UserState.from_json(raw) if raw else UserState()

    def put(self, user_id: str, state: UserState) -> None:
        token = self._tokens().get(user_id)
        if token is None:  # unlocked write (offline use / backwards compatibility)
            self._r.set(self._key(user_id), state.to_json(), ex=self._ttl)
            return
        if not self._compare_and_apply(
            self._lock_key(user_id),
            token,
            lambda p: p.set(self._key(user_id), state.to_json(), ex=self._ttl),
        ):
            raise StateLockLost(f"state lock for user {user_id!r} expired before the write")

    def ping(self) -> bool:
        return bool(self._r.ping())

    # ------------------------------------------------------------------ locking
    @contextmanager
    def lock(self, user_id: str) -> Generator[None, None, None]:
        """Hold the per-user lock (process-local + Redis) for a read-modify-write."""
        tokens = self._tokens()
        if user_id in tokens:  # re-entrant: this thread already holds it
            yield
            return
        with self._local_locks(user_id):
            token = self._acquire(user_id)
            tokens[user_id] = token
            try:
                yield
            finally:
                del tokens[user_id]
                self._compare_and_apply(
                    self._lock_key(user_id), token, lambda p: p.delete(self._lock_key(user_id))
                )

    def _acquire(self, user_id: str) -> str:
        key = self._lock_key(user_id)
        token = uuid.uuid4().hex
        deadline = time.monotonic() + self._lock_timeout_s
        delay = 0.001
        while True:
            if self._r.set(key, token, nx=True, px=self._lock_ttl_ms):
                return token
            if time.monotonic() >= deadline:
                raise StateLockTimeout(
                    f"could not lock state for user {user_id!r} within {self._lock_timeout_s}s"
                )
            time.sleep(delay * (0.5 + random.random()))  # jitter avoids lock-step retries
            delay = min(delay * 2, 0.05)

    def _compare_and_apply(self, lock_key: str, token: str, apply: Callable[[Any], Any]) -> bool:
        """Atomically run `apply(pipeline)` iff `lock_key` still holds `token`."""
        from redis.exceptions import WatchError

        with self._r.pipeline() as pipe:
            while True:
                try:
                    pipe.watch(lock_key)
                    current = pipe.get(lock_key)
                    if current is None or _as_str(current) != token:
                        pipe.unwatch()
                        return False
                    pipe.multi()
                    apply(pipe)
                    pipe.execute()
                    return True
                except WatchError:  # lock key changed between WATCH and EXEC: re-check
                    continue


def _as_str(value: str | bytes) -> str:
    return value.decode() if isinstance(value, bytes) else value
