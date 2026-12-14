"""Per-user state locking: exact counts under contention, across threads and "replicas".

Each `RedisStateStore` gets its own client on a shared `fakeredis.FakeServer`, which is how
separate uvicorn workers / API replicas see one real Redis.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from fraudshield.features import (
    FeatureComputer,
    InMemoryStateStore,
    RedisStateStore,
    StateLockLost,
    StateLockTimeout,
    StateStore,
    UserState,
    user_lock,
)
from fraudshield.schemas import Transaction

fakeredis = pytest.importorskip("fakeredis")

N_THREADS = 12
PER_THREAD = 15
USER = "user-42"


def _run_threads(n: int, target: Callable[[int], object]) -> None:
    errors: list[BaseException] = []
    start = threading.Barrier(n)

    def wrapped(i: int) -> None:
        try:
            start.wait()
            target(i)
        except BaseException as exc:  # surfaced in the main thread below
            errors.append(exc)

    threads = [threading.Thread(target=wrapped, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    assert not errors, errors


def _slow_increment(store: StateStore, locked: bool) -> None:
    """Read-modify-write with a pause in the middle to make lost updates very likely."""

    def body() -> None:
        state = store.get(USER)
        time.sleep(0.0005)
        state.n_txns += 1
        store.put(USER, state)

    if locked:
        with user_lock(store, USER):
            body()
    else:
        body()


def _redis_replicas(n: int, **kwargs: Any) -> list[RedisStateStore]:
    server = fakeredis.FakeServer()
    return [
        RedisStateStore("redis://fake", client=fakeredis.FakeRedis(server=server), **kwargs)
        for _ in range(n)
    ]


def test_in_memory_lock_counts_exact() -> None:
    store = InMemoryStateStore()
    _run_threads(N_THREADS, lambda _: [_slow_increment(store, True) for _ in range(PER_THREAD)])
    assert store.get(USER).n_txns == N_THREADS * PER_THREAD


def test_redis_lock_counts_exact_across_replicas() -> None:
    stores = _redis_replicas(3, lock_timeout_s=10.0)

    def work(i: int) -> None:
        for _ in range(PER_THREAD):
            _slow_increment(stores[i % len(stores)], True)

    _run_threads(N_THREADS, work)
    assert stores[0].get(USER).n_txns == N_THREADS * PER_THREAD


def test_redis_without_lock_loses_updates() -> None:
    """Control: proves the contention test above would catch a missing lock."""
    stores = _redis_replicas(3)

    def work(i: int) -> None:
        for _ in range(PER_THREAD):
            _slow_increment(stores[i % len(stores)], False)

    _run_threads(N_THREADS, work)
    assert stores[0].get(USER).n_txns < N_THREADS * PER_THREAD


def test_feature_updates_exact_across_replicas() -> None:
    """The real API code path (`compute_and_update` under `user_lock`) keeps every txn."""
    stores = _redis_replicas(3, lock_timeout_s=10.0)
    t0 = datetime(2026, 1, 1, tzinfo=UTC)

    def work(i: int) -> None:
        store = stores[i % len(stores)]
        for j in range(PER_THREAD):
            txn = Transaction(
                transaction_id=f"t-{i}-{j}",
                user_id=USER,
                timestamp=t0 + timedelta(seconds=i * PER_THREAD + j),
                amount=10.0,
                merchant_id=f"m-{j}",
                txn_type="PAYMENT",
                device_id="d-1",
                country="US",
                home_country="US",
            )
            with user_lock(store, USER):
                FeatureComputer.compute_and_update(txn, store)

    _run_threads(N_THREADS, work)
    state = stores[0].get(USER)
    assert state.n_txns == N_THREADS * PER_THREAD
    assert state.sum_amount == pytest.approx(10.0 * N_THREADS * PER_THREAD)


def test_lock_wait_is_bounded() -> None:
    holder, waiter = _redis_replicas(2, lock_timeout_s=0.05)
    with holder.lock(USER):
        t0 = time.monotonic()
        with pytest.raises(StateLockTimeout), waiter.lock(USER):
            pass
        assert time.monotonic() - t0 < 1.0
    with waiter.lock(USER):  # released by the holder -> available again
        pass


def test_expired_lock_refuses_write_and_keeps_new_owner() -> None:
    first, second = _redis_replicas(2, lock_ttl_ms=50, lock_timeout_s=1.0)
    first.put(USER, UserState(n_txns=1))
    with pytest.raises(StateLockLost), first.lock(USER):
        time.sleep(0.12)  # TTL expires; a second replica takes the lock meanwhile
        with second.lock(USER):
            second.put(USER, UserState(n_txns=2))
            first.put(USER, UserState(n_txns=99))  # stale holder: must be refused
    assert first.get(USER).n_txns == 2
    with second.lock(USER):  # first's release did not delete second's (already released) lock
        pass


def test_release_never_deletes_another_owners_lock() -> None:
    first, second = _redis_replicas(2, lock_ttl_ms=50, lock_timeout_s=1.0)
    with first.lock(USER):
        time.sleep(0.12)
        second._acquire(USER)  # another replica now owns the lock
    # first's exit must not have released second's lock
    with pytest.raises(StateLockTimeout):
        RedisStateStore(
            "redis://fake", client=second._r, lock_timeout_s=0.02, lock_ttl_ms=5000
        )._acquire(USER)


def test_lock_is_reentrant_and_unlocked_put_still_works() -> None:
    (store,) = _redis_replicas(1, lock_timeout_s=0.05)
    store.put(USER, UserState(n_txns=5))  # no lock: plain write (offline / legacy callers)
    with store.lock(USER), store.lock(USER):
        state = store.get(USER)
        state.n_txns += 1
        store.put(USER, state)
    assert store.get(USER).n_txns == 6
    mem = InMemoryStateStore()
    with mem.lock(USER), mem.lock(USER):
        mem.put(USER, UserState(n_txns=1))
    assert mem.get(USER).n_txns == 1


def test_user_lock_falls_back_for_stores_without_lock() -> None:
    class PlainStore:
        def __init__(self) -> None:
            self.data: dict[str, UserState] = {}

        def get(self, user_id: str) -> UserState:
            return self.data.get(user_id) or UserState()

        def put(self, user_id: str, state: UserState) -> None:
            self.data[user_id] = state

    store = PlainStore()
    _run_threads(N_THREADS, lambda _: [_slow_increment(store, True) for _ in range(PER_THREAD)])
    assert store.get(USER).n_txns == N_THREADS * PER_THREAD
