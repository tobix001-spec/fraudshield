import numpy as np
import pandas as pd
import pytest

from fraudshield.data import generate_transactions, load_dataset, validate_transactions
from fraudshield.features import (
    FEATURE_NAMES,
    FeatureComputer,
    InMemoryStateStore,
    RedisStateStore,
    UserState,
    build_offline_features,
)
from fraudshield.schemas import RAW_COLUMNS, Transaction


@pytest.fixture(scope="module")
def txns() -> pd.DataFrame:
    return generate_transactions(n_users=150, days=10, seed=7, victim_rate=0.2)


def test_generator_shape_and_labels(txns):
    assert set(RAW_COLUMNS) <= set(txns.columns)
    assert txns["transaction_id"].is_unique
    assert txns["timestamp"].is_monotonic_increasing
    assert 0 < txns["is_fraud"].mean() < 0.2
    assert set(txns.loc[txns.is_fraud == 1, "fraud_pattern"]) <= {
        "account_takeover",
        "card_testing",
        "stealth",
    }


def test_generator_is_deterministic():
    a = generate_transactions(n_users=20, days=3, seed=1)
    b = generate_transactions(n_users=20, days=3, seed=1)
    pd.testing.assert_frame_equal(a, b)


def test_validation_passes_and_catches_errors(txns):
    assert validate_transactions(txns).ok
    bad = txns.copy()
    bad.loc[0, "amount"] = -1
    bad.loc[1, "txn_type"] = "BITCOIN"
    rep = validate_transactions(bad)
    assert not rep.ok and len(rep.errors) == 2


def test_offline_features_columns(txns):
    feats = build_offline_features(txns)
    assert list(feats.columns[3:-1]) == FEATURE_NAMES
    assert len(feats) == len(txns)
    assert not feats[FEATURE_NAMES].isna().any().any()


def _online_features(txns: pd.DataFrame, store) -> pd.DataFrame:
    """Simulate the API: one pydantic Transaction at a time, in arrival order."""
    rows = []
    for rec in txns.sort_values(["timestamp", "transaction_id"]).to_dict("records"):
        txn = Transaction(**{k: rec[k] for k in RAW_COLUMNS})
        rows.append(FeatureComputer.to_vector(FeatureComputer.compute_and_update(txn, store)))
    return pd.DataFrame(rows, columns=FEATURE_NAMES)


def test_train_serve_parity_in_memory(txns):
    offline = build_offline_features(txns)[FEATURE_NAMES].reset_index(drop=True)
    online = _online_features(txns, InMemoryStateStore())
    np.testing.assert_allclose(offline.to_numpy(), online.to_numpy(), rtol=1e-9, atol=1e-9)


def test_train_serve_parity_redis(txns):
    fakeredis = pytest.importorskip("fakeredis")
    subset = txns.head(400)
    # Own server: merchant counters are global keys, so state must not leak between tests.
    client = fakeredis.FakeRedis(server=fakeredis.FakeServer())
    store = RedisStateStore(url="redis://fake", client=client)
    offline = build_offline_features(subset)[FEATURE_NAMES].reset_index(drop=True)
    online = _online_features(subset, store)
    np.testing.assert_allclose(offline.to_numpy(), online.to_numpy(), rtol=1e-9, atol=1e-9)


def test_no_lookahead_first_txn_has_empty_history():
    df = generate_transactions(n_users=5, days=2, seed=3)
    feats = build_offline_features(df)
    first = feats.groupby("user_id").head(1)
    assert (first["user_total_txns"] == 0).all()
    assert (first["is_new_merchant"] == 1).all()


def test_velocity_window():
    store = InMemoryStateStore()
    base = dict(
        user_id="u",
        merchant_id="m",
        txn_type="PAYMENT",
        device_id="d",
        country="US",
        home_country="US",
        amount=10.0,
    )
    for t in [0, 600, 1200]:
        FeatureComputer.compute_and_update({**base, "timestamp": float(t)}, store)
    f = FeatureComputer.compute({**base, "timestamp": 4000.0}, store.get("u"))
    assert f["user_txn_count_1h"] == 2  # t=600,1200 within 1h of 4000; t=0 is not
    assert f["user_txn_count_24h"] == 3
    assert f["seconds_since_last_txn"] == 2800


def test_user_state_roundtrip():
    s = UserState(n_txns=2, sum_amount=5.0, last_ts=1.0, recent=[[1.0, 2.5]], merchants=["m"])
    assert UserState.from_json(s.to_json()) == s
    s.merchant_counts, s.type_counts, s.log_amt_m2 = {"m": 2}, {"PAYMENT": 2}, 0.25
    assert UserState.from_json(s.to_json()) == s


def test_pre_v2_state_json_still_loads():
    old = (
        '{"n_txns":3,"sum_amount":60.0,"last_ts":100.0,"recent":[[90.0,20.0],[100.0,35.0]],'
        '"merchants":["m1","m2"],"devices":["d"],"countries":["US"]}'
    )
    s = UserState.from_json(old)
    assert s.n_txns == 3 and s.merchants == ["m1", "m2"]
    assert s.merchant_counts == {"m1": 1, "m2": 1}
    assert s.max_amount == 35.0
    assert s.n_log_amt == 0 and s.type_counts == {}
    # Features work on a migrated state; z-score waits for 2 new observations.
    txn = dict(
        user_id="u",
        merchant_id="m1",
        txn_type="PAYMENT",
        device_id="d",
        country="US",
        home_country="US",
        amount=70.0,
        timestamp=200.0,
    )
    f = FeatureComputer.compute(txn, s)
    assert f["amount_log_zscore"] == 0.0 and f["amount_to_max_ratio"] == 2.0
    assert f["merchant_txn_share"] == pytest.approx(1 / 3) and f["txn_type_share"] == 0.0
    # Unknown future fields are ignored (forward compatibility).
    assert UserState.from_json(old[:-1] + ',"some_v3_field":1}').n_txns == 3


def test_v2_feature_values_by_hand():
    store = InMemoryStateStore()
    base = dict(device_id="d", country="US", home_country="US")
    history = [  # (user, merchant, type, amount)
        ("u", "m1", "PAYMENT", 10.0),
        ("u", "m1", "PAYMENT", 30.0),
        ("u", "m2", "TRANSFER", 20.0),
        ("v", "m1", "PAYMENT", 5.0),
    ]
    for i, (u, m, t, a) in enumerate(history):
        txn = {**base, "user_id": u, "merchant_id": m, "txn_type": t, "amount": a}
        FeatureComputer.compute_and_update({**txn, "timestamp": float(i)}, store)

    txn = {**base, "user_id": "u", "merchant_id": "m1", "txn_type": "PAYMENT", "amount": 60.0}
    f = FeatureComputer.compute_and_update({**txn, "timestamp": 10.0}, store)
    logs = np.log1p([10.0, 30.0, 20.0])
    assert f["amount_log_zscore"] == pytest.approx(
        (np.log1p(60.0) - logs.mean()) / logs.std(ddof=1)
    )
    assert f["amount_to_max_ratio"] == pytest.approx(2.0)
    assert f["merchant_txn_share"] == pytest.approx(2 / 3)
    assert f["txn_type_share"] == pytest.approx(2 / 3)
    assert f["merchant_global_share"] == pytest.approx(3 / 4)  # m1: 3 of 4 earlier txns, all users

    first = FeatureComputer.compute_and_update({**txn, "user_id": "w", "timestamp": 11.0}, store)
    assert first["amount_log_zscore"] == 0.0 and first["amount_to_max_ratio"] == 1.0
    assert first["merchant_txn_share"] == 0.0 and first["txn_type_share"] == 0.0
    assert first["merchant_global_share"] == pytest.approx(4 / 5)


def test_merchant_counts_follow_merchant_eviction():
    from fraudshield.features.state import MAX_TRACKED_MERCHANTS

    s = UserState()
    txn = dict(txn_type="PAYMENT", device_id="d", country="US", amount=1.0, timestamp=0.0)
    for i in range(MAX_TRACKED_MERCHANTS + 5):
        FeatureComputer.update({**txn, "merchant_id": f"m{i}"}, s)
    assert len(s.merchants) == MAX_TRACKED_MERCHANTS
    assert set(s.merchant_counts) == set(s.merchants)


def test_redis_merchant_counters_are_global_and_exact():
    fakeredis = pytest.importorskip("fakeredis")
    server = fakeredis.FakeServer()
    a = RedisStateStore("redis://fake", client=fakeredis.FakeRedis(server=server))
    b = RedisStateStore("redis://fake", client=fakeredis.FakeRedis(server=server))
    assert a.incr_merchant("m1") == (0, 0)
    assert b.incr_merchant("m2") == (0, 1)  # another worker/replica sees the same counters
    assert b.incr_merchant("m1") == (1, 2)
    mem = InMemoryStateStore()
    assert [mem.incr_merchant(m) for m in ("m1", "m2", "m1")] == [(0, 0), (0, 1), (1, 2)]


def test_load_dataset_synthetic():
    df = load_dataset("synthetic", n_users=10, days=2, seed=0)
    assert set(RAW_COLUMNS) <= set(df.columns)
