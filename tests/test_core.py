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
    store = RedisStateStore(url="redis://fake", client=fakeredis.FakeRedis())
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


def test_load_dataset_synthetic():
    df = load_dataset("synthetic", n_users=10, days=2, seed=0)
    assert set(RAW_COLUMNS) <= set(df.columns)
