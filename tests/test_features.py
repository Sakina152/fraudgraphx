import numpy as np
import pandas as pd
import pytest

from src import config, features


@pytest.fixture
def transactions():
    """Random activity between few accounts, with many tied timestamps."""
    rng = np.random.default_rng(0)
    n = 400
    minutes = np.sort(rng.integers(0, 5 * 24 * 6, n)) * 10
    return pd.DataFrame(
        {
            "timestamp": pd.Timestamp("2022-09-01") + pd.to_timedelta(minutes, unit="min"),
            "src": rng.integers(0, 8, n),
            "dst": rng.integers(0, 8, n),
            "usd": rng.uniform(1, 100, n),
        }
    )


def test_graph_features_match_brute_force(transactions):
    df = transactions
    out = features.graph_features(df, df["usd"].to_numpy())
    real = df[df["src"] != df["dst"]]
    contacts = real.drop_duplicates(["src", "dst"])

    def window(frame, now, hours):
        start = now - pd.Timedelta(hours=hours)
        return frame[(frame["timestamp"] >= start) & (frame["timestamp"] < now)]

    for i, tx in df.iterrows():
        now = tx["timestamp"]
        for side in ("src", "dst"):
            for direction, column in (("out", "src"), ("in", "dst")):
                mine = real[real[column] == tx[side]]
                for hours in config.WINDOWS_HOURS:
                    past = window(mine, now, hours)
                    new = window(contacts[contacts[column] == tx[side]], now, hours)
                    prefix = f"{side}_{direction}"
                    assert out.at[i, f"{prefix}_count_{hours}h"] == len(past)
                    assert out.at[i, f"{prefix}_new_partners_{hours}h"] == len(new)
                    expected = np.log1p(past["usd"].sum())
                    assert out.at[i, f"{prefix}_log_usd_{hours}h"] == pytest.approx(expected, abs=1e-4)
                before = mine.loc[mine["timestamp"] < now, "timestamp"]
                gap = (now - before.max()).total_seconds() / 60 if len(before) else np.nan
                assert out.at[i, f"{side}_minutes_since_{direction}"] == pytest.approx(gap, nan_ok=True)

        past = window(real, now, max(config.WINDOWS_HOURS))
        same = (past["src"] == tx["src"]) & (past["dst"] == tx["dst"])
        back = (past["src"] == tx["dst"]) & (past["dst"] == tx["src"])
        if tx["src"] != tx["dst"]:
            assert out.at[i, "pair_count"] == same.sum()
            assert out.at[i, "reverse_pair_count"] == back.sum()


def test_graph_features_ignore_the_future(transactions):
    df = transactions
    cut = df["timestamp"].iloc[200]
    past = df[df["timestamp"] <= cut]
    full = features.graph_features(df, df["usd"].to_numpy()).iloc[: len(past)]
    truncated = features.graph_features(past, past["usd"].to_numpy())
    # Sums of floats can differ in the last bits, hence the tolerance.
    pd.testing.assert_frame_equal(full, truncated, rtol=1e-5, atol=1e-4)


def test_usd_rates_use_both_exchange_directions():
    train = pd.DataFrame(
        {
            "amount_paid": [10.0, 30.0, 5.0],
            "payment_currency": ["Euro", "US Dollar", "Euro"],
            "amount_received": [12.0, 10.0, 5.0],
            "receiving_currency": ["US Dollar", "UK Pound", "Euro"],
        }
    )
    rates = features.usd_rates(train)
    assert rates["Euro"] == pytest.approx(1.2)
    assert rates["UK Pound"] == pytest.approx(3.0)
    assert rates["US Dollar"] == 1.0
