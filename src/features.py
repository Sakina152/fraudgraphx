"""Build transaction features and causal graph features.

Graph features describe what both accounts did in a trailing window that ends
strictly before the transaction, so nothing from the same minute or later is
used. Windows are used instead of running totals because totals keep growing
with time, which would make the test period look different from training.

Usage: python -m src.features
"""

import numpy as np
import pandas as pd

from src import config

CATEGORICAL = ["payment_currency", "receiving_currency", "payment_format"]
TRANSACTION_FEATURES = [
    "log_amount_usd",
    "hour",
    "same_bank",
    "self_transfer",
    "currency_exchange",
    *CATEGORICAL,
]
LABEL_COLUMNS = ["timestamp", "src", "dst", "is_laundering", "split", "pattern"]


def usd_rates(train: pd.DataFrame) -> pd.Series:
    """Infer USD value per currency unit from training currency exchanges."""
    usd = "US Dollar"
    valid = train[(train["amount_paid"] > 1) & (train["amount_received"] > 1)]
    to_usd = valid[(valid["receiving_currency"] == usd) & (valid["payment_currency"] != usd)]
    from_usd = valid[(valid["payment_currency"] == usd) & (valid["receiving_currency"] != usd)]
    ratios = pd.concat(
        [
            (to_usd["amount_received"] / to_usd["amount_paid"]).set_axis(to_usd["payment_currency"]),
            (from_usd["amount_paid"] / from_usd["amount_received"]).set_axis(
                from_usd["receiving_currency"]
            ),
        ]
    )
    rates = ratios.groupby(level=0).median()
    rates[usd] = 1.0
    return rates


def transaction_features(df: pd.DataFrame, rates: pd.Series) -> pd.DataFrame:
    """Features visible from a single transaction."""
    amount_usd = df["amount_paid"] * df["payment_currency"].map(rates)
    if amount_usd.isna().any():
        raise ValueError("No USD rate for some payment currencies")
    out = pd.DataFrame(
        {
            "log_amount_usd": np.log1p(amount_usd).astype("float32"),
            "hour": df["timestamp"].dt.hour.astype("int8"),
            "same_bank": (df["from_bank"] == df["to_bank"]).astype("int8"),
            "self_transfer": (df["src"] == df["dst"]).astype("int8"),
            "currency_exchange": (df["payment_currency"] != df["receiving_currency"]).astype("int8"),
        }
    )
    for column in CATEGORICAL:
        out[column] = df[column].astype("category")
    return out


class TrailingWindow:
    """Past events per entity, queryable over the window [t - width, t)."""

    def __init__(self, entity, minute, amount=None):
        self._span = 1 << 20  # larger than any minute offset plus window
        keys = self._key(entity, minute)
        order = np.argsort(keys, kind="stable")
        self._keys = keys[order]
        if amount is not None:
            self._total = np.concatenate([[0.0], np.cumsum(amount[order])])

    def _key(self, entity, minute):
        return entity.astype(np.int64) * self._span + minute + self._span // 2

    def _end(self, entity, minute):
        # Searching in sorted order is far faster: it avoids random memory access.
        keys = self._key(entity, minute)
        order = np.argsort(keys)
        end = np.empty(len(keys), dtype=np.int64)
        end[order] = np.searchsorted(self._keys, keys[order], side="left")
        return end

    def query(self, entity, minute, widths):
        """Yield (count, amount sum) for each window width in minutes."""
        end = self._end(entity, minute)
        for width in widths:
            start = self._end(entity, minute - width)
            yield end - start, np.maximum(self._total[end] - self._total[start], 0)

    def count(self, entity, minute, width):
        return self._end(entity, minute) - self._end(entity, minute - width)

    def minutes_since_last(self, entity, minute):
        """Minutes since the entity's previous event, NaN if it has none."""
        end = self._end(entity, minute)
        previous = self._keys[np.maximum(end - 1, 0)]
        found = (end > 0) & (previous // self._span == entity)
        return np.where(found, self._key(entity, minute) - previous, np.nan)


def graph_features(df: pd.DataFrame, amount_usd: np.ndarray) -> pd.DataFrame:
    """Recent activity of both accounts. `df` must be sorted by timestamp."""
    src, dst = df["src"].to_numpy(np.int64), df["dst"].to_numpy(np.int64)
    minute = ((df["timestamp"] - df["timestamp"].iloc[0]).dt.total_seconds() // 60).to_numpy(np.int64)
    n_nodes = max(src.max(), dst.max()) + 1
    pair, reverse_pair = src * n_nodes + dst, dst * n_nodes + src

    # Self-transfers say nothing about relationships between accounts.
    real = src != dst
    first_contact = real & ~pd.Series(pair).duplicated().to_numpy()

    columns = {}

    def add(name, values):
        columns[name] = values.astype("float32")

    widths = [hours * 60 for hours in config.WINDOWS_HOURS]
    for direction, owner in (("out", src), ("in", dst)):
        activity = TrailingWindow(owner[real], minute[real], amount_usd[real])
        contacts = TrailingWindow(owner[first_contact], minute[first_contact])
        for side, account in (("src", src), ("dst", dst)):
            for hours, (count, total) in zip(
                config.WINDOWS_HOURS, activity.query(account, minute, widths)
            ):
                prefix = f"{side}_{direction}"
                add(f"{prefix}_count_{hours}h", count)
                add(f"{prefix}_log_usd_{hours}h", np.log1p(total))
                add(
                    f"{prefix}_new_partners_{hours}h",
                    contacts.count(account, minute, hours * 60),
                )
            add(
                f"{side}_minutes_since_{direction}",
                activity.minutes_since_last(account, minute),
            )

    pairs = TrailingWindow(pair[real], minute[real])
    longest = max(widths)
    add("pair_count", pairs.count(pair, minute, longest))
    add("reverse_pair_count", pairs.count(reverse_pair, minute, longest))
    return pd.DataFrame(columns, index=df.index)


def build(df: pd.DataFrame) -> pd.DataFrame:
    rates = usd_rates(df[df["split"] == "train"])
    tabular = transaction_features(df, rates)
    amount_usd = (df["amount_paid"] * df["payment_currency"].map(rates)).to_numpy()
    return pd.concat([df[LABEL_COLUMNS], tabular, graph_features(df, amount_usd)], axis=1)


def main() -> None:
    features = build(pd.read_parquet(config.TRANSACTIONS_PARQUET))
    features.to_parquet(config.FEATURES_PARQUET, index=False)
    print(f"{len(features):,} rows, {features.shape[1] - len(LABEL_COLUMNS)} features")


if __name__ == "__main__":
    main()
