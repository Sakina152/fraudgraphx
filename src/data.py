"""Load, clean and chronologically split the IBM AML transactions.

Usage: python -m src.data
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
from pyarrow import csv

from src import config

# The raw header repeats "Account", so columns are named explicitly.
RAW_COLUMNS = [
    "timestamp",
    "from_bank",
    "from_account",
    "to_bank",
    "to_account",
    "amount_received",
    "receiving_currency",
    "amount_paid",
    "payment_currency",
    "payment_format",
    "is_laundering",
]
# Bank codes have meaningful leading zeros.
STRING_COLUMNS = ["from_bank", "from_account", "to_bank", "to_account"]
# Columns that identify a transaction in both raw files.
PATTERN_KEYS = [
    "timestamp",
    *STRING_COLUMNS,
    "amount_paid",
    "payment_currency",
    "payment_format",
]
TIMESTAMP_FORMAT = "%Y/%m/%d %H:%M"


def load_raw(path: Path = config.TRANSACTIONS_CSV) -> pd.DataFrame:
    table = csv.read_csv(
        path,
        read_options=csv.ReadOptions(skip_rows=1, column_names=RAW_COLUMNS),
        convert_options=csv.ConvertOptions(
            column_types={name: pa.string() for name in STRING_COLUMNS},
            timestamp_parsers=[TIMESTAMP_FORMAT],
        ),
    )
    return table.to_pandas()


def load_patterns(path: Path = config.PATTERNS_TXT) -> pd.DataFrame:
    """Parse the labelled laundering attempts into one row per transaction."""
    rows = []
    attempt_id, pattern = -1, None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("BEGIN LAUNDERING ATTEMPT"):
            attempt_id += 1
            pattern = line.split(" - ", 1)[1].split(":")[0].strip()
        elif line.startswith("END LAUNDERING ATTEMPT"):
            pattern = None
        elif line.strip():
            if pattern is None:
                raise ValueError(f"Transaction outside a laundering attempt: {line}")
            rows.append([*line.split(","), attempt_id, pattern])

    df = pd.DataFrame(rows, columns=[*RAW_COLUMNS, "attempt_id", "pattern"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], format=TIMESTAMP_FORMAT)
    for column in ("amount_received", "amount_paid"):
        df[column] = df[column].astype(float)
    df["is_laundering"] = df["is_laundering"].astype(int)
    return df


def add_patterns(df: pd.DataFrame, patterns: pd.DataFrame) -> pd.DataFrame:
    """Attach the laundering pattern name, for evaluation only. None if unlabelled."""
    laundering = df.loc[df["is_laundering"] == 1, PATTERN_KEYS]
    matched = laundering.merge(
        patterns[[*PATTERN_KEYS, "pattern"]], on=PATTERN_KEYS, how="left", validate="many_to_one"
    )
    return df.assign(pattern=pd.Series(matched["pattern"].to_numpy(), index=laundering.index))


def add_node_ids(df: pd.DataFrame) -> pd.DataFrame:
    """Give every (bank, account) pair an integer id shared by both directions."""
    source = df["from_bank"] + "_" + df["from_account"]
    target = df["to_bank"] + "_" + df["to_account"]
    codes, _ = pd.factorize(pd.concat([source, target], ignore_index=True))
    return df.assign(src=codes[: len(df)], dst=codes[len(df) :])


def assign_split(
    timestamps: pd.Series,
    train_fraction: float = config.TRAIN_FRACTION,
    val_fraction: float = config.VAL_FRACTION,
) -> np.ndarray:
    """Label each row train, val or test by time.

    Boundaries are timestamps, so transactions from the same minute never end
    up in different splits.
    """
    ordered = np.sort(timestamps.to_numpy())
    val_start = ordered[int(train_fraction * len(ordered))]
    test_start = ordered[int((train_fraction + val_fraction) * len(ordered))]
    values = timestamps.to_numpy()
    return np.select([values < val_start, values < test_start], ["train", "val"], "test")


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Trim the simulation tail, sort by time, and add node ids and splits."""
    df = df[df["timestamp"] < pd.Timestamp(config.SIMULATION_END)]
    df = df.sort_values("timestamp", kind="stable", ignore_index=True)
    df = add_node_ids(df)
    return df.assign(split=assign_split(df["timestamp"]))


def main() -> None:
    df = add_patterns(prepare(load_raw()), load_patterns())
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(config.TRANSACTIONS_PARQUET, index=False)

    summary = df.groupby("split", sort=False).agg(
        start=("timestamp", "min"),
        end=("timestamp", "max"),
        transactions=("is_laundering", "size"),
        laundering=("is_laundering", "sum"),
        rate=("is_laundering", "mean"),
    )
    print(summary.to_string())


if __name__ == "__main__":
    main()
