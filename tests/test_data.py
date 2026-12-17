import pandas as pd
import pytest

from src import data

HEADER = (
    "Timestamp,From Bank,Account,To Bank,Account,Amount Received,"
    "Receiving Currency,Amount Paid,Payment Currency,Payment Format,Is Laundering\n"
)


def row(timestamp, src="A", dst="B", src_bank="001", dst_bank="02", label=0):
    return f"{timestamp},{src_bank},{src},{dst_bank},{dst},5.0,Euro,5.0,Euro,ACH,{label}\n"


@pytest.fixture
def raw(tmp_path):
    """Ten transactions in reverse time order, plus one in the trimmed tail."""
    lines = [row(f"2022/09/{day:02d} 10:00") for day in range(10, 0, -1)]
    lines.append(row("2022/09/12 10:00", label=1))
    path = tmp_path / "trans.csv"
    path.write_text(HEADER + "".join(lines))
    return data.load_raw(path)


def test_load_raw_keeps_leading_zeros_in_bank_codes(raw):
    assert raw["from_bank"].unique().tolist() == ["001"]
    assert raw["timestamp"].iloc[0] == pd.Timestamp("2022-09-10 10:00")


def test_prepare_drops_simulation_tail_and_sorts(raw):
    df = data.prepare(raw)
    assert len(df) == 10
    assert df["is_laundering"].sum() == 0
    assert df["timestamp"].is_monotonic_increasing


def test_splits_are_strictly_chronological(raw):
    df = data.prepare(raw)
    times = df.groupby("split")["timestamp"].agg(["min", "max"])
    assert times.loc["train", "max"] < times.loc["val", "min"]
    assert times.loc["val", "max"] < times.loc["test", "min"]
    assert df["split"].value_counts().to_dict() == {"train": 6, "val": 2, "test": 2}


def test_tied_timestamps_stay_in_one_split():
    # The 60% boundary falls in the middle of the repeated timestamp.
    hours = [0, 1, 2, 3, 5, 5, 5, 5, 8, 9]
    times = pd.Series(pd.Timestamp("2022-09-01") + pd.to_timedelta(hours, unit="h"))
    split = data.assign_split(times)
    assert len(set(split[4:8])) == 1


def test_node_ids_are_shared_across_directions_and_separate_banks():
    df = pd.DataFrame(
        {
            "from_bank": ["1", "2", "9"],
            "from_account": ["A", "B", "A"],
            "to_bank": ["2", "1", "2"],
            "to_account": ["B", "A", "B"],
        }
    )
    out = data.add_node_ids(df)
    assert out["src"].iloc[0] == out["dst"].iloc[1]
    assert out["dst"].iloc[0] == out["src"].iloc[1]
    assert out["src"].iloc[2] != out["src"].iloc[0]


def test_load_patterns_groups_transactions_by_attempt(tmp_path):
    path = tmp_path / "patterns.txt"
    path.write_text(
        "BEGIN LAUNDERING ATTEMPT - FAN-OUT:  Max 16-degree Fan-Out\n"
        + row("2022/09/01 00:06", label=1)
        + row("2022/09/01 04:33", label=1)
        + "END LAUNDERING ATTEMPT - FAN-OUT\n\n"
        + "BEGIN LAUNDERING ATTEMPT - STACK\n"
        + row("2022/09/02 00:00", label=1)
        + "END LAUNDERING ATTEMPT - STACK\n"
    )
    df = data.load_patterns(path)
    assert df["pattern"].tolist() == ["FAN-OUT", "FAN-OUT", "STACK"]
    assert df["attempt_id"].tolist() == [0, 0, 1]


def test_add_patterns_labels_only_matching_laundering(raw):
    df = data.prepare(raw)
    df.loc[[3, 5], "is_laundering"] = 1
    patterns = df.loc[[3], data.PATTERN_KEYS].assign(pattern="CYCLE")
    out = data.add_patterns(df, patterns)
    assert out["pattern"].notna().sum() == 1
    assert out.at[3, "pattern"] == "CYCLE"
