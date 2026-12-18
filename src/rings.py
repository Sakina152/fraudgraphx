"""Group flagged transactions into candidate laundering rings.

A ring is a set of accounts connected by flagged transactions. An investigator
reviews one ring as one case, instead of each transaction separately.

Usage: python -m src.rings --model xgboost_graph --seed 0
"""

import argparse
import json

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from src import config, data
from src.evaluate import best_f1_threshold

RESULTS_DIR = config.RESULTS_DIR / "rings"
RINGS_DIR = config.OUTPUT_DIR / "rings"


def find_rings(flagged: pd.DataFrame, min_accounts: int = 3) -> pd.DataFrame:
    """Label each flagged transaction with a ring id, or -1 if it is in none.

    `flagged` needs src, dst and score columns. Rings are numbered by total
    score, highest first.
    """
    links = flagged[flagged["src"] != flagged["dst"]]
    accounts, codes = np.unique(np.r_[links["src"], links["dst"]], return_inverse=True)
    n = len(accounts)
    src_code, dst_code = codes[: len(links)], codes[len(links) :]
    graph = coo_matrix((np.ones(len(links)), (src_code, dst_code)), shape=(n, n))
    _, component = connected_components(graph, directed=False)

    sizes = np.bincount(component)
    ring = np.where(sizes[component[src_code]] >= min_accounts, component[src_code], -1)
    ring = pd.Series(ring, index=links.index).reindex(flagged.index, fill_value=-1)

    totals = flagged.loc[ring >= 0, "score"].groupby(ring[ring >= 0]).sum()
    rank = pd.Series(np.arange(len(totals)), index=totals.sort_values(ascending=False).index)
    return flagged.assign(ring=ring.map(rank).fillna(-1).astype(int))


def summarise_rings(flagged: pd.DataFrame) -> pd.DataFrame:
    """One row per ring, for investigators and for evaluation."""
    members = flagged[flagged["ring"] >= 0]
    accounts = pd.concat(
        [members[["ring", "src"]].set_axis(["ring", "account"], axis=1),
         members[["ring", "dst"]].set_axis(["ring", "account"], axis=1)]
    ).drop_duplicates()
    out = members.groupby("ring").agg(
        transactions=("score", "size"),
        total_score=("score", "sum"),
        mean_score=("score", "mean"),
        start=("timestamp", "min"),
        end=("timestamp", "max"),
        laundering_share=("is_laundering", "mean"),
    )
    out.insert(0, "accounts", accounts.groupby("ring").size())
    return out


def evaluate_rings(transactions: pd.DataFrame, flagged: pd.DataFrame) -> dict:
    """How many rings are real, and how many laundering attempts they cover.

    `transactions` is the whole period with an attempt_id column (-1 when a
    transaction belongs to no labelled attempt).
    """
    rings = summarise_rings(flagged)
    attempts = transactions[transactions["attempt_id"] >= 0]
    in_ring = attempts.index.isin(flagged.index[flagged["ring"] >= 0])
    covered = pd.Series(in_ring, index=attempts.index).groupby(attempts["attempt_id"]).mean()
    multi = attempts.groupby("attempt_id").size() >= 2
    in_rings = flagged["ring"] >= 0
    return {
        "flagged_transactions": int(len(flagged)),
        "rings": int(len(rings)),
        "transactions_in_rings": int(in_rings.sum()),
        "ring_transaction_precision": float(flagged.loc[in_rings, "is_laundering"].mean()),
        "outside_ring_precision": float(flagged.loc[~in_rings, "is_laundering"].mean()),
        "rings_mostly_laundering": float((rings["laundering_share"] > 0.5).mean()),
        "top_20_rings_mostly_laundering": float((rings["laundering_share"].head(20) > 0.5).mean()),
        "largest_ring_accounts": int(rings["accounts"].max()) if len(rings) else 0,
        "attempts": int(multi.sum()),
        "attempts_half_covered": float((covered[multi] >= 0.5).mean()),
    }


def attempt_ids(df: pd.DataFrame) -> pd.Series:
    """Which labelled laundering attempt each transaction belongs to, or -1."""
    patterns = data.load_patterns()
    laundering = df.loc[df["is_laundering"] == 1, data.PATTERN_KEYS]
    matched = laundering.merge(
        patterns[[*data.PATTERN_KEYS, "attempt_id"]], on=data.PATTERN_KEYS, how="left"
    )
    ids = pd.Series(matched["attempt_id"].to_numpy(), index=laundering.index)
    return ids.reindex(df.index).fillna(-1).astype(int)


def n_train_rows() -> int:
    """Rows are sorted by time, so train rows come first in the file."""
    split = pd.read_parquet(config.TRANSACTIONS_PARQUET, columns=["split"])["split"]
    return int((split == "train").sum())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="xgboost_graph")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min-accounts", type=int, default=3)
    args = parser.parse_args()

    (path,) = config.OUTPUT_DIR.glob(f"*/{args.model}_seed{args.seed}.npz")
    scores = np.load(path)
    # Only validation and test rows, to keep memory low.
    columns = ["src", "dst", "is_laundering", "split", "amount_received", "receiving_currency",
               *data.PATTERN_KEYS]
    df = pd.read_parquet(
        config.TRANSACTIONS_PARQUET, columns=columns, filters=[("split", "in", ["val", "test"])]
    )
    # Row positions in the full file, so other tools can join on them.
    df.index = df.index + n_train_rows()
    val = df[df["split"] == "val"]
    test = df[df["split"] == "test"].assign(score=scores["test"])
    threshold = best_f1_threshold(val["is_laundering"].to_numpy(), scores["val"])
    test = test.assign(attempt_id=attempt_ids(test))

    flagged = find_rings(test[test["score"] >= threshold], args.min_accounts)
    result = {
        "model": args.model,
        "seed": args.seed,
        "threshold": threshold,
        "min_accounts": args.min_accounts,
        **evaluate_rings(test, flagged),
    }
    name = f"{args.model}_seed{args.seed}"
    for folder in (RESULTS_DIR, RINGS_DIR):
        folder.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
    summarise_rings(flagged).to_csv(RINGS_DIR / f"{name}.csv")
    members = flagged[flagged["ring"] >= 0].drop(columns="split")
    members.rename_axis("row").to_parquet(RINGS_DIR / f"{name}_transactions.parquet")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
