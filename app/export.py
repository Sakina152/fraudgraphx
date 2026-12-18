"""Build the small data bundle the dashboard reads (app/data/).

The deployed dashboard cannot see data/ or outputs/, so everything it shows is
copied here first, cut down to what the pages need.

Usage: python -m app.export
"""

import json
from pathlib import Path

import pandas as pd

from src import config

APP_DATA = Path(__file__).resolve().parent / "data"
BEST_MODEL = "ensemble"
BEST_SEED = 0
RING_MODELS = ["xgboost_graph", "gine", "ensemble"]
TRANSACTION_COLUMNS = [
    "ring", "score", "src", "dst", "timestamp", "from_bank", "from_account", "to_bank",
    "to_account", "amount_paid", "payment_currency", "payment_format", "is_laundering",
    "attempt_id", "pattern",
]
NEIGHBOUR_COLUMNS = [
    "row", "rank", "past_row", "importance", "timestamp", "src", "dst", "amount_paid",
    "payment_currency", "payment_format", "is_laundering",
]


def runs_table(runs: list[dict]) -> pd.DataFrame:
    """One row per model and seed: test metrics and test recall by pattern."""
    rows = []
    for run in runs:
        row = {"model": run["model"], "seed": run.get("seed", 0)}
        row.update({f"test_{k}": v for k, v in run["test"].items()})
        row.update({f"val_{k}": v for k, v in run.get("val", {}).items()})
        row.update({f"recall_{k}": v for k, v in run.get("test_recall_by_pattern", {}).items()})
        rows.append(row)
    return pd.DataFrame(rows)


def ring_results_table(paths: list[Path]) -> pd.DataFrame:
    """One row per ring-detection result file (model and seed)."""
    return pd.DataFrame([json.loads(Path(p).read_text()) for p in sorted(paths)])


def add_pattern(transactions: pd.DataFrame, patterns: pd.DataFrame) -> pd.DataFrame:
    """Attach the pattern name of each transaction's laundering attempt (None if none)."""
    names = patterns.drop_duplicates("attempt_id").set_index("attempt_id")["pattern"]
    return transactions.assign(pattern=transactions["attempt_id"].map(names))


def ring_transactions(transactions: pd.DataFrame) -> pd.DataFrame:
    """Keep the columns the dashboard needs; the row position becomes a column."""
    columns = [c for c in TRANSACTION_COLUMNS if c in transactions]
    out = transactions[columns].rename_axis("row").reset_index()
    return out.sort_values(["ring", "timestamp"]).reset_index(drop=True)


def keep_rows(explanations: pd.DataFrame, rows) -> pd.DataFrame:
    """Only explanations of the given transactions (row positions)."""
    return explanations[explanations["row"].isin(set(rows))].reset_index(drop=True)


def export(out: Path = APP_DATA) -> dict:
    from src import data
    from src.report import NAMES, load_runs

    out.mkdir(parents=True, exist_ok=True)
    written = {}

    def save(df: pd.DataFrame, name: str) -> None:
        path = out / name
        if name.endswith(".parquet"):
            df.to_parquet(path, index=False)
        else:
            df.to_csv(path, index=False)
        written[name] = len(df)

    runs = load_runs()
    save(runs_table(runs), "runs.csv")
    save(ring_results_table(list((config.RESULTS_DIR / "rings").glob("*.json"))),
         "ring_results.csv")

    name = f"{BEST_MODEL}_seed{BEST_SEED}"
    rings_dir = config.OUTPUT_DIR / "rings"
    save(pd.read_csv(rings_dir / f"{name}.csv"), "rings.csv")
    members = pd.read_parquet(rings_dir / f"{name}_transactions.parquet")
    members = add_pattern(members, data.load_patterns()[["attempt_id", "pattern"]])
    members = ring_transactions(members)
    save(members, "ring_transactions.parquet")

    explain_dir = config.OUTPUT_DIR / "explanations"
    features = explain_dir / "xgboost_features.parquet"
    neighbours = explain_dir / "gine_neighbours.parquet"
    for path, target, columns in (
        (features, "explain_features.parquet", None),
        (neighbours, "explain_neighbours.parquet", NEIGHBOUR_COLUMNS),
    ):
        stale = out / target
        if path.exists():
            df = pd.read_parquet(path, columns=columns)
            save(keep_rows(df, members["row"]), target)
        elif stale.exists():
            stale.unlink()

    # The run whose rings are shown, so the weight matches them.
    ensemble = next(
        (r for r in runs if r["model"] == BEST_MODEL and r.get("seed") == BEST_SEED), {}
    )
    test = pd.read_parquet(config.TRANSACTIONS_PARQUET, columns=["is_laundering"],
                           filters=[("split", "==", "test")])["is_laundering"]
    meta = {
        "names": NAMES,
        "best_model": BEST_MODEL,
        "best_seed": BEST_SEED,
        "ensemble_members": ensemble.get("members", []),
        "ensemble_weight": ensemble.get("weight"),
        # Share of laundering in the test days: the PR-AUC of random guessing.
        "test_transactions": int(len(test)),
        "test_laundering": int(test.sum()),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    written["meta.json"] = 1
    return written


def main() -> None:
    written = export()
    size = sum(p.stat().st_size for p in APP_DATA.iterdir()) / 1e6
    for name, rows in written.items():
        print(f"{name:32} {rows:>7} rows")
    print(f"Bundle: {size:.2f} MB in {APP_DATA}")


if __name__ == "__main__":
    main()
