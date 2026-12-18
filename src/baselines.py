"""Train the tabular baselines, with and without graph features.

Settings are chosen on validation PR-AUC, training on a sample of normal rows to
keep the search fast. The chosen settings are then retrained on all rows over
several seeds, and only those models are scored on the test set.

Scores for every validation and test transaction go to outputs/baselines/.

Usage: python -m src.baselines [--models xgboost_graph ...]
"""

import argparse
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import xgboost as xgb
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config
from src.evaluate import summarise
from src.features import CATEGORICAL, LABEL_COLUMNS, TRANSACTION_FEATURES

SEEDS = (0, 1, 2)
MAX_ROUNDS = 600
EARLY_STOPPING = 30
SEARCH_NORMAL_ROWS = 1_000_000
BASE_PARAMS = {
    "objective": "binary:logistic",
    "eval_metric": "aucpr",
    "tree_method": "hist",
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    # Without this cap, some seeds diverge in the first rounds because
    # laundering is so rare (validation PR-AUC 0.29 instead of 0.52).
    "max_delta_step": 1,
    "nthread": 10,
}
GRID = [
    {"max_depth": 6, "learning_rate": 0.1, "min_child_weight": 1},
    {"max_depth": 6, "learning_rate": 0.05, "min_child_weight": 10},
    {"max_depth": 9, "learning_rate": 0.05, "min_child_weight": 10},
]


def load_splits(columns: list[str]) -> dict[str, pd.DataFrame]:
    return {
        split: pd.read_parquet(
            config.FEATURES_PARQUET,
            columns=[*columns, "is_laundering", "pattern"],
            filters=[("split", "==", split)],
        )
        for split in ("train", "val", "test")
    }


def run_logistic_regression(splits: dict) -> dict:
    """Fit on all laundering plus a sample of normal rows, to fit in memory."""
    train = splits["train"]
    normal = train[train["is_laundering"] == 0].sample(300_000, random_state=config.SEED)
    train = pd.concat([train[train["is_laundering"] == 1], normal])
    numeric = [c for c in TRANSACTION_FEATURES if c not in CATEGORICAL and c != "hour"]
    model = make_pipeline(
        make_column_transformer(
            (StandardScaler(), numeric),
            (OneHotEncoder(handle_unknown="ignore"), [*CATEGORICAL, "hour"]),
        ),
        LogisticRegression(class_weight="balanced", max_iter=1000),
    )
    model.fit(train[TRANSACTION_FEATURES], train["is_laundering"])
    scores = {
        split: model.predict_proba(splits[split][TRANSACTION_FEATURES])[:, 1]
        for split in ("val", "test")
    }
    save_scores("logistic_regression", config.SEED, scores["val"], scores["test"])
    return {"runs": [summarise(splits["val"], splits["test"], scores["val"], scores["test"])]}


def sample_normal(train: pd.DataFrame, n: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Keep all laundering and n normal rows, weighted to represent all of them."""
    normal = train[train["is_laundering"] == 0]
    sample = pd.concat(
        [train[train["is_laundering"] == 1], normal.sample(n, random_state=config.SEED)]
    )
    weights = np.where(sample["is_laundering"] == 1, 1.0, len(normal) / n)
    return sample, weights


SCORES_DIR = config.OUTPUT_DIR / "baselines"
MODELS = ("logistic_regression", "xgboost", "xgboost_graph")


def save_scores(name: str, seed: int, val: np.ndarray, test: np.ndarray) -> None:
    SCORES_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(SCORES_DIR / f"{name}_seed{seed}.npz", val=val, test=test)


def run_xgboost(splits: dict, columns: list[str], name: str) -> dict:
    def matrix(frame, **kwargs):
        return xgb.QuantileDMatrix(
            frame[columns], frame["is_laundering"], enable_categorical=True, **kwargs
        )

    def fit(params, seed, train, val):
        return xgb.train(
            {**BASE_PARAMS, **params, "seed": seed},
            train,
            num_boost_round=MAX_ROUNDS,
            evals=[(val, "val")],
            early_stopping_rounds=EARLY_STOPPING,
            verbose_eval=False,
        )

    sample, weights = sample_normal(splits["train"], SEARCH_NORMAL_ROWS)
    train = matrix(sample, weight=weights)
    val = matrix(splits["val"], ref=train)
    search = []
    for params in GRID:
        model = fit(params, config.SEED, train, val)
        search.append({**params, "rounds": model.best_iteration + 1, "val_pr_auc": model.best_score})
        print("  ", search[-1], flush=True)
    best = GRID[int(np.argmax([s["val_pr_auc"] for s in search]))]

    train = matrix(splits["train"])
    val, test = matrix(splits["val"], ref=train), matrix(splits["test"], ref=train)
    runs, importance = [], []
    for seed in SEEDS:
        model = fit(best, seed, train, val)
        best_rounds = (0, model.best_iteration + 1)
        val_scores = model.predict(val, iteration_range=best_rounds)
        test_scores = model.predict(test, iteration_range=best_rounds)
        save_scores(name, seed, val_scores, test_scores)
        runs.append(summarise(splits["val"], splits["test"], val_scores, test_scores))
        print("   seed", seed, "validation PR-AUC", round(model.best_score, 4), flush=True)
        importance.append(model.get_score(importance_type="total_gain"))
    gain = pd.DataFrame(importance).fillna(0).mean()
    top = (gain / gain.sum()).sort_values(ascending=False).head(15)
    return {"params": best, "search": search, "runs": runs, "importance": top.to_dict()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    models = parser.parse_args().models

    names = pq.read_schema(config.FEATURES_PARQUET).names
    all_columns = [c for c in names if c not in LABEL_COLUMNS]
    splits = load_splits(all_columns)

    # Keep earlier results for models that are not rerun.
    path = config.BASELINE_RESULTS
    results = json.loads(path.read_text()) if path.exists() else {}
    for name in models:
        print(name, flush=True)
        if name == "logistic_regression":
            results[name] = run_logistic_regression(splits)
        else:
            columns = all_columns if name == "xgboost_graph" else TRANSACTION_FEATURES
            results[name] = run_xgboost(splits, columns, name)

    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({m: results[m] for m in MODELS if m in results}, indent=2) + "\n")

    for name in models:
        test = pd.DataFrame([run["test"] for run in results[name]["runs"]])
        print(f"{name:20}", "  ".join(f"{k} {test[k].mean():.3f}" for k in test))


if __name__ == "__main__":
    main()
