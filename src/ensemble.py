"""Blend XGBoost + graph features with GINe.

Each model's scores are turned into percentiles of its own validation scores,
so the two scales become comparable without looking at the test set. The
blend weight is chosen on validation PR-AUC.

Usage: python -m src.ensemble
"""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src import config
from src.evaluate import summarise

MEMBERS = {"xgboost_graph": "baselines", "gine": "gnn"}
WEIGHTS = np.round(np.arange(0, 1.01, 0.1), 1)  # weight of the first member
SEEDS = (0, 1, 2)
RESULTS_DIR = config.RESULTS_DIR / "ensemble"
SCORES_DIR = config.OUTPUT_DIR / "ensemble"


def percentile(reference: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Share of reference scores below each score."""
    return np.searchsorted(np.sort(reference), scores, side="left") / len(reference)


def blend(first: dict, second: dict, weight: float) -> dict[str, np.ndarray]:
    return {
        split: weight * percentile(first["val"], first[split])
        + (1 - weight) * percentile(second["val"], second[split])
        for split in ("val", "test")
    }


def choose_weight(y_val: np.ndarray, first: dict, second: dict) -> tuple[float, dict]:
    search = {
        float(w): float(average_precision_score(y_val, blend(first, second, w)["val"]))
        for w in WEIGHTS
    }
    return max(search, key=search.get), search


def main() -> None:
    frame = pd.read_parquet(config.FEATURES_PARQUET, columns=["is_laundering", "split", "pattern"])
    val, test = frame[frame["split"] == "val"], frame[frame["split"] == "test"]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    SCORES_DIR.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        first, second = (
            np.load(config.OUTPUT_DIR / folder / f"{name}_seed{seed}.npz")
            for name, folder in MEMBERS.items()
        )
        weight, search = choose_weight(val["is_laundering"].to_numpy(), first, second)
        scores = blend(first, second, weight)
        np.savez_compressed(SCORES_DIR / f"ensemble_seed{seed}.npz", **scores)
        result = {
            "model": "ensemble",
            "seed": seed,
            "members": list(MEMBERS),
            "weight": weight,
            "val_pr_auc_by_weight": search,
            **summarise(val, test, scores["val"], scores["test"]),
        }
        (RESULTS_DIR / f"ensemble_seed{seed}.json").write_text(json.dumps(result, indent=2) + "\n")
        print(f"seed {seed}: weight {weight}, test PR-AUC {result['test']['pr_auc']:.3f}")


if __name__ == "__main__":
    main()
