"""Print the results tables in Markdown, from the saved results files.

Usage: python -m src.report
"""

import json

import pandas as pd

from src import config

NAMES = {
    "logistic_regression": "Logistic regression",
    "xgboost": "XGBoost",
    "xgboost_graph": "XGBoost + graph features",
    "sage": "GraphSAGE",
    "gine": "GINe",
    "gine_hybrid": "GINe + graph features",
    "ensemble": "Blend: XGBoost + graph features and GINe",
}
METRICS = ["pr_auc", "f1", "precision", "recall"]


def load_runs() -> list[dict]:
    runs = []
    if config.BASELINE_RESULTS.exists():
        for model, result in json.loads(config.BASELINE_RESULTS.read_text()).items():
            runs += [{"model": model, **run} for run in result["runs"]]
    for path in sorted(config.RESULTS_DIR.glob("[ge]n*/*.json")):
        runs.append(json.loads(path.read_text()))
    return runs


def mean_std(values: pd.Series) -> str:
    if len(values) == 1:
        return f"{values.iloc[0]:.3f}"
    return f"{values.mean():.3f} ± {values.std():.3f}"


def tables(runs: list[dict]) -> str:
    order = [m for m in NAMES if any(r["model"] == m for r in runs)]
    test = pd.DataFrame([{"model": r["model"], **r["test"]} for r in runs])
    rows = []
    for model in order:
        group = test[test["model"] == model]
        cells = [mean_std(group[m]) for m in METRICS]
        rows.append(f"| {NAMES[model]} | {len(group)} | " + " | ".join(cells) + " |")
    header = "| Model | Runs | PR-AUC | F1 | Precision | Recall |\n|---|---|---|---|---|---|"
    out = [header, *rows]

    recall = pd.DataFrame(
        [{"model": r["model"], **r["test_recall_by_pattern"]} for r in runs]
    ).groupby("model").mean()
    patterns = sorted(c for c in recall if c != "NONE") + ["NONE"]
    out += ["", "| Model | " + " | ".join(p.title() for p in patterns) + " |"]
    out.append("|---" * (len(patterns) + 1) + "|")
    for model in order:
        cells = [f"{recall.at[model, p]:.2f}" for p in patterns]
        out.append(f"| {NAMES[model]} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def main() -> None:
    print(tables(load_runs()))


if __name__ == "__main__":
    main()
