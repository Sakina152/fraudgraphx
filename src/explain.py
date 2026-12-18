"""Explain why each transaction in a detected ring was flagged.

Two views, one per model in the ensemble:
  xgboost  The five features that pushed the score most (SHAP values, from
           XGBoost itself). The model is retrained exactly as in
           src/baselines.py, since only its scores were saved.
  gine     The five past transactions that mattered most. Each first-hop past
           transaction in the sampled subgraph is removed, together with
           everything sampled behind it, and the drop in the logit is measured.

Results go to outputs/explanations/, one row per (ring transaction, rank).

Usage: python -m src.explain [--parts xgboost gine]
"""

import argparse
import gc
import json
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src import config
from src.features import LABEL_COLUMNS

EXPLAIN_DIR = config.OUTPUT_DIR / "explanations"
RINGS_FILE = config.OUTPUT_DIR / "rings" / "ensemble_seed0_transactions.parquet"
TOP_K = 5
SEED = 0
CONTEXT_COLUMNS = [
    "timestamp", "src", "dst", "amount_paid", "payment_currency", "payment_format", "is_laundering"
]


def ring_rows() -> np.ndarray:
    return np.sort(pd.read_parquet(RINGS_FILE).index.to_numpy())


def top_k_contributions(
    contributions: np.ndarray, names: list[str], rows: np.ndarray, k: int = TOP_K
) -> pd.DataFrame:
    """The k largest contributions by absolute value for each row, ranked from 1."""
    order = np.argsort(-np.abs(contributions), axis=1, kind="stable")[:, :k]
    position = np.repeat(np.arange(len(rows)), order.shape[1])
    feature = order.ravel()
    return pd.DataFrame(
        {
            "row": rows[position],
            "rank": np.tile(np.arange(1, order.shape[1] + 1), len(rows)),
            "feature": np.asarray(names)[feature],
            "contribution": contributions[position, feature],
        }
    )


def format_value(value) -> str:
    if isinstance(value, (float, np.floating)):
        return "missing" if np.isnan(value) else f"{value:.4g}"
    return str(value)


def explain_xgboost(rows: np.ndarray) -> dict:
    import xgboost as xgb

    from src import baselines

    names = pq.read_schema(config.FEATURES_PARQUET).names
    columns = [c for c in names if c not in LABEL_COLUMNS]
    params = json.loads(config.BASELINE_RESULTS.read_text())["xgboost_graph"]["params"]
    splits = baselines.load_splits(columns)

    def matrix(frame, **kwargs):
        return xgb.QuantileDMatrix(
            frame[columns], frame["is_laundering"], enable_categorical=True, **kwargs
        )

    # Feature rows are in time order and the test split comes last.
    first_test = len(splits["train"]) + len(splits["val"])
    train = matrix(splits["train"])
    val, test = matrix(splits["val"], ref=train), matrix(splits["test"], ref=train)
    del splits["train"]
    gc.collect()
    model = xgb.train(
        # Exactly the baseline settings: XGBoost's results depend on the thread count.
        {**baselines.BASE_PARAMS, **params, "seed": SEED},
        train,
        num_boost_round=baselines.MAX_ROUNDS,
        evals=[(val, "val")],
        early_stopping_rounds=baselines.EARLY_STOPPING,
        verbose_eval=False,
    )
    best_rounds = (0, model.best_iteration + 1)
    test_scores = model.predict(test, iteration_range=best_rounds)
    saved = np.load(config.OUTPUT_DIR / "baselines" / f"xgboost_graph_seed{SEED}.npz")["test"]
    max_diff = float(np.abs(test_scores - saved).max())
    if max_diff > 1e-4:
        raise RuntimeError(
            f"Retrained model differs from the saved scores (max difference {max_diff:.3g}), "
            "so its explanations would describe a different model."
        )
    EXPLAIN_DIR.mkdir(parents=True, exist_ok=True)
    model.save_model(EXPLAIN_DIR / f"xgboost_graph_seed{SEED}.ubj")

    frame = splits["test"].iloc[rows - first_test]
    contributions = model.predict(
        xgb.DMatrix(frame[columns], enable_categorical=True),
        pred_contribs=True,
        iteration_range=best_rounds,
    )
    # The last column is the bias. Contributions plus bias give the logit.
    out = top_k_contributions(contributions[:, :-1], columns, rows)
    position = np.searchsorted(rows, out["row"])
    values = [format_value(frame[f].iloc[p]) for p, f in zip(position, out["feature"])]
    out.insert(3, "value", values)
    out.to_parquet(EXPLAIN_DIR / "xgboost_features.parquet", index=False)
    return {
        "rounds": best_rounds[1],
        "max_abs_diff_test": max_diff,
        "top_feature_counts": out[out["rank"] == 1]["feature"].value_counts().head(5).to_dict(),
    }


# --- GINe occlusion. torch is imported lazily so XGBoost runs need no GPU stack.


def first_hop_ancestor(edge_index, n_seed_nodes: int):
    """For each edge of a sampled forest, the first-hop edge above it.

    Edges point child -> parent, and nodes below n_seed_nodes are the roots.
    A first-hop edge is its own ancestor.
    """
    import torch

    child, parent = edge_index
    n_nodes = int(edge_index.max()) + 1 if edge_index.numel() else n_seed_nodes
    edge_of_child = torch.full((n_nodes,), -1, dtype=torch.long)
    edge_of_child[child] = torch.arange(len(child))
    top = torch.arange(len(child))
    while True:
        deep = parent[top] >= n_seed_nodes
        if not deep.any():
            return top
        top[deep] = edge_of_child[parent[top[deep]]]


def occlude(sub, n_slots: int, copy):
    """Remove one first-hop subtree per seed slot.

    `sub` was sampled for n_slots seeds, where copies of the same transaction
    give identical trees. Slot i keeps everything if copy[i] is 0, and otherwise
    drops its copy[i]-th first-hop edge (in sampling order) and all edges below
    it. Returns the reduced subgraph and, per slot, the past transaction
    removed (-1 for none).
    """
    import torch

    from src.sampler import Subgraph

    top = first_hop_ancestor(sub.edge_index, 2 * n_slots)
    slot = sub.edge_index[1, top] % n_slots
    first = torch.nonzero(top == torch.arange(len(top))).flatten()
    order = torch.argsort(slot[first], stable=True)
    counts = torch.bincount(slot[first], minlength=n_slots)
    starts = torch.cumsum(counts, 0) - counts
    rank = torch.zeros(len(top), dtype=torch.long)
    rank[first[order]] = torch.arange(len(first)) - starts[slot[first[order]]] + 1

    keep = rank[top] != copy[slot]
    removed = torch.full((n_slots,), -1, dtype=torch.long)
    hit = first[rank[first] == copy[slot[first]]]
    removed[slot[hit]] = sub.edge_id[hit]
    reduced = Subgraph(
        edge_index=sub.edge_index[:, keep],
        edge_id=sub.edge_id[keep],
        edge_incoming=sub.edge_incoming[keep],
        edge_age=sub.edge_age[keep],
        node_role=sub.node_role,
    )
    return reduced, removed


def occlusion_logits(model, data, seeds, fanouts, chunk: int = 16) -> pd.DataFrame:
    """Logit of each seed with nothing removed and with each first-hop subtree removed."""
    import torch

    frames = []
    with torch.no_grad():
        for batch in seeds.split(chunk):
            n = len(batch)
            parent = data.sampler.sample(batch, fanouts).edge_index[1]
            n_first = torch.bincount(parent[parent < 2 * n] % n, minlength=n)
            slots = torch.repeat_interleave(batch, n_first + 1)
            copy = torch.cat([torch.arange(m + 1) for m in n_first.tolist()])
            sub, removed = occlude(data.sampler.sample(slots, fanouts), len(slots), copy)
            frames.append(
                pd.DataFrame(
                    {
                        "row": slots.numpy(),
                        "past_row": removed.numpy(),
                        "logit": model(data, slots, sub).numpy(),
                    }
                )
            )
    return pd.concat(frames, ignore_index=True)


def rank_neighbours(logits: pd.DataFrame, k: int = TOP_K) -> pd.DataFrame:
    """Importance is the logit drop when a past transaction is removed.

    A past transaction can be sampled twice (once from each account); only its
    larger effect is kept.
    """
    base = logits[logits["past_row"] < 0].set_index("row")["logit"]
    out = logits[logits["past_row"] >= 0].copy()
    out["importance"] = out["row"].map(base) - out["logit"]
    out = (
        out.sort_values(["row", "importance"], ascending=[True, False])
        .drop_duplicates(["row", "past_row"])
        .groupby("row")
        .head(k)
    )
    out["rank"] = out.groupby("row").cumcount() + 1
    return out[["row", "rank", "past_row", "importance"]].reset_index(drop=True)


def explain_gine(rows: np.ndarray) -> dict:
    import torch

    from src import gnn

    torch.set_num_threads(4)
    settings = gnn.Settings()
    data = gnn.load_data(torch.device("cpu"))
    model = gnn.TransactionGNN("gine", data, settings)
    model.load_state_dict(torch.load(gnn.SCORES_DIR / f"gine_seed{SEED}.pt", map_location="cpu"))
    model.eval()

    seeds = torch.from_numpy(rows)
    logits = occlusion_logits(model, data, seeds, settings.fanouts)
    with torch.no_grad():
        plain = model(data, seeds, data.sampler.sample(seeds, settings.fanouts)).numpy()
    first_test = int(np.argmax((data.frame["split"] == "test").to_numpy()))
    del data, model
    gc.collect()

    base = logits[logits["past_row"] < 0].set_index("row")["logit"].reindex(rows).to_numpy()
    saved = np.load(gnn.SCORES_DIR / f"gine_seed{SEED}.npz")["test"][rows - first_test]
    out = rank_neighbours(logits)
    context = (
        pq.read_table(config.TRANSACTIONS_PARQUET, columns=CONTEXT_COLUMNS)
        .take(out["past_row"].to_numpy())
        .to_pandas()
    )
    out = pd.concat([out, context], axis=1)
    out.to_parquet(EXPLAIN_DIR / "gine_neighbours.parquet", index=False)
    return {
        "variants_scored": len(logits),
        "max_abs_diff_logit_no_removal": float(np.abs(base - plain).max()),
        "max_abs_diff_saved_test_score": float(np.abs(1 / (1 + np.exp(-base)) - saved).max()),
        "top1_laundering_share": float(out.loc[out["rank"] == 1, "is_laundering"].mean()),
        "top5_laundering_share": float(out["is_laundering"].mean()),
    }


PARTS = {"xgboost": explain_xgboost, "gine": explain_gine}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--parts", nargs="+", choices=list(PARTS), default=list(PARTS))
    rows = ring_rows()
    EXPLAIN_DIR.mkdir(parents=True, exist_ok=True)
    for part in parser.parse_args().parts:
        started = time.time()
        summary = PARTS[part](rows)
        summary["minutes"] = round((time.time() - started) / 60, 1)
        print(part, json.dumps(summary, indent=2), flush=True)
        gc.collect()


if __name__ == "__main__":
    main()
