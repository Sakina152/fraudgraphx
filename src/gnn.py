"""Train GNNs that classify transactions from the recent past around them.

Models:
  sage         GraphSAGE. Sees which accounts are connected, but not the
               details of past transactions.
  gine         GINe. Also sees each past transaction (amount, format, age, ...).
  gine_hybrid  GINe plus the hand-made graph features used by XGBoost.

Each run writes its metrics to results/gnn/ and its scores to outputs/gnn/.
Finished runs are skipped, so an interrupted session can simply be restarted.

Usage: python -m src.gnn --models sage gine gine_hybrid --seeds 0 1 2
"""

import argparse
import copy
import json
import time
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch import Tensor, nn
from torch_geometric.nn import GINEConv, SAGEConv

from src import config
from src.evaluate import summarise
from src.features import CATEGORICAL, LABEL_COLUMNS, TRANSACTION_FEATURES
from src.sampler import RecentNeighborSampler, Subgraph

MODELS = ("sage", "gine", "gine_hybrid")
RESULTS_DIR = config.RESULTS_DIR / "gnn"
SCORES_DIR = config.OUTPUT_DIR / "gnn"


@dataclass
class Settings:
    hidden: int = 64
    dropout: float = 0.1
    fanouts: tuple[int, ...] = (12, 6)
    batch_size: int = 1024
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    max_epochs: int = 50
    patience: int = 8
    normal_per_laundering: int = 50
    val_normal_rows: int = 200_000


@dataclass
class Data:
    frame: pd.DataFrame  # labels, split and pattern, in time order
    sampler: RecentNeighborSampler
    numeric: Tensor  # details of every transaction
    categories: Tensor
    category_sizes: list[int]
    graph_features: Tensor
    labels: Tensor


def standardise(values: np.ndarray, train: np.ndarray) -> np.ndarray:
    """Scale columns using training rows only. Clipped, as hub accounts are extreme."""
    mean, std = values[train].mean(axis=0), values[train].std(axis=0)
    return np.clip((values - mean) / np.maximum(std, 1e-6), -10, 10)


def load_data(device: torch.device) -> Data:
    df = pd.read_parquet(config.FEATURES_PARQUET)
    train = (df["split"] == "train").to_numpy()
    start = df["timestamp"].iloc[0]
    minute = ((df["timestamp"] - start).dt.total_seconds() // 60).to_numpy(np.int64)

    hour_angle = df["hour"].to_numpy() * (2 * np.pi / 24)
    flags = ["same_bank", "self_transfer", "currency_exchange"]
    numeric = np.column_stack(
        [df["log_amount_usd"], np.sin(hour_angle), np.cos(hour_angle), df[flags]]
    ).astype(np.float32)
    categories = np.column_stack([df[c].cat.codes for c in CATEGORICAL]).astype(np.int64)

    # Gaps are NaN when there is no earlier transaction, so flag and fill them.
    columns = [c for c in df if c not in LABEL_COLUMNS and c not in TRANSACTION_FEATURES]
    graph = df[columns].to_numpy(np.float32)
    raw = [not c.endswith("h") or "_log_" not in c for c in columns]
    graph[:, raw] = np.log1p(graph[:, raw])
    gaps = [i for i, c in enumerate(columns) if "minutes_since" in c]
    missing = np.isnan(graph[:, gaps]).astype(np.float32)
    graph = np.concatenate([np.nan_to_num(graph), missing], axis=1)

    def tensor(array):
        return torch.from_numpy(array).to(device)

    return Data(
        frame=df[["is_laundering", "split", "pattern"]],
        sampler=RecentNeighborSampler(
            tensor(df["src"].to_numpy(np.int64)),
            tensor(df["dst"].to_numpy(np.int64)),
            tensor(minute),
        ),
        numeric=tensor(standardise(numeric, train)),
        categories=tensor(categories),
        category_sizes=[df[c].cat.categories.size for c in CATEGORICAL],
        graph_features=tensor(standardise(graph, train)),
        labels=tensor(df["is_laundering"].to_numpy(np.float32)),
    )


class TransactionEncoder(nn.Module):
    def __init__(self, n_numeric: int, category_sizes: list[int], hidden: int):
        super().__init__()
        self.embeddings = nn.ModuleList(nn.Embedding(size, 8) for size in category_sizes)
        self.linear = nn.Linear(n_numeric + 8 * len(category_sizes), hidden)

    def forward(self, numeric: Tensor, categories: Tensor) -> Tensor:
        embedded = [e(categories[:, i]) for i, e in enumerate(self.embeddings)]
        return self.linear(torch.cat([numeric, *embedded], dim=1))


class TransactionGNN(nn.Module):
    def __init__(self, kind: str, data: Data, settings: Settings):
        super().__init__()
        hidden = settings.hidden
        n_numeric = data.numeric.shape[1]
        self.uses_edges = kind != "sage"
        self.uses_graph_features = kind == "gine_hybrid"

        self.role = nn.Embedding(4, hidden)
        self.seed_encoder = TransactionEncoder(n_numeric, data.category_sizes, hidden)
        if self.uses_edges:
            # Two extra inputs: direction and age of the past transaction.
            self.edge_encoder = TransactionEncoder(n_numeric + 2, data.category_sizes, hidden)

        self.convs, self.norms = nn.ModuleList(), nn.ModuleList()
        for _ in settings.fanouts:
            if self.uses_edges:
                mlp = nn.Sequential(
                    nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden)
                )
                self.convs.append(GINEConv(mlp, train_eps=True))
            else:
                self.convs.append(SAGEConv(hidden, hidden))
            self.norms.append(nn.LayerNorm(hidden))

        n_inputs = 3 * hidden
        if self.uses_graph_features:
            self.feature_encoder = nn.Linear(data.graph_features.shape[1], hidden)
            n_inputs += hidden
        self.classifier = nn.Sequential(
            nn.Linear(n_inputs, hidden),
            nn.ReLU(),
            nn.Dropout(settings.dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, data: Data, seeds: Tensor, sub: Subgraph) -> Tensor:
        x = self.role(sub.node_role)
        inputs = [x, sub.edge_index]
        if self.uses_edges:
            age = torch.log1p(sub.edge_age.float()) / 10
            extra = torch.stack([sub.edge_incoming.float(), age], dim=1)
            numeric = torch.cat([data.numeric[sub.edge_id], extra], dim=1)
            inputs.append(self.edge_encoder(numeric, data.categories[sub.edge_id]))
        for conv, norm in zip(self.convs, self.norms):
            x = norm(x + conv(x, *inputs[1:]).relu())

        n = len(seeds)
        parts = [
            x[:n],
            x[n : 2 * n],
            self.seed_encoder(data.numeric[seeds], data.categories[seeds]),
        ]
        if self.uses_graph_features:
            parts.append(self.feature_encoder(data.graph_features[seeds]))
        return self.classifier(torch.cat(parts, dim=1)).squeeze(1)


@torch.no_grad()
def predict(model: TransactionGNN, data: Data, rows: Tensor, settings: Settings) -> np.ndarray:
    model.eval()
    scores = [
        model(data, seeds, data.sampler.sample(seeds, settings.fanouts))
        for seeds in rows.split(2 * settings.batch_size)
    ]
    return torch.cat(scores).sigmoid().cpu().numpy()


def train_model(
    kind: str, data: Data, settings: Settings, seed: int
) -> tuple[TransactionGNN, dict]:
    torch.manual_seed(seed)
    device = data.labels.device
    split = data.frame["split"].to_numpy()
    laundering = data.frame["is_laundering"].to_numpy() == 1

    def rows(mask):
        return torch.from_numpy(np.flatnonzero(mask)).to(device)

    train_laundering = rows((split == "train") & laundering)
    train_normal = rows((split == "train") & ~laundering)
    n_normal = min(len(train_normal), settings.normal_per_laundering * len(train_laundering))

    # Early stopping uses all validation laundering and a fixed sample of normal
    # rows. Weights make the sampled PR-AUC estimate the full one.
    val_normal = np.flatnonzero((split == "val") & ~laundering)
    size = min(len(val_normal), settings.val_normal_rows)
    sample = np.random.default_rng(config.SEED).choice(val_normal, size, replace=False)
    val_rows = np.concatenate([np.flatnonzero((split == "val") & laundering), sample])
    val_labels = laundering[val_rows]
    val_weights = np.where(val_labels, 1.0, len(val_normal) / size)
    val_rows = torch.from_numpy(val_rows).to(device)

    model = TransactionGNN(kind, data, settings).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay
    )
    loss_fn = nn.BCEWithLogitsLoss()
    best, best_epoch, best_state, history = -1.0, 0, None, []
    for epoch in range(1, settings.max_epochs + 1):
        started = time.time()
        model.train()
        # A fresh sample of normal transactions every epoch.
        normal = train_normal[torch.randint(len(train_normal), (n_normal,), device=device)]
        seeds = torch.cat([train_laundering, normal])
        seeds = seeds[torch.randperm(len(seeds), device=device)]
        total = 0.0
        for batch in seeds.split(settings.batch_size):
            logits = model(data, batch, data.sampler.sample(batch, settings.fanouts))
            loss = loss_fn(logits, data.labels[batch])
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * len(batch)

        score = average_precision_score(
            val_labels, predict(model, data, val_rows, settings), sample_weight=val_weights
        )
        history.append({"loss": total / len(seeds), "val_pr_auc": float(score)})
        print(
            f"  epoch {epoch:2}  loss {total / len(seeds):.4f}  "
            f"val PR-AUC {score:.4f}  {time.time() - started:.0f}s",
            flush=True,
        )
        if score > best:
            best, best_epoch = score, epoch
            best_state = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= settings.patience:
            break
    model.load_state_dict(best_state)
    return model, {"best_epoch": best_epoch, "history": history}


def run(kind: str, data: Data, settings: Settings, seed: int) -> None:
    name = f"{kind}_seed{seed}"
    result_path = RESULTS_DIR / f"{name}.json"
    if result_path.exists():
        print(f"{name}: already done")
        return

    print(name, flush=True)
    started = time.time()
    model, training = train_model(kind, data, settings, seed)
    frames, scores = {}, {}
    for split in ("val", "test"):
        mask = (data.frame["split"] == split).to_numpy()
        frames[split] = data.frame[mask]
        rows = torch.from_numpy(np.flatnonzero(mask)).to(data.labels.device)
        scores[split] = predict(model, data, rows, settings)
    result = {
        "model": kind,
        "seed": seed,
        "settings": asdict(settings),
        **summarise(frames["val"], frames["test"], scores["val"], scores["test"]),
        **training,
        "minutes": (time.time() - started) / 60,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    SCORES_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(SCORES_DIR / f"{name}.npz", **scores)
    torch.save(model.state_dict(), SCORES_DIR / f"{name}.pt")
    # Written last: its presence marks the run as finished.
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"{name}: validation {result['val']}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    data = load_data(device)
    for seed in args.seeds:
        for kind in args.models:
            run(kind, data, Settings(), seed)


if __name__ == "__main__":
    main()
