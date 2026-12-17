import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from src import gnn  # noqa: E402
from src.sampler import RecentNeighborSampler  # noqa: E402

SETTINGS = gnn.Settings(
    hidden=16, batch_size=128, learning_rate=1e-2, max_epochs=25, patience=25, normal_per_laundering=5
)


@pytest.fixture(scope="module")
def data():
    """A transaction is laundering if its sender was paid by ACH (code 1) before.

    The transaction itself carries no signal, so only message passing over
    past transactions can find it.
    """
    rng = np.random.default_rng(0)
    n = 3000
    src, dst = rng.integers(0, 1500, n), rng.integers(0, 1500, n)
    categories = np.column_stack([np.zeros(n, int), np.zeros(n, int), rng.random(n) < 0.3])
    labels = np.zeros(n, int)
    paid_by_ach = set()
    for i in range(n):
        labels[i] = src[i] in paid_by_ach and src[i] != dst[i]
        if categories[i, 2] and src[i] != dst[i]:
            paid_by_ach.add(dst[i])
    split = np.repeat(["train", "val", "test"], [1800, 600, 600])
    return gnn.Data(
        frame=pd.DataFrame({"is_laundering": labels, "split": split, "pattern": None}),
        sampler=RecentNeighborSampler(*(torch.from_numpy(x) for x in (src, dst, np.arange(n)))),
        numeric=torch.zeros(n, 6),
        categories=torch.from_numpy(categories.astype(np.int64)),
        category_sizes=[1, 1, 2],
        graph_features=torch.zeros(n, 4),
        labels=torch.from_numpy(labels.astype(np.float32)),
    )


def val_score(kind, data):
    _, training = gnn.train_model(kind, data, SETTINGS, seed=0)
    return max(epoch["val_pr_auc"] for epoch in training["history"])


def test_gine_learns_from_past_transactions(data):
    assert val_score("gine", data) > 0.95


def test_sage_cannot_see_transaction_details(data):
    assert val_score("sage", data) < 0.9


def test_hybrid_runs_end_to_end(data, tmp_path, monkeypatch):
    monkeypatch.setattr(gnn, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(gnn, "SCORES_DIR", tmp_path / "scores")
    settings = gnn.Settings(hidden=8, max_epochs=1)
    gnn.run("gine_hybrid", data, settings, seed=0)
    assert (tmp_path / "results" / "gine_hybrid_seed0.json").exists()
    scores = np.load(tmp_path / "scores" / "gine_hybrid_seed0.npz")
    assert len(scores["val"]) == len(scores["test"]) == 600
