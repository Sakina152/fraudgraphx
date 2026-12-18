import numpy as np
import pandas as pd
import pytest

from src import explain


def test_top_k_contributions_ranks_by_absolute_value():
    contributions = np.array([[0.1, -0.5, 0.3], [2.0, 0.0, -1.0]])
    out = explain.top_k_contributions(contributions, ["a", "b", "c"], np.array([7, 9]), k=2)
    assert out["row"].tolist() == [7, 7, 9, 9]
    assert out["rank"].tolist() == [1, 2, 1, 2]
    assert out["feature"].tolist() == ["b", "c", "a", "c"]
    assert out["contribution"].tolist() == [-0.5, 0.3, 2.0, -1.0]


def test_rank_neighbours_uses_logit_drop_and_keeps_one_row_per_past_transaction():
    logits = pd.DataFrame(
        {
            "row": [5, 5, 5, 5, 5],
            "past_row": [-1, 10, 11, 10, 12],
            "logit": [2.0, 1.0, 2.5, 0.5, 1.5],
        }
    )
    out = explain.rank_neighbours(logits, k=5)
    assert out["past_row"].tolist() == [10, 12, 11]
    assert out["importance"].tolist() == [1.5, 0.5, -0.5]
    assert out["rank"].tolist() == [1, 2, 3]


torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from src import gnn  # noqa: E402
from src.sampler import RecentNeighborSampler, Subgraph  # noqa: E402


def tiny_tree(n_slots: int = 1) -> Subgraph:
    """One seed (nodes 0 and 1) per slot, copied n_slots times.

    Per copy: first-hop edges a: 2->0 and b: 3->1, second-hop c: 4->2 and
    d: 5->3, e: 6->2. Edge ids are 100 + letter position.
    """
    child, parent, ids = [], [], []
    n = n_slots
    for s in range(n):
        base = 2 * n + 5 * s
        x, y = base, base + 1
        edges = [(x, s, 100), (y, n + s, 101), (base + 2, x, 102), (base + 3, y, 103), (base + 4, x, 104)]
        # First-hop edges of all slots come before deeper ones, like the sampler.
        for c, p, i in edges:
            child.append(c), parent.append(p), ids.append(i)
    edge_index = torch.tensor([child, parent])
    order = torch.argsort((edge_index[1] >= 2 * n).long(), stable=True)
    zeros = torch.zeros(len(ids), dtype=torch.long)
    return Subgraph(
        edge_index=edge_index[:, order],
        edge_id=torch.tensor(ids)[order],
        edge_incoming=zeros,
        edge_age=zeros,
        node_role=torch.zeros(7 * n, dtype=torch.long),
    )


def test_first_hop_ancestor_follows_the_tree_up():
    sub = tiny_tree()
    top = explain.first_hop_ancestor(sub.edge_index, 2)
    assert sub.edge_id[top].tolist() == [100, 101, 100, 101, 100]


def test_occlude_removes_one_subtree_per_copy():
    sub = tiny_tree(n_slots=3)
    reduced, removed = explain.occlude(sub, 3, torch.tensor([0, 1, 2]))
    assert removed.tolist() == [-1, 100, 101]
    slot = explain.first_hop_ancestor(reduced.edge_index, 6)
    slot = reduced.edge_index[1, slot] % 3
    kept = {s: sorted(reduced.edge_id[slot == s].tolist()) for s in range(3)}
    assert kept == {0: [100, 101, 102, 103, 104], 1: [101, 103], 2: [100, 102, 104]}


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    n = 400
    src, dst = rng.integers(0, 60, n), rng.integers(0, 60, n)
    categories = np.column_stack([np.zeros(n, int), np.zeros(n, int), rng.random(n) < 0.3])
    return gnn.Data(
        frame=pd.DataFrame({"is_laundering": 0, "split": "test", "pattern": None}, index=range(n)),
        sampler=RecentNeighborSampler(*(torch.from_numpy(x) for x in (src, dst, np.arange(n)))),
        numeric=torch.from_numpy(rng.normal(size=(n, 6)).astype(np.float32)),
        categories=torch.from_numpy(categories.astype(np.int64)),
        category_sizes=[1, 1, 2],
        graph_features=torch.zeros(n, 4),
        labels=torch.zeros(n),
    )


def test_occlusion_with_a_tiny_model(data):
    torch.manual_seed(0)
    settings = gnn.Settings(hidden=8, fanouts=(3, 2))
    model = gnn.TransactionGNN("gine", data, settings).eval()
    seeds = torch.tensor([300, 350, 399])
    logits = explain.occlusion_logits(model, data, seeds, settings.fanouts, chunk=2)

    with torch.no_grad():
        plain = model(data, seeds, data.sampler.sample(seeds, settings.fanouts))
    base = logits[logits["past_row"] < 0]
    assert base["row"].tolist() == seeds.tolist()
    assert np.allclose(base["logit"], plain.numpy(), atol=1e-5)

    # Recompute one occlusion by hand: drop the first first-hop edge of seed 300.
    sub = data.sampler.sample(seeds[:1], settings.fanouts)
    top = explain.first_hop_ancestor(sub.edge_index, 2)
    keep = top != 0
    reduced = Subgraph(
        sub.edge_index[:, keep], sub.edge_id[keep], sub.edge_incoming[keep],
        sub.edge_age[keep], sub.node_role,
    )
    with torch.no_grad():
        expected = model(data, seeds[:1], reduced).item()
    first = logits[(logits["row"] == 300) & (logits["past_row"] >= 0)].iloc[0]
    assert first["past_row"] == sub.edge_id[0].item()
    assert first["logit"] == pytest.approx(expected, abs=1e-5)
    # Every first-hop edge of every seed was occluded once.
    n_first = sum(
        int((data.sampler.sample(s[None], settings.fanouts).edge_index[1] < 2).sum()) for s in seeds
    )
    assert len(logits) == len(seeds) + n_first
