import pytest

torch = pytest.importorskip("torch")

from src.sampler import RecentNeighborSampler  # noqa: E402


@pytest.fixture
def graph():
    generator = torch.Generator().manual_seed(0)
    n = 300
    src = torch.randint(0, 10, (n,), generator=generator)
    dst = torch.randint(0, 10, (n,), generator=generator)
    minute = torch.randint(0, 60, (n,), generator=generator).sort().values
    return src, dst, minute


def recent(owner, src, dst, minute, account, before, k):
    """Slow reference: times of the k latest transactions before a minute."""
    times = [
        minute[e]
        for e in range(len(src))
        if src[e] != dst[e] and owner[e] == account and minute[e] < before
    ]
    return sorted(times, reverse=True)[:k]


def test_matches_brute_force(graph):
    src, dst, minute = graph
    fanouts = (4, 3)
    sampler = RecentNeighborSampler(src, dst, minute)
    # Plain numbers: indexing tensors one element at a time is slow.
    src, dst, minute = src.tolist(), dst.tolist(), minute.tolist()
    for seed in range(0, len(src), 7):
        sub = sampler.sample(torch.tensor([seed]), fanouts)
        child, parent = sub.edge_index

        # Rebuild each node's account by walking down from the two roots.
        account = {0: src[seed], 1: dst[seed]}
        depth = {0: 0, 1: 0}
        sampled = {}
        edges = (child, parent, sub.edge_id, sub.edge_incoming)
        for c, p, e, inc in zip(*(x.tolist() for x in edges)):
            owner, other = (dst, src) if inc else (src, dst)
            assert owner[e] == account[p]
            account[c], depth[c] = other[e], depth[p] + 1
            sampled.setdefault((p, inc), []).append(minute[e])
        assert len(account) == len(sub.node_role)

        for node, acc in account.items():
            for inc, owner in ((0, src), (1, dst)):
                got = sorted(sampled.get((node, inc), []), reverse=True)
                if depth[node] == len(fanouts):
                    assert got == []
                else:
                    k = fanouts[depth[node]]
                    assert got == recent(owner, src, dst, minute, acc, minute[seed], k)
            role = (acc == src[seed]) + 2 * (acc == dst[seed])
            assert sub.node_role[node] == role


def test_never_samples_the_present_or_future(graph):
    sampler = RecentNeighborSampler(*graph)
    sub = sampler.sample(torch.arange(len(graph[0])), (5, 5))
    assert len(sub.edge_id) > 0
    assert (sub.edge_age > 0).all()


def test_batching_does_not_mix_seeds(graph):
    sampler = RecentNeighborSampler(*graph)
    seeds = torch.tensor([150, 220, 299])
    together = sampler.sample(seeds, (4, 3))
    alone = [sampler.sample(seeds[i : i + 1], (4, 3)) for i in range(3)]
    assert len(together.edge_id) == sum(len(s.edge_id) for s in alone)
    assert sorted(together.edge_id.tolist()) == sorted(
        e for s in alone for e in s.edge_id.tolist()
    )


def test_seed_without_history():
    sampler = RecentNeighborSampler(*(torch.tensor(x) for x in ([0], [1], [0])))
    sub = sampler.sample(torch.tensor([0]), (4, 3))
    assert sub.edge_index.shape == (2, 0)
    assert sub.node_role.tolist() == [1, 2]
