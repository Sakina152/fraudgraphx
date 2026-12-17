"""Sample the recent past around each transaction as a small graph.

For a transaction at time t, only transactions strictly before t are sampled,
which is the same rule the hand-made graph features follow. The lookups are
vectorised in torch, so sampling runs on the GPU together with the model.
"""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class Subgraph:
    """Trees rooted at the seed accounts. Messages flow from child to parent.

    Nodes 0..n_seeds-1 are the sending accounts and the next n_seeds are the
    receiving accounts.
    """

    edge_index: Tensor  # [2, edges], child -> parent
    edge_id: Tensor  # which past transaction each edge is
    edge_incoming: Tensor  # 1 if that transaction paid the parent account
    edge_age: Tensor  # minutes between that transaction and the seed
    node_role: Tensor  # 0 other, 1 seed sender, 2 seed receiver, 3 both


class RecentNeighborSampler:
    def __init__(self, src: Tensor, dst: Tensor, minute: Tensor):
        self.src, self.dst, self.minute = src, dst, minute
        self._span = int(minute.max()) + 2
        # Self-transfers say nothing about relationships between accounts.
        edge_ids = torch.nonzero(src != dst).flatten()
        self._out = self._index(src, dst, edge_ids)
        self._in = self._index(dst, src, edge_ids)

    def _index(self, owner: Tensor, other: Tensor, edge_ids: Tensor):
        keys = owner[edge_ids] * self._span + self.minute[edge_ids]
        keys, order = torch.sort(keys, stable=True)
        edge_ids = edge_ids[order]
        return keys, other[edge_ids], edge_ids

    def _recent(self, index, nodes: Tensor, before: Tensor, k: int):
        """The k latest transactions of each node before the given minute."""
        keys, other, edge_ids = index
        base = nodes * self._span
        start = torch.searchsorted(keys, base)
        end = torch.searchsorted(keys, base + before)  # left side: strictly earlier
        position = end[:, None] - 1 - torch.arange(k, device=nodes.device)
        valid = position >= start[:, None]
        row = torch.arange(len(nodes), device=nodes.device)[:, None].expand(-1, k)[valid]
        position = position[valid]
        return row, other[position], edge_ids[position]

    def sample(self, seeds: Tensor, fanouts: tuple[int, ...]) -> Subgraph:
        """`fanouts` is the number of neighbours per hop, for each direction."""
        n = len(seeds)
        accounts = torch.cat([self.src[seeds], self.dst[seeds]])
        seed_of = torch.arange(n, device=seeds.device).repeat(2)
        node_ids = torch.arange(2 * n, device=seeds.device)

        all_accounts, all_seed_of = [accounts], [seed_of]
        children, parents, edge_ids, incoming = [], [], [], []
        n_nodes = 2 * n
        for k in fanouts:
            before = self.minute[seeds[seed_of]]
            level_accounts, level_seed_of = [], []
            for flag, index in enumerate((self._out, self._in)):
                row, neighbor, edge_id = self._recent(index, accounts, before, k)
                level_accounts.append(neighbor)
                level_seed_of.append(seed_of[row])
                parents.append(node_ids[row])
                edge_ids.append(edge_id)
                incoming.append(torch.full_like(edge_id, flag))
            accounts, seed_of = torch.cat(level_accounts), torch.cat(level_seed_of)
            node_ids = torch.arange(n_nodes, n_nodes + len(accounts), device=seeds.device)
            n_nodes += len(accounts)
            children.append(node_ids)
            all_accounts.append(accounts)
            all_seed_of.append(seed_of)

        edge_index = torch.stack([torch.cat(children), torch.cat(parents)])
        edge_id = torch.cat(edge_ids)
        node_seed = seeds[torch.cat(all_seed_of)]
        account = torch.cat(all_accounts)
        seed_minute = self.minute[node_seed[edge_index[0]]]
        return Subgraph(
            edge_index=edge_index,
            edge_id=edge_id,
            edge_incoming=torch.cat(incoming),
            edge_age=seed_minute - self.minute[edge_id],
            node_role=(account == self.src[node_seed]).long()
            + 2 * (account == self.dst[node_seed]).long(),
        )
