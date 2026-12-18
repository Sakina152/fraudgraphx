import pandas as pd

from src import rings


def frame(edges, scores, labels):
    return pd.DataFrame(
        {
            "src": [a for a, _ in edges],
            "dst": [b for _, b in edges],
            "score": scores,
            "is_laundering": labels,
            "timestamp": pd.Timestamp("2022-09-09"),
        }
    )


FLAGGED = frame(
    # A cycle 1-2-3, a chain 4-5-6-7, a lone pair 8-9 and a self-transfer.
    [(1, 2), (2, 3), (3, 1), (4, 5), (5, 6), (6, 7), (8, 9), (10, 10)],
    [0.5, 0.5, 0.5, 0.9, 0.9, 0.9, 0.99, 0.9],
    [1, 1, 1, 1, 0, 0, 1, 0],
)


def test_find_rings_groups_connected_accounts_and_ranks_by_score():
    out = rings.find_rings(FLAGGED, min_accounts=3)
    assert out["ring"].tolist() == [1, 1, 1, 0, 0, 0, -1, -1]


def test_summary_and_evaluation():
    out = rings.find_rings(FLAGGED, min_accounts=3)
    summary = rings.summarise_rings(out)
    assert summary["accounts"].tolist() == [4, 3]
    assert summary["laundering_share"].round(2).tolist() == [0.33, 1.0]

    everything = FLAGGED.assign(attempt_id=[0, 0, 0, 1, -1, -1, 2, -1])
    result = rings.evaluate_rings(everything, out)
    assert result["rings"] == 2
    assert result["rings_mostly_laundering"] == 0.5
    assert result["ring_transaction_precision"] == 4 / 6
    assert result["outside_ring_precision"] == 0.5
    # Only attempt 0 has two or more transactions, and all of it is in a ring.
    assert result["attempts"] == 1
    assert result["attempts_half_covered"] == 1.0


def test_no_flagged_transactions():
    empty = rings.find_rings(FLAGGED.iloc[:0], min_accounts=3)
    assert empty.empty
