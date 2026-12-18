import json
from pathlib import Path

import pandas as pd
import pytest

from app import export

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")
NAMES = {"xgboost_graph": "XGBoost + graph features", "ensemble": "Blend"}


def make_run(model, seed, pr_auc):
    metrics = {"pr_auc": pr_auc, "f1": 0.4, "precision": 0.5, "recall": 0.3}
    return {"model": model, "seed": seed, "val": metrics, "test": metrics,
            "test_recall_by_pattern": {"CYCLE": 0.5, "NONE": 0.0}}


def make_transactions():
    ts = pd.Timestamp("2022-09-08 10:00")
    rows = [  # ring, src, dst
        (0, 1, 2), (0, 2, 3), (0, 3, 1), (0, 1, 2), (1, 4, 5), (1, 5, 6),
    ]
    df = pd.DataFrame(
        {
            "ring": [r[0] for r in rows], "score": [0.999, 0.998, 0.997, 0.996, 0.99, 0.98],
            "src": [r[1] for r in rows], "dst": [r[2] for r in rows],
            "timestamp": [ts + pd.Timedelta(minutes=10 * i) for i in range(len(rows))],
            "from_bank": [f"B{r[1]}" for r in rows], "from_account": [f"A{r[1]}" for r in rows],
            "to_bank": [f"B{r[2]}" for r in rows], "to_account": [f"A{r[2]}" for r in rows],
            "amount_paid": [100.0, 200.0, 300.0, 50.0, 10.0, 20.0],
            "payment_currency": "US Dollar", "payment_format": ["ACH"] * 4 + ["Wire"] * 2,
            "is_laundering": [1, 1, 1, 0, 1, 0], "attempt_id": [7, 7, 7, -1, 9, -1],
            "amount_received": 1.0,
        },
        index=pd.Index([100, 101, 102, 103, 200, 201], name="row"),
    )
    return df


def test_runs_table_flattens_metrics():
    table = export.runs_table([make_run("ensemble", 0, 0.5), make_run("ensemble", 1, 0.4)])
    assert list(table["seed"]) == [0, 1]
    assert table["test_pr_auc"].tolist() == [0.5, 0.4]
    assert {"val_f1", "recall_CYCLE", "recall_NONE"} <= set(table.columns)


def test_ring_results_table(tmp_path):
    for seed in (0, 1):
        (tmp_path / f"m_seed{seed}.json").write_text(json.dumps({"model": "m", "seed": seed}))
    table = export.ring_results_table(list(tmp_path.glob("*.json")))
    assert table["seed"].tolist() == [0, 1]


def test_add_pattern_and_ring_transactions():
    patterns = pd.DataFrame({"attempt_id": [7, 7, 9], "pattern": ["CYCLE", "CYCLE", "FAN-OUT"]})
    out = export.ring_transactions(export.add_pattern(make_transactions(), patterns))
    assert "amount_received" not in out
    assert out["row"].tolist() == [100, 101, 102, 103, 200, 201]
    assert out["pattern"].tolist()[:3] == ["CYCLE"] * 3
    assert pd.isna(out["pattern"].iloc[3]) and pd.isna(out["pattern"].iloc[5])
    assert out["pattern"].iloc[4] == "FAN-OUT"


def test_keep_rows():
    df = pd.DataFrame({"row": [1, 2, 3], "x": [0, 0, 0]})
    assert export.keep_rows(df, pd.Series([3, 1]))["row"].tolist() == [1, 3]


def write_bundle(folder: Path, explanations: bool) -> None:
    runs = [make_run(m, s, 0.4 + 0.01 * s) for m in NAMES for s in (0, 1)]
    export.runs_table(runs).to_csv(folder / "runs.csv", index=False)
    ring_results = [{"model": m, "seed": s, "flagged_transactions": 10, "rings": 2,
                     "ring_transaction_precision": 0.9, "outside_ring_precision": 0.1,
                     "top_20_rings_mostly_laundering": 1.0, "largest_ring_accounts": 3,
                     "attempts_half_covered": 0.5} for m in NAMES for s in (0, 1)]
    pd.DataFrame(ring_results).to_csv(folder / "ring_results.csv", index=False)
    tx = export.add_pattern(make_transactions(),
                            pd.DataFrame({"attempt_id": [7, 9], "pattern": ["CYCLE", "STACK"]}))
    tx = export.ring_transactions(tx)
    tx.to_parquet(folder / "ring_transactions.parquet", index=False)
    rings = tx.groupby("ring").agg(
        transactions=("score", "size"), total_score=("score", "sum"),
        mean_score=("score", "mean"), start=("timestamp", "min"), end=("timestamp", "max"),
        laundering_share=("is_laundering", "mean"))
    rings.insert(0, "accounts", [3, 3])
    rings.to_csv(folder / "rings.csv")
    meta = {"names": NAMES, "best_model": "ensemble", "best_seed": 0,
            "ensemble_members": ["xgboost_graph", "gine"], "ensemble_weight": 0.8,
            "test_transactions": 1000, "test_laundering": 1}
    (folder / "meta.json").write_text(json.dumps(meta))
    if explanations:
        pd.DataFrame({"row": [100, 100], "rank": [1, 2], "feature": ["f1", "f2"],
                      "value": [1.5, 0.0], "contribution": [0.8, -0.2]}).to_parquet(
            folder / "explain_features.parquet", index=False)
        pd.DataFrame({"row": [100], "rank": [1], "past_row": [50], "importance": [0.7],
                      "timestamp": [pd.Timestamp("2022-09-08 09:00")], "src": [9],
                      "dst": [1], "amount_paid": [5.0], "payment_currency": ["US Dollar"],
                      "payment_format": ["ACH"], "is_laundering": [0]}).to_parquet(
            folder / "explain_neighbours.parquet", index=False)


def run_app(monkeypatch, folder):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("FRAUDGRAPHX_APP_DATA", str(folder))
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    return at


@pytest.mark.parametrize("explanations", [False, True])
def test_app_renders(tmp_path, monkeypatch, explanations):
    write_bundle(tmp_path, explanations)
    at = run_app(monkeypatch, tmp_path)
    assert [t.label for t in at.tabs] == ["Overview", "Rings", "Explain a transaction"]
    at.selectbox(key="ring").set_value(1).run()
    assert not at.exception, at.exception
    if not explanations:
        assert any("not generated yet" in i.value for i in at.info)


def test_app_renders_real_bundle(monkeypatch):
    if not (export.APP_DATA / "meta.json").exists():
        pytest.skip("run python -m app.export first")
    at = run_app(monkeypatch, export.APP_DATA)
    rings = at.selectbox(key="ring")
    rings.set_value(rings.options and int(rings.options[-1].removeprefix("Ring "))).run()
    assert not at.exception, at.exception
