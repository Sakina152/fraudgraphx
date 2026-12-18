import json

from src import config, report


def test_tables_average_seeds(tmp_path, monkeypatch):
    baselines = tmp_path / "baselines.json"
    run = {
        "test": {"pr_auc": 0.2, "f1": 0.3, "precision": 0.4, "recall": 0.5},
        "test_recall_by_pattern": {"CYCLE": 0.5, "NONE": 0.1},
    }
    other = {**run, "test": {**run["test"], "pr_auc": 0.4}}
    baselines.write_text(json.dumps({"xgboost": {"runs": [run, other]}}))
    monkeypatch.setattr(config, "BASELINE_RESULTS", baselines)
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)

    text = report.tables(report.load_runs())
    assert "| XGBoost | 2 | 0.300 ± 0.141 | 0.300 ± 0.000 |" in text
    assert "| Model | Cycle | None |" in text
    assert "| XGBoost | 0.50 | 0.10 |" in text
