import numpy as np
import pandas as pd
import pytest

from src import evaluate

Y = np.array([0, 0, 1, 0, 1, 1])
SCORES = np.array([0.1, 0.2, 0.3, 0.4, 0.8, 0.9])


def test_threshold_maximises_f1():
    # 0.3 gives F1 = 6/7; 0.8 gives 4/5.
    assert evaluate.best_f1_threshold(Y, SCORES) == pytest.approx(0.3)


def test_evaluate_counts():
    result = evaluate.evaluate(Y, SCORES, threshold=0.35)
    assert result["precision"] == pytest.approx(2 / 3)
    assert result["recall"] == pytest.approx(2 / 3)
    assert result["f1"] == pytest.approx(2 / 3)


def test_evaluate_handles_nothing_flagged():
    assert evaluate.evaluate(Y, SCORES, threshold=2.0)["f1"] == 0


def test_recall_by_pattern():
    patterns = pd.Series([None, None, "CYCLE", None, "CYCLE", None])
    result = evaluate.recall_by_pattern(Y, patterns, SCORES, threshold=0.5)
    assert result == {"CYCLE": 0.5, "NONE": 1.0}
