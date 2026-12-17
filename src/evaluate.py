"""Metrics shared by every model, so results are directly comparable."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve


def best_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Threshold with the highest F1. Choose it on validation data only."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])


def evaluate(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float]:
    flagged = scores >= threshold
    hits = int((flagged & (y_true == 1)).sum())
    precision = hits / max(int(flagged.sum()), 1)
    recall = hits / int(y_true.sum())
    return {
        "pr_auc": float(average_precision_score(y_true, scores)),
        "f1": 2 * precision * recall / max(precision + recall, 1e-12),
        "precision": precision,
        "recall": recall,
    }


def recall_by_pattern(
    y_true: np.ndarray, patterns: pd.Series, scores: np.ndarray, threshold: float
) -> dict[str, float]:
    """Recall within each laundering pattern; 'NONE' is unlabelled laundering."""
    laundering = y_true == 1
    caught = pd.Series(scores[laundering] >= threshold)
    names = patterns[laundering].fillna("NONE").to_numpy()
    return caught.groupby(names).mean().to_dict()
