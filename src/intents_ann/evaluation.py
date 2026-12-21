"""Metrics with uncertainty estimates."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def metrics(y_true, y_pred) -> dict[str, float]:
    """Accuracy and macro-F1 (macro, because classes are many and small)."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


def bootstrap_ci(
    y_true, y_pred, n_boot: int = 1000, alpha: float = 0.05, seed: int = 42
) -> dict[str, tuple[float, float]]:
    """Percentile bootstrap CI for accuracy and macro-F1 over test questions."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    acc, f1 = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        m = metrics(y_true[idx], y_pred[idx])
        acc.append(m["accuracy"])
        f1.append(m["macro_f1"])
    q = [100 * alpha / 2, 100 * (1 - alpha / 2)]
    return {"accuracy": tuple(np.percentile(acc, q)), "macro_f1": tuple(np.percentile(f1, q))}


def coverage_curve(confidence: np.ndarray, correct: np.ndarray, thresholds) -> list[dict]:
    """Accuracy on answered questions vs share answered, for each threshold."""
    rows = []
    for t in thresholds:
        answered = confidence >= t
        rows.append(
            {
                "threshold": float(t),
                "coverage": float(answered.mean()),
                "accuracy_answered": float(correct[answered].mean()) if answered.any() else float("nan"),
            }
        )
    return rows
