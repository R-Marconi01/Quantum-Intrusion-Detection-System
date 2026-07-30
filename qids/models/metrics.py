"""Metriche di classificazione binaria usate in tutte le tabelle del paper."""

import numpy as np

__all__ = ["binary_metrics"]


def binary_metrics(y_true, y_pred) -> dict:
    """Recall, precision, F1 e accuracy in percentuale (classe positiva = attacco)."""
    y_true = np.asarray(y_true).astype(bool)
    y_pred = np.asarray(y_pred).astype(bool)
    tp = np.sum(y_true & y_pred)
    fp = np.sum(~y_true & y_pred)
    fn = np.sum(y_true & ~y_pred)
    tn = np.sum(~y_true & ~y_pred)
    recall = tp / (tp + fn) if tp + fn else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / len(y_true)
    return {
        "recall": 100.0 * recall,
        "precision": 100.0 * precision,
        "f1": 100.0 * f1,
        "accuracy": 100.0 * accuracy,
    }
