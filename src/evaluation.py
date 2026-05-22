"""Evaluation metrics for fraud-risk screening models."""

from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_predictions(y_true, y_pred, y_score) -> Dict[str, float]:
    """Calculate classification and ranking metrics."""
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_score),
        "average_precision": average_precision_score(y_true, y_score),
        "top_10_percent_capture": top_k_capture_rate(y_true, y_score, k_fraction=0.10),
    }
    return {key: round(float(value), 4) for key, value in metrics.items()}


def top_k_capture_rate(y_true, y_score, k_fraction: float = 0.10) -> float:
    """Share of true risk cases captured in the top-k scored invoices."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    k = max(1, int(len(y_true) * k_fraction))
    top_indices = np.argsort(y_score)[::-1][:k]
    positives = y_true.sum()
    if positives == 0:
        return 0.0
    return float(y_true[top_indices].sum() / positives)
