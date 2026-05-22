"""Visualization helpers for experiment outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay


def save_metric_comparison(metrics_df: pd.DataFrame, output_path: str | Path) -> None:
    """Save a bar chart comparing model metrics."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plot_df = metrics_df.set_index("model")[["precision", "recall", "f1", "roc_auc", "average_precision", "top_10_percent_capture"]]
    ax = plot_df.plot(kind="bar", figsize=(10, 5))
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Baseline vs Improved Model Metrics")
    ax.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def save_roc_pr_curves(y_true, model_scores: dict[str, object], output_dir: str | Path) -> None:
    """Save ROC and precision-recall curves."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 5))
    for name, scores in model_scores.items():
        RocCurveDisplay.from_predictions(y_true, scores, name=name, ax=ax)
    ax.set_title("ROC Curve")
    plt.tight_layout()
    plt.savefig(output_dir / "roc_curve.png", dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(6, 5))
    for name, scores in model_scores.items():
        PrecisionRecallDisplay.from_predictions(y_true, scores, name=name, ax=ax)
    ax.set_title("Precision-Recall Curve")
    plt.tight_layout()
    plt.savefig(output_dir / "precision_recall_curve.png", dpi=150)
    plt.close()
