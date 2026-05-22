"""Improved lightweight machine-learning model."""

from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from src.preprocessing import build_preprocessor


def build_improved_model(random_state: int = 42) -> Pipeline:
    """Build a reproducible random forest pipeline.

    Random forest is used as a lightweight non-linear model that can capture
    interactions among procurement red flags while running quickly on a laptop.
    """
    classifier = RandomForestClassifier(
        n_estimators=160,
        max_depth=8,
        min_samples_leaf=8,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )
    return Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", classifier),
    ])
