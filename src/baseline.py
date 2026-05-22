"""Baseline rule-based model for invoice fraud-risk screening."""

from __future__ import annotations

import numpy as np
import pandas as pd


class RuleBasedRiskBaseline:
    """Simple transparent baseline using procurement red-flag rules.

    This baseline is intentionally simple. It approximates how an audit team
    might screen invoices using manually selected indicators.
    """

    def __init__(self, threshold: float = 2.0):
        self.threshold = threshold

    def fit(self, x: pd.DataFrame, y=None):
        """Fit method included for scikit-learn-style compatibility."""
        return self

    def decision_function(self, x: pd.DataFrame) -> np.ndarray:
        """Compute a weighted rule score for each invoice."""
        score = (
            1.2 * x["amount_near_threshold"].astype(float)
            + 1.0 * x["missing_contract_reference"].astype(float)
            + 0.8 * x["single_bid_flag"].astype(float)
            + 0.6 * (x["prior_vendor_flags"].astype(float) > 0).astype(float)
            + 0.7 * (x["split_purchase_count_30d"].astype(float) >= 2).astype(float)
            + 0.5 * (x["vendor_department_share"].astype(float) > 0.55).astype(float)
            + 0.3 * x["fiscal_year_end_month"].astype(float)
        )
        return score.to_numpy()

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        """Return pseudo-probabilities from the rule score."""
        raw = self.decision_function(x)
        probability = 1 / (1 + np.exp(-(raw - self.threshold)))
        return np.column_stack([1 - probability, probability])

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        """Predict binary risk labels."""
        return (self.decision_function(x) >= self.threshold).astype(int)
