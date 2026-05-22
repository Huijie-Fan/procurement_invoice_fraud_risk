"""Preprocessing utilities for procurement invoice fraud-risk modeling."""

from __future__ import annotations

from typing import Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "fraud_risk"
ID_COLUMNS = ["invoice_id", "invoice_date"]
CATEGORICAL_FEATURES = ["vendor_id", "department_id", "category"]
NUMERIC_FEATURES = [
    "invoice_amount",
    "contract_value",
    "procurement_threshold",
    "amount_near_threshold",
    "weekend_invoice",
    "missing_contract_reference",
    "single_bid_flag",
    "late_payment_days",
    "prior_vendor_flags",
    "vendor_department_share",
    "split_purchase_count_30d",
    "invoice_month",
    "fiscal_year_end_month",
]


def split_features_target(data: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Split dataframe into model features and target."""
    missing = [col for col in [TARGET, *CATEGORICAL_FEATURES, *NUMERIC_FEATURES] if col not in data.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    x = data.drop(columns=[TARGET, *[col for col in ID_COLUMNS if col in data.columns]])
    y = data[TARGET].astype(int)
    return x, y


def build_preprocessor() -> ColumnTransformer:
    """Build a preprocessing transformer for mixed numeric and categorical fields."""
    try:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # scikit-learn < 1.2 compatibility
        encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)

    return ColumnTransformer(
        transformers=[
            ("numeric", Pipeline([("scaler", StandardScaler())]), NUMERIC_FEATURES),
            ("categorical", encoder, CATEGORICAL_FEATURES),
        ]
    )


def make_train_test_split(
    data: pd.DataFrame,
    test_size: float = 0.25,
    random_state: int = 42,
):
    """Create a stratified train-test split."""
    x, y = split_features_target(data)
    return train_test_split(x, y, test_size=test_size, random_state=random_state, stratify=y)
