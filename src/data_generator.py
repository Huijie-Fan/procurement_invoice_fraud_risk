"""Synthetic data generator for procurement invoice fraud-risk research.

The data are intentionally synthetic. They mimic common procurement-payment
patterns such as vendor concentration, invoice timing, contract matching, and
split-purchase behavior without representing any real organization.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


def generate_synthetic_procurement_data(
    n_records: int = 3000,
    n_vendors: int = 120,
    random_state: int = 42,
    output_path: Optional[str | Path] = None,
) -> pd.DataFrame:
    """Generate a synthetic procurement invoice dataset.

    Parameters
    ----------
    n_records:
        Number of invoice records to generate.
    n_vendors:
        Number of unique vendors.
    random_state:
        Random seed for reproducibility.
    output_path:
        Optional CSV output path.

    Returns
    -------
    pandas.DataFrame
        Synthetic invoice-level dataset with a binary fraud_risk label.
    """
    rng = np.random.default_rng(random_state)

    vendor_ids = np.array([f"V{idx:04d}" for idx in range(n_vendors)])
    department_ids = np.array([f"D{idx:02d}" for idx in range(1, 21)])
    categories = np.array([
        "IT services", "office supplies", "maintenance", "consulting",
        "logistics", "medical supplies", "construction materials",
    ])

    high_risk_vendors = set(rng.choice(vendor_ids, size=max(5, n_vendors // 12), replace=False))
    preferred_departments = {vendor: rng.choice(department_ids) for vendor in vendor_ids}

    rows = []
    base_date = pd.Timestamp("2025-01-01")

    for invoice_id in range(1, n_records + 1):
        vendor = rng.choice(vendor_ids)
        department = rng.choice(department_ids, p=_department_probabilities(department_ids, preferred_departments[vendor]))
        category = rng.choice(categories)

        contract_value = float(rng.lognormal(mean=9.2, sigma=0.75))
        invoice_amount = contract_value * float(rng.uniform(0.05, 0.45))
        procurement_threshold = float(rng.choice([5000, 10000, 25000], p=[0.35, 0.45, 0.20]))

        # Risk-pattern features
        amount_near_threshold = int(abs(invoice_amount - procurement_threshold) / procurement_threshold < 0.08)
        weekend_invoice = int(rng.random() < 0.07)
        missing_contract_reference = int(rng.random() < (0.05 + 0.10 * (vendor in high_risk_vendors)))
        single_bid_flag = int(rng.random() < (0.10 + 0.15 * (vendor in high_risk_vendors)))
        late_payment_days = int(max(0, rng.normal(8, 12)))
        prior_vendor_flags = int(rng.poisson(0.12 + 0.40 * (vendor in high_risk_vendors)))
        vendor_department_share = float(rng.beta(2, 8) + 0.25 * (department == preferred_departments[vendor]))
        vendor_department_share = min(vendor_department_share, 0.98)
        split_purchase_count_30d = int(rng.poisson(0.35 + 1.5 * amount_near_threshold))
        invoice_month = int(rng.integers(1, 13))
        fiscal_year_end_month = int(invoice_month in [11, 12])

        interaction_threshold_contract = amount_near_threshold * missing_contract_reference
        interaction_split_concentration = int(split_purchase_count_30d >= 2) * int(vendor_department_share > 0.55)

        risk_score = (
            -2.6
            + 0.85 * amount_near_threshold
            + 0.75 * missing_contract_reference
            + 0.55 * single_bid_flag
            + 0.25 * prior_vendor_flags
            + 0.30 * split_purchase_count_30d
            + 0.65 * (vendor in high_risk_vendors)
            + 0.55 * (vendor_department_share > 0.55)
            + 0.25 * weekend_invoice
            + 0.20 * fiscal_year_end_month
            + 1.45 * interaction_threshold_contract
            + 1.25 * interaction_split_concentration
            + rng.normal(0, 0.25)
        )
        probability = 1 / (1 + np.exp(-risk_score))
        fraud_risk = int(rng.random() < probability)

        rows.append({
            "invoice_id": f"INV{invoice_id:06d}",
            "invoice_date": (base_date + pd.Timedelta(days=int(rng.integers(0, 365)))).date().isoformat(),
            "vendor_id": vendor,
            "department_id": department,
            "category": category,
            "invoice_amount": round(invoice_amount, 2),
            "contract_value": round(contract_value, 2),
            "procurement_threshold": procurement_threshold,
            "amount_near_threshold": amount_near_threshold,
            "weekend_invoice": weekend_invoice,
            "missing_contract_reference": missing_contract_reference,
            "single_bid_flag": single_bid_flag,
            "late_payment_days": late_payment_days,
            "prior_vendor_flags": prior_vendor_flags,
            "vendor_department_share": round(vendor_department_share, 4),
            "split_purchase_count_30d": split_purchase_count_30d,
            "invoice_month": invoice_month,
            "fiscal_year_end_month": fiscal_year_end_month,
            "fraud_risk": fraud_risk,
        })

    data = pd.DataFrame(rows)
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        data.to_csv(output_path, index=False)
    return data


def _department_probabilities(department_ids: np.ndarray, preferred_department: str) -> np.ndarray:
    """Create a mild vendor-department concentration pattern."""
    probs = np.ones(len(department_ids), dtype=float)
    probs[department_ids == preferred_department] = 4.0
    return probs / probs.sum()


if __name__ == "__main__":
    generate_synthetic_procurement_data(output_path="data/synthetic_procurement_invoices.csv")
