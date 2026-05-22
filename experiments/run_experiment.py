"""Run the reproducible procurement invoice fraud-risk experiment."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baseline import RuleBasedRiskBaseline
from src.data_generator import generate_synthetic_procurement_data
from src.evaluation import evaluate_predictions
from src.model import build_improved_model
from src.preprocessing import make_train_test_split
from src.visualization import save_metric_comparison, save_roc_pr_curves


def main() -> None:
    data_dir = PROJECT_ROOT / "data"
    output_dir = PROJECT_ROOT / "outputs"
    data_dir.mkdir(exist_ok=True)
    output_dir.mkdir(exist_ok=True)

    data = generate_synthetic_procurement_data(
        n_records=3000,
        n_vendors=120,
        random_state=42,
        output_path=data_dir / "synthetic_procurement_invoices.csv",
    )

    x_train, x_test, y_train, y_test = make_train_test_split(data, test_size=0.25, random_state=42)

    baseline = RuleBasedRiskBaseline(threshold=2.0).fit(x_train, y_train)
    baseline_pred = baseline.predict(x_test)
    baseline_score = baseline.predict_proba(x_test)[:, 1]

    improved = build_improved_model(random_state=42)
    improved.fit(x_train, y_train)
    improved_pred = improved.predict(x_test)
    improved_score = improved.predict_proba(x_test)[:, 1]

    results = pd.DataFrame([
        {"model": "rule_based_baseline", **evaluate_predictions(y_test, baseline_pred, baseline_score)},
        {"model": "random_forest_improved", **evaluate_predictions(y_test, improved_pred, improved_score)},
    ])
    results.to_csv(output_dir / "metrics.csv", index=False)
    save_metric_comparison(results, output_dir / "metric_comparison.png")
    save_roc_pr_curves(
        y_test,
        {"Rule baseline": baseline_score, "Random forest": improved_score},
        output_dir,
    )

    print("Experiment complete. Metrics:")
    print(results.to_string(index=False))
    print(f"\nSaved outputs to: {output_dir}")


if __name__ == "__main__":
    main()
