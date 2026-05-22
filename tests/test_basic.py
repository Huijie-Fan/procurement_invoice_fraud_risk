"""Basic tests for the research prototype."""

from src.baseline import RuleBasedRiskBaseline
from src.data_generator import generate_synthetic_procurement_data
from src.model import build_improved_model
from src.preprocessing import make_train_test_split


def test_data_generator_has_expected_columns():
    data = generate_synthetic_procurement_data(n_records=100, n_vendors=10, random_state=7)
    assert len(data) == 100
    assert "fraud_risk" in data.columns
    assert data["fraud_risk"].isin([0, 1]).all()


def test_baseline_predicts_binary_values():
    data = generate_synthetic_procurement_data(n_records=120, n_vendors=12, random_state=8)
    x_train, x_test, y_train, _ = make_train_test_split(data, random_state=8)
    model = RuleBasedRiskBaseline().fit(x_train, y_train)
    predictions = model.predict(x_test)
    assert set(predictions).issubset({0, 1})
    assert len(predictions) == len(x_test)


def test_improved_model_runs_end_to_end():
    data = generate_synthetic_procurement_data(n_records=180, n_vendors=15, random_state=9)
    x_train, x_test, y_train, _ = make_train_test_split(data, random_state=9)
    model = build_improved_model(random_state=9)
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    assert len(predictions) == len(x_test)
