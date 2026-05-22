# Procurement Invoice Fraud Risk Research Prototype

## Project overview

This repository contains a small, reproducible Python research prototype for detecting elevated fraud-risk patterns in synthetic public-procurement invoice data. It is designed as a focused applied analytics project rather than a broad fraud-detection platform.

The prototype compares:

1. a transparent rule-based baseline using procurement red flags, and  
2. a lightweight machine-learning model using a random forest classifier.

The project can run on a normal laptop within a few minutes and uses only synthetic data generated inside the repository.

## Research problem

**Narrow research problem:** Can a lightweight machine-learning model improve early identification of high-risk procurement invoices compared with a transparent rule-based red-flag baseline?

The unit of analysis is an invoice record. The outcome is a synthetic binary label named `fraud_risk`, indicating whether the record has elevated risk characteristics. The goal is not to prove real fraud. The goal is to evaluate whether structured procurement indicators can support risk-prioritized audit screening.

## Why the topic matters

Government procurement and public-sector supply chains involve repeated transactions among departments, vendors, contracts, and invoices. Financial irregularities may appear through patterns such as invoice splitting, missing contract references, single-bid purchases, vendor concentration, repeated prior flags, or invoices close to procurement thresholds.

A practical research prototype can help demonstrate how digital government data can be transformed into reproducible risk analytics while keeping the method transparent and auditable.

## Repository structure

```text
procurement_invoice_fraud_risk/
  README.md
  requirements.txt
  LICENSE
  .gitignore
  src/
    data_generator.py
    preprocessing.py
    baseline.py
    model.py
    evaluation.py
    visualization.py
  experiments/
    run_experiment.py
  docs/
    methodology.md
    limitations.md
    research_positioning.md
  tests/
    test_basic.py
```

Runtime-created folders:

```text
  data/
    synthetic_procurement_invoices.csv
  outputs/
    metrics.csv
    metric_comparison.png
    roc_curve.png
    precision_recall_curve.png
```

## Installation

Create and activate a virtual environment:

```bash
python -m venv .venv
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Quick start

Run the reproducible experiment from the repository root:

```bash
python experiments/run_experiment.py
```

Run tests:

```bash
pytest
```

## Methodology summary

The experiment follows four steps:

1. Generate a synthetic procurement invoice dataset with invoice amount, contract value, vendor, department, category, threshold proximity, missing contract reference, single-bid flag, prior vendor flags, vendor-department concentration, and split-purchase indicators.
2. Split the dataset into stratified train and test sets.
3. Compare a rule-based baseline with a random forest model.
4. Evaluate both models using accuracy, precision, recall, F1, ROC-AUC, average precision, and top-10-percent capture rate.

The top-10-percent capture metric is included because audit teams often review only a limited number of high-risk records. This metric asks what share of true risk cases appears among the highest-scored 10% of invoices. The improved model is expected to improve some predictive metrics, but the comparison also shows trade-offs between recall-oriented learning and conservative rule-based screening.

## Example output

A typical run prints a table similar to the following:

```text
Experiment complete. Metrics:
                 model  accuracy  precision  recall     f1  roc_auc  average_precision  top_10_percent_capture
   rule_based_baseline    0.8893     0.5000  0.0723 0.1263    0.589             0.2094                  0.2530
random_forest_improved    0.7840     0.1681  0.2410 0.1980    0.603             0.1892                  0.1807
```

Exact values may differ slightly across Python and library versions.

## Limitations

This is a research prototype, not an operational fraud detection system. The dataset is synthetic, the labels are simulated, and the risk patterns are simplified. The model does not establish legal wrongdoing or factual fraud. It only ranks records by synthetic risk indicators.

See `docs/limitations.md` for details.

## Future work

Possible extensions include:

- testing on anonymized or public procurement data,
- adding time-aware validation,
- examining fairness and disparate impact across vendor groups,
- comparing interpretable models such as logistic regression or decision trees,
- adding feature importance and model explanation reports,
- expanding the task to contract-level or vendor-level risk scoring.

## Disclaimer

This repository is a research prototype for applied analytics demonstration. It uses synthetic data only. It should not be used to accuse vendors, employees, agencies, or organizations of fraud.
