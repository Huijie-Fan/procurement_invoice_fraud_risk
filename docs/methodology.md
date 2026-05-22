# Methodology

## Research objective

The prototype evaluates whether a lightweight machine-learning model can improve invoice-level fraud-risk screening compared with a transparent rule-based baseline.

The project focuses on one narrow task: **binary classification of elevated procurement invoice risk** using synthetic procurement and payment indicators.

## Data design

The generated dataset contains synthetic invoice records with fields commonly relevant to procurement risk analytics:

- invoice amount,
- contract value,
- procurement threshold,
- vendor ID,
- department ID,
- category,
- missing contract reference,
- single-bid flag,
- prior vendor flags,
- vendor-department concentration,
- split-purchase count over 30 days,
- fiscal year-end timing,
- binary synthetic risk label.

The synthetic label is generated from a probabilistic process. Higher risk probability is associated with a combination of threshold proximity, missing references, single-bid purchases, split-purchase patterns, prior flags, and vendor-department concentration.

## Baseline method

The baseline is a transparent rule-based model. It assigns weighted points to procurement red flags, including:

- invoice amount near a procurement threshold,
- missing contract reference,
- single-bid flag,
- prior vendor flags,
- repeated split-purchase signals,
- high vendor-department concentration,
- fiscal year-end timing.

The baseline reflects a simple audit-screening logic and provides an interpretable benchmark.

## Improved method

The improved model is a random forest classifier. It is intentionally lightweight and runs quickly on a normal laptop. It can capture non-linear relationships and interactions among risk indicators while avoiding heavy deep-learning frameworks.

Categorical variables are one-hot encoded. Numeric variables are standardized. The model uses class balancing to reduce the effect of class imbalance.

## Evaluation design

The dataset is split into train and test sets using stratified sampling. Both models are evaluated on the same held-out test set.

Metrics include:

- accuracy,
- precision,
- recall,
- F1 score,
- ROC-AUC,
- average precision,
- top-10-percent capture rate.

The top-10-percent capture rate is especially relevant for procurement audit workflows because auditors may only review the highest-scored subset of transactions.

## Reproducibility

The synthetic data generator, train-test split, and model use fixed random seeds. The experiment can be reproduced with:

```bash
python experiments/run_experiment.py
```

The script creates the dataset and output files automatically.
