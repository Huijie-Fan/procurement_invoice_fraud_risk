# Limitations

## Synthetic data

The project uses synthetic data. The generated records are designed to resemble procurement invoice structures, but they do not represent any real agency, company, vendor, employee, or contract.

## Simulated labels

The `fraud_risk` label is simulated from known synthetic patterns. This means the improved model may learn the same assumptions embedded in the data generator. Performance metrics should not be interpreted as evidence of real-world fraud-detection accuracy.

## Narrow scope

The project focuses only on invoice-level risk classification. It does not model the full procurement lifecycle, contract amendments, delivery verification, supplier networks, or multi-year vendor behavior.

## No legal conclusion

The model identifies elevated risk indicators. It does not prove fraud, corruption, misconduct, or legal wrongdoing.

## Simplified governance context

Real public-sector analytics would require data governance, privacy review, human oversight, audit trails, model validation, bias assessment, and domain-expert interpretation. These operational requirements are outside the scope of this small prototype.

## Future work

Future work could include:

- applying the workflow to public or anonymized procurement datasets,
- adding temporal validation by invoice date,
- comparing interpretable models,
- adding feature importance reports,
- analyzing vendor-level aggregation,
- testing robustness under different synthetic fraud-rate assumptions,
- adding fairness and accountability checks.
