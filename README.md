# Model Risk Validation Lab for Retail Credit PD Models

This project is a clean, conservative Python lab for demonstrating model risk validation practices on retail credit Probability of Default (PD) models.

It is designed as an early-career banking portfolio project:
- clear structure
- reproducible synthetic data
- transparent champion vs challenger comparison
- lightweight validation, monitoring, stress testing, and reporting

## Project layout

```text
model-risk-validation-lab/
  README.md
  requirements.txt
  .gitignore
  src/
    model_risk_validation_lab/
      __init__.py
      data_generation.py
      preprocessing.py
      champion_model.py
      challenger_model.py
      validation.py
      monitoring.py
      stress_testing.py
      reporting.py
  tests/
    conftest.py
    test_data_generation.py
    test_models_and_validation.py
    test_monitoring_and_stress.py
    test_reporting.py
```

## Quick start

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run tests:

```bash
pytest
```

## What this lab includes

- `data_generation`: Synthetic retail credit dataset with plausible risk drivers.
- `preprocessing`: Train/test split and numeric preprocessing pipeline.
- `champion_model`: Logistic regression PD model (common baseline in banking).
- `challenger_model`: Random forest challenger model.
- `validation`: AUC, Gini, Brier score, and KS statistic.
- `monitoring`: Population Stability Index (PSI) and default-rate shift checks.
- `stress_testing`: Scenario shocks and stressed PD estimates.
- `reporting`: Markdown report creation and file output.

## Assumptions

- This uses synthetic data only, not real customer data.
- The project is intentionally simple and pedagogical, not production-grade MRM infrastructure.
- Validation focuses on core binary classification metrics and drift checks.
- Stress scenarios are deterministic feature shocks for transparency.
