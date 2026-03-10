# Independent Model Validation Report

- Validation date: 2026-03-10
- Scope: Independent review of champion and challenger PD models on UCI holdout sample
- Overall status: **RED**

## Data Integrity
- Status: **GREEN**
- Target column present: GREEN (value=True)
- Row count sufficiency: GREEN (value=30000)
- Duplicate row ratio: GREEN (value=0.0011666666666666668)
- Overall missingness ratio: GREEN (value=0.0)
- Target binary validation: GREEN (value=[0, 1])
- Infinite numeric values: GREEN (value=False)

## Champion Assessment
- Metric status: **GREEN**
- Calibration status: **AMBER**
- Score distribution status: **GREEN**

## Challenger Assessment
- Metric status: **GREEN**
- Calibration status: **AMBER**
- Score distribution status: **GREEN**

## Sensitivity Analysis
- Status: **RED**

| scenario | mean_predicted_pd | pd_change_vs_baseline | status | model |
| --- | --- | --- | --- | --- |
| Baseline | 0.2213 | 0.0000 | GREEN | champion |
| Higher risk proxy (x1 + 10%) | 0.2195 | -0.0019 | RED | champion |
| Baseline | 0.2207 | 0.0000 | GREEN | challenger |
| Higher risk proxy (x1 + 10%) | 0.2203 | -0.0004 | AMBER | challenger |

## Figures
- ROC curve: `reports/figures/validation_roc_curve.png`
- Calibration curve: `reports/figures/validation_calibration_curve.png`
- Score distribution: `reports/figures/validation_score_distribution.png`
