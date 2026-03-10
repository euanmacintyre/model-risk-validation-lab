"""Tests for markdown reporting output."""

from __future__ import annotations

import pandas as pd

from model_risk_validation_lab.monitoring import MonitoringSummary
from model_risk_validation_lab.reporting import create_markdown_report, save_report
from model_risk_validation_lab.validation import ValidationMetrics


def test_create_and_save_markdown_report(tmp_path) -> None:
    """Report text should include key sections and persist to disk."""

    champion_metrics = ValidationMetrics(
        auc=0.71,
        gini=0.42,
        brier_score=0.08,
        ks_statistic=0.29,
        default_rate=0.09,
    )
    challenger_metrics = ValidationMetrics(
        auc=0.73,
        gini=0.46,
        brier_score=0.079,
        ks_statistic=0.31,
        default_rate=0.09,
    )
    monitoring_summary = MonitoringSummary(
        feature_psi={"annual_income": 0.11, "debt_to_income": 0.07},
        mean_psi=0.09,
        baseline_default_rate=0.08,
        current_default_rate=0.10,
        default_rate_change=0.02,
    )
    stress_results = pd.DataFrame(
        [
            {"scenario": "Baseline", "mean_predicted_pd": 0.090, "pd_uplift_vs_base": 0.000},
            {"scenario": "Severe downturn", "mean_predicted_pd": 0.130, "pd_uplift_vs_base": 0.040},
        ]
    )

    report_text = create_markdown_report(
        champion_metrics=champion_metrics,
        challenger_metrics=challenger_metrics,
        preferred_model="challenger",
        monitoring_summary=monitoring_summary,
        stress_results=stress_results,
    )

    output_path = tmp_path / "reports" / "validation_report.md"
    saved_path = save_report(report_text, output_path)

    assert saved_path.exists()
    written_text = saved_path.read_text(encoding="utf-8")
    assert "Model Risk Validation Report" in written_text
    assert "Preferred model" in written_text
    assert "Stress Test Results" in written_text
