"""Reporting helpers for model risk validation outputs."""

from __future__ import annotations

from numbers import Real
from pathlib import Path

import pandas as pd

from .monitoring import MonitoringSummary
from .validation import ValidationMetrics


def _metrics_markdown_row(model_name: str, metrics: ValidationMetrics) -> str:
    """Format one markdown table row for model metrics."""

    return (
        f"| {model_name} | {metrics.auc:.4f} | {metrics.gini:.4f} | "
        f"{metrics.brier_score:.4f} | {metrics.ks_statistic:.4f} | {metrics.default_rate:.4f} |"
    )


def _dataframe_to_markdown(table: pd.DataFrame) -> str:
    """Render a compact markdown table without optional dependencies."""

    columns = [str(column) for column in table.columns]
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |"

    rows: list[str] = []
    for row in table.itertuples(index=False, name=None):
        formatted_row = []
        for value in row:
            if isinstance(value, Real) and not isinstance(value, bool):
                formatted_row.append(f"{float(value):.4f}")
            else:
                formatted_row.append(str(value))
        rows.append("| " + " | ".join(formatted_row) + " |")

    return "\n".join([header, separator, *rows]) if rows else "\n".join([header, separator])


def create_markdown_report(
    champion_metrics: ValidationMetrics,
    challenger_metrics: ValidationMetrics,
    preferred_model: str,
    monitoring_summary: MonitoringSummary,
    stress_results: pd.DataFrame,
) -> str:
    """Create a simple markdown report for validation outcomes."""

    stress_table = _dataframe_to_markdown(stress_results)
    feature_psi_lines = [
        f"- `{feature}`: {psi_value:.4f}"
        for feature, psi_value in sorted(monitoring_summary.feature_psi.items())
    ]
    feature_psi_section = "\n".join(feature_psi_lines) if feature_psi_lines else "- No numeric features available."

    report_lines = [
        "# Model Risk Validation Report",
        "",
        "## Model Comparison",
        "",
        "| Model | AUC | Gini | Brier Score | KS Statistic | Observed Default Rate |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        _metrics_markdown_row("Champion", champion_metrics),
        _metrics_markdown_row("Challenger", challenger_metrics),
        "",
        f"Preferred model: **{preferred_model}**",
        "",
        "## Monitoring Snapshot",
        "",
        f"- Mean PSI: {monitoring_summary.mean_psi:.4f}",
        f"- Baseline default rate: {monitoring_summary.baseline_default_rate:.4f}",
        f"- Current default rate: {monitoring_summary.current_default_rate:.4f}",
        f"- Default rate change: {monitoring_summary.default_rate_change:+.4f}",
        "",
        "Feature-level PSI:",
        feature_psi_section,
        "",
        "## Stress Test Results",
        "",
        stress_table,
        "",
    ]

    return "\n".join(report_lines)


def save_report(report_text: str, output_path: str | Path) -> Path:
    """Persist a report string to disk."""

    report_path = Path(output_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_text, encoding="utf-8")
    return report_path
