"""Targeted tests for stress scenario transformation logic."""

from __future__ import annotations

import numpy as np
import pandas as pd

import model_risk_validation_lab.stress_testing_workflow as stress_testing


def _build_baseline_sample(n_rows: int = 800, random_state: int = 92) -> pd.DataFrame:
    """Create a compact UCI-style baseline sample with x-coded columns."""

    rng = np.random.default_rng(random_state)
    return pd.DataFrame(
        {
            "x1": rng.integers(10_000, 150_000, size=n_rows),  # limit balance proxy
            "x6": rng.integers(-1, 3, size=n_rows),  # delinquency status proxy
            "x12": rng.integers(1_000, 120_000, size=n_rows),  # billed amount proxy
            "x18": rng.integers(100, 60_000, size=n_rows),  # payment amount proxy
            "default_flag": np.zeros(n_rows, dtype=int),
        }
    )


def test_apply_stress_scenario_moves_key_variables_in_expected_direction() -> None:
    """Stress shifts should directionally increase risk drivers and reduce repayments."""

    baseline = _build_baseline_sample()
    scenario = stress_testing.StressScenarioConfig(
        name="directional_check",
        label="Directional Check",
        description="Test shifts",
        bill_amount_multiplier=1.20,
        payment_amount_multiplier=0.80,
        limit_balance_multiplier=0.95,
        pay_status_shift_probability=1.0,
        pay_status_shift_size=1,
        default_uplift_probability=0.0,
        variable_shifts=[],
    )

    stressed = stress_testing.apply_stress_scenario(baseline, scenario=scenario, random_state=7)

    assert float(stressed["x12"].mean()) > float(baseline["x12"].mean())
    assert float(stressed["x18"].mean()) < float(baseline["x18"].mean())
    assert float(stressed["x1"].mean()) < float(baseline["x1"].mean())
    assert (stressed["x1"] >= 1_000).all()
    assert (stressed["x6"] >= baseline["x6"]).all()


def test_apply_stress_scenario_default_uplift_increases_default_rate() -> None:
    """Default uplift parameter should increase observed default frequency."""

    baseline = _build_baseline_sample(n_rows=1_000, random_state=211)
    scenario = stress_testing.StressScenarioConfig(
        name="default_uplift_check",
        label="Default Uplift Check",
        description="Test uplift",
        bill_amount_multiplier=1.0,
        payment_amount_multiplier=1.0,
        limit_balance_multiplier=1.0,
        pay_status_shift_probability=0.0,
        pay_status_shift_size=0,
        default_uplift_probability=0.35,
        variable_shifts=[],
    )

    stressed = stress_testing.apply_stress_scenario(baseline, scenario=scenario, random_state=13)

    assert float(baseline["default_flag"].mean()) == 0.0
    assert float(stressed["default_flag"].mean()) > 0.20
