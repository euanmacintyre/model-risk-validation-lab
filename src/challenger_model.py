"""Compatibility wrapper for challenger workflow.

Canonical implementation lives in `model_risk_validation_lab.challenger_model_workflow`.
"""

from __future__ import annotations

from model_risk_validation_lab.challenger_model_workflow import *  # noqa: F401,F403
from model_risk_validation_lab.challenger_model_workflow import main


if __name__ == "__main__":
    main()
