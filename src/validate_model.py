"""Compatibility wrapper for independent validation workflow.

Canonical implementation lives in `model_risk_validation_lab.validate_model`.
"""

from __future__ import annotations

from model_risk_validation_lab.validate_model import *  # noqa: F401,F403
from model_risk_validation_lab.validate_model import main


if __name__ == "__main__":
    main()
