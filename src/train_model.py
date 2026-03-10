"""Compatibility wrapper for champion training workflow.

Canonical implementation lives in `model_risk_validation_lab.train_model`.
"""

from __future__ import annotations

from model_risk_validation_lab.train_model import *  # noqa: F401,F403
from model_risk_validation_lab.train_model import main


if __name__ == "__main__":
    main()
