"""Compatibility wrapper for ingestion workflow.

Canonical implementation lives in `model_risk_validation_lab.data_ingestion`.
"""

from __future__ import annotations

from model_risk_validation_lab.data_ingestion import *  # noqa: F401,F403
from model_risk_validation_lab.data_ingestion import main


if __name__ == "__main__":
    main()
