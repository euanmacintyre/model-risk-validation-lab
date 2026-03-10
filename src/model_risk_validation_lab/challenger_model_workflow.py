"""Compatibility alias for challenger workflow module.

Canonical implementation currently lives in `challenger_workflow.py`.
This alias keeps workflow naming aligned with the top-level
`src/challenger_model.py` command-line wrapper.
"""

from __future__ import annotations

from model_risk_validation_lab.challenger_workflow import *  # noqa: F401,F403
from model_risk_validation_lab.challenger_workflow import main


if __name__ == "__main__":
    main()
