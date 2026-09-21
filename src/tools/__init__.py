"""Deterministic cleaning tools orchestrated by the agent.

Each tool is a plain function that mutates a shared `CleaningSession` and
returns a compact, JSON-serialisable summary of what it did. That contract is
what lets an LLM agent call the tools by name with small argument payloads,
inspect the outcome, and decide the next step -- without ever moving the full
317k-row panel through the model context.

Design rules for everything in this package:
  * deterministic (no hidden randomness; seed anything that needs it)
  * a single clear purpose per tool
  * grounded in a standard, citable method rather than bespoke math
  * returns a summary dict; never prints
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make the sibling modules (signals.py, defects.py) importable whether this
# package is imported from the repo root or from src/.
_SRC = Path(__file__).resolve().parent.parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from tools.session import CleaningSession  # noqa: E402
from tools.profiling import profile_data  # noqa: E402
from tools.temporal import standardize_timeline  # noqa: E402
from tools.validation import validate_ranges  # noqa: E402
from tools.outliers import detect_outliers, detect_flatlines  # noqa: E402
from tools.noise import detect_noise_bursts  # noqa: E402
from tools.consistency import check_consistency  # noqa: E402
from tools.drift import correct_drift  # noqa: E402
from tools.imputation import impute_gaps  # noqa: E402
from tools.viz import visualize  # noqa: E402

__all__ = [
    "CleaningSession",
    "profile_data",
    "standardize_timeline",
    "validate_ranges",
    "detect_outliers",
    "detect_flatlines",
    "detect_noise_bursts",
    "check_consistency",
    "correct_drift",
    "impute_gaps",
    "visualize",
]
