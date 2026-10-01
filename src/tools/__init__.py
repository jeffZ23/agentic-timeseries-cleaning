"""The deterministic detection tools.

Each tool is a plain function that works on a shared `CleaningSession` and
returns a compact summary of what it did. They run in a fixed order (see
`review/loop.py`):

  standardize_timeline   regular hourly grid, duplicates merged, gaps explicit
  validate_ranges        logger error codes and physically impossible values
  detect_flatlines       a sensor stuck repeating one value
  detect_outliers        sudden spikes that the rest of the river does not share
  correct_drift          a gauge drifting from neighbours that move with it

Rules for everything here: deterministic, one clear purpose per tool, grounded
in a standard method, and flags are set without deleting the original reading.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make sibling packages importable whether this is imported from the repo root
# or from src/.
_SRC = Path(__file__).resolve().parent.parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from tools.session import CleaningSession  # noqa: E402
from tools.temporal import standardize_timeline  # noqa: E402
from tools.validation import validate_ranges  # noqa: E402
from tools.outliers import detect_outliers, detect_flatlines  # noqa: E402
from tools.drift import correct_drift  # noqa: E402

__all__ = [
    "CleaningSession",
    "standardize_timeline",
    "validate_ranges",
    "detect_flatlines",
    "detect_outliers",
    "correct_drift",
]
