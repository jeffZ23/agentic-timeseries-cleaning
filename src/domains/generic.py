"""Priors for an uploaded time series: only what holds for any logger.

Nothing is known about the site, the measurements or their units, so there are
no physical limits to check. Error codes are the common logger conventions.
"""

from __future__ import annotations

VARIABLES: list[str] = []
PRIMARY_VARS: list[str] = []
ANCILLARY: list[str] = []
UNITS: dict[str, str] = {}
VALID_RANGES: dict[str, tuple[float, float]] = {}
DETECTION_LIMITS: dict[str, float] = {}
SENTINEL_CODES = (-9999.0, -99999.0, -999999.0, 7999.0, -7999.0)
