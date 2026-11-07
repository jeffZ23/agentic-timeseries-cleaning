"""Active measurement domain.

A thin façade over `domains/`. Every tool imports its priors from here, so the
project can switch domains without a single detector changing. The active
domain is chosen by the `ENVCLEAN_DOMAIN` environment variable and defaults to
hydrology, which is the focus of the current work.

    from domain import VALID_RANGES, SENTINEL_CODES

Domain-specific extras (station lists, USGS parameter codes) live on `ACTIVE`
and are reached explicitly, so a tool that needs them says so.
"""

from __future__ import annotations

import os

from domains import REGISTRY

DOMAIN_NAME = os.environ.get("ENVCLEAN_DOMAIN", "hydrology")
if DOMAIN_NAME not in REGISTRY:
    raise SystemExit(
        f"unknown ENVCLEAN_DOMAIN={DOMAIN_NAME!r}; known: {sorted(REGISTRY)}"
    )

ACTIVE = REGISTRY[DOMAIN_NAME]

VARIABLES = ACTIVE.VARIABLES
UNITS = ACTIVE.UNITS
VALID_RANGES = ACTIVE.VALID_RANGES
DETECTION_LIMITS = ACTIVE.DETECTION_LIMITS
SENTINEL_CODES = ACTIVE.SENTINEL_CODES
PRIMARY_VARS = ACTIVE.PRIMARY_VARS
ANCILLARY = ACTIVE.ANCILLARY


def activate(name: str) -> None:
    """Switch domain for a dataset that says which one it needs (uploads do)."""
    global DOMAIN_NAME, ACTIVE, VARIABLES, UNITS, VALID_RANGES, DETECTION_LIMITS
    global SENTINEL_CODES, PRIMARY_VARS, ANCILLARY
    DOMAIN_NAME, ACTIVE = name, REGISTRY[name]
    VARIABLES, UNITS, VALID_RANGES = ACTIVE.VARIABLES, ACTIVE.UNITS, ACTIVE.VALID_RANGES
    DETECTION_LIMITS, SENTINEL_CODES = ACTIVE.DETECTION_LIMITS, ACTIVE.SENTINEL_CODES
    PRIMARY_VARS, ANCILLARY = ACTIVE.PRIMARY_VARS, ACTIVE.ANCILLARY

