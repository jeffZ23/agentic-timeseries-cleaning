"""Selectable measurement domains.

Each module states what a practitioner knows before seeing data: the variables,
their units, physically possible ranges, detection limits, logger sentinel
codes, and any cross-channel constraints. The cleaning tools are written against
this vocabulary, so moving from air quality to hydrology changes the priors
without touching a detector.
"""

from __future__ import annotations

from domains import air_quality, hydrology, lro

REGISTRY = {"air_quality": air_quality, "hydrology": hydrology, "lro": lro}
