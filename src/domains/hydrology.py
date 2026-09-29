"""Hydrology domain priors: river gauge networks.

What a hydrologist knows before seeing any data. Mirrors the structure of the
air-quality domain so the cleaning tools are unchanged, but the physics is
different in ways that matter for anomaly detection:

  * A river network is *longitudinal*, not spatial-diffuse, and gauges far
    apart on a river with tributaries between them often share little signal.
    Measured on the 2024 Illinois River record, day-scale changes at each gauge
    track the peer median closely only for water temperature (r 0.65-0.77);
    for stage, turbidity, conductance and dissolved oxygen agreement is
    0.03-0.37, because local tributary inflow dominates. Cross-station evidence
    is therefore gated on measured agreement (review/peers.py) rather than
    assumed, as it safely can be in an air-quality network where every sensor
    sees the same airshed.
  * Storm events are the hydrological equivalent of pollution episodes: a real
    discharge peak looks exactly like a spike and must be preserved. Turbidity
    rises with discharge during storms, which is corroborating evidence that an
    excursion is genuine.
  * Dissolved oxygen is bounded above by temperature-dependent saturation --
    cold water holds more oxygen. A DO reading far above saturation is
    physically impossible regardless of how plausible it looks alone.
"""

from __future__ import annotations

import math

# USGS parameter codes -> the names used throughout the project.
USGS_PARAMETERS = {
    "00060": "discharge",
    "00065": "gage_height",
    "00010": "water_temp",
    "63680": "turbidity",
    "00300": "dissolved_oxygen",
    "00095": "spec_conductance",
    "00400": "ph",
}

# Channels that carry the water-quality signal (the analogue of pollutants).
PRIMARY_VARS = [
    "discharge",
    "gage_height",
    "turbidity",
    "dissolved_oxygen",
    "spec_conductance",
]
ANCILLARY = ["water_temp", "ph"]
VARIABLES = PRIMARY_VARS + ANCILLARY

UNITS = {
    "discharge": "ft3/s",
    "gage_height": "ft",
    "water_temp": "degC",
    "turbidity": "FNU",
    "dissolved_oxygen": "mg/L",
    "spec_conductance": "uS/cm",
    "ph": "std",
}

# Physically possible ranges for a mid-continent river. A reading outside these
# is an instrument fault, not an extreme flow.
VALID_RANGES = {
    # Illinois-scale rivers; the ceiling sits above any recorded flood.
    "discharge": (0.0, 500000.0),
    # Stage is relative to an arbitrary local datum, so it may be negative.
    "gage_height": (-10.0, 60.0),
    # Liquid water in a temperate river; below zero it is ice, above 40 nothing.
    "water_temp": (-0.5, 40.0),
    "turbidity": (0.0, 4000.0),
    # Supersaturation during an algal bloom can exceed 100% but not indefinitely.
    "dissolved_oxygen": (0.0, 25.0),
    "spec_conductance": (0.0, 10000.0),
    "ph": (0.0, 14.0),
}

# Typical lower detection limits. Real instruments report small positive noise
# near their floor rather than exact zeros, and runs of identical zeros are
# indistinguishable from a stuck sensor.
DETECTION_LIMITS = {
    "discharge": 0.1,
    "turbidity": 0.2,
    "dissolved_oxygen": 0.1,
    "spec_conductance": 1.0,
}

# Values a logger writes in place of a reading. -999999 is the USGS
# `noDataValue`; the others are common across dataloggers generally.
SENTINEL_CODES = (-999999.0, -999.0, 9999.0, -9999.0)

# Gauges ordered upstream -> downstream on the Illinois River mainstem. Order is
# load-bearing: it defines which gauges are peers and how long a signal takes to
# travel between them.
ILLINOIS_RIVER_NETWORK = (
    {"site_no": "05543010", "name": "Illinois R at Seneca",      "river_km": 0.0,   "lat": 41.2999, "lon": -88.6086},
    {"site_no": "05553700", "name": "Illinois R at Starved Rock","river_km": 32.0,  "lat": 41.3248, "lon": -88.9931},
    {"site_no": "05558300", "name": "Illinois R at Henry",       "river_km": 96.0,  "lat": 41.1073, "lon": -89.3573},
    {"site_no": "05559900", "name": "Illinois R at Peoria",      "river_km": 148.0, "lat": 40.7250, "lon": -89.5920},
    {"site_no": "05586300", "name": "Illinois R at Florence",    "river_km": 320.0, "lat": 39.6328, "lon": -90.6032},
)

# Nominal flood-wave celerity, km/h. NOT used to align peers: tested against the
# 2024 record it predicted 27 h Seneca->Henry (observed stage lag ~24 h) but the
# longer reaches show no reliable lagged signal at all, so shifting by it would
# replace one misalignment with another. Kept for reference only.
WAVE_CELERITY_KMH = 3.5


def travel_time_hours(km_upstream: float, km_downstream: float) -> float:
    """Hours for a flow signal to travel between two points on the channel."""
    return abs(km_downstream - km_upstream) / WAVE_CELERITY_KMH


def do_saturation_mgl(temp_c: float, elevation_m: float = 150.0) -> float:
    """Dissolved-oxygen saturation concentration (Benson & Krause).

    The physical ceiling on DO at a given water temperature. A reading well
    above this cannot be real, which catches faults that sit comfortably inside
    the nominal valid range -- 14 mg/L is unremarkable in winter and impossible
    in August.
    """
    t = max(-0.5, min(40.0, float(temp_c))) + 273.15
    ln_c = (
        -139.34411
        + 1.575701e5 / t
        - 6.642308e7 / t**2
        + 1.243800e10 / t**3
        - 8.621949e11 / t**4
    )
    c = math.exp(ln_c)
    # Altitude correction: less atmospheric pressure, less dissolved oxygen.
    return c * math.exp(-elevation_m / 8400.0)


# Cross-channel constraints, checked by the consistency detector. Each returns
# True when the pair is physically consistent.
def _do_within_saturation(do: float, temp: float) -> bool:
    return do <= do_saturation_mgl(temp) * 1.35  # allow real supersaturation


CONSISTENCY_RULES = (
    {
        "name": "do_below_saturation",
        "variables": ("dissolved_oxygen", "water_temp"),
        "check": _do_within_saturation,
        "message": "dissolved oxygen exceeds temperature-dependent saturation",
    },
)
