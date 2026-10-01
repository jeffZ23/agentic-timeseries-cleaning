"""Hydrology domain priors: river gauge networks.

What a hydrologist knows before seeing any data, for USGS gauges on the
Illinois River. Two facts shape anomaly detection here:

  * A river network is *longitudinal*: gauges far apart, with tributaries
    joining between them, often share little signal. On the 2024 record,
    day-scale changes track the other gauges closely only for water
    temperature (r 0.65-0.77); for stage, turbidity, conductance and dissolved
    oxygen agreement is 0.03-0.37, because local inflow dominates. Evidence
    from other stations is therefore gated on measured agreement
    (review/peers.py), never assumed.
  * A real storm peak looks exactly like a spike and must be preserved, so a
    sustained rise that other stations share is treated as an event, not a
    fault.
"""

from __future__ import annotations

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

# Channels that carry the water-quality signal.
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
