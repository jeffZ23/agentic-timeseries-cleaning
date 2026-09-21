"""Air-quality domain knowledge, shared by every layer.

This module holds what a practising air-quality scientist knows *before* seeing
any data: which variables exist, their units, their physically possible ranges,
typical sensor detection limits, and the error codes data loggers emit.

It exists to keep the dependency arrows pointing the right way. The cleaning
tools legitimately need this knowledge (a validator must know that a negative
PM2.5 is impossible and that -999 is an error code), but they must **not**
import it from `defects.py`, the module that fabricates the benchmark's
corruption. Depending on the corruption engine would couple the tools to the
synthetic benchmark -- so they could not run on real archives -- and would
invite the fair question of whether the cleaner is reading the answer key.

Layering:

    domain.py            <- priors only; imports nothing from this project
      ^      ^      ^
      |      |      |
  signals  defects  tools/    each imports domain, never each other's internals

Nothing here is derived from how defects are injected. These constants would be
identical if the data came from a real sensor network.
"""

from __future__ import annotations

# Variables the project handles, in canonical output order.
POLLUTANTS = ["pm25", "pm10", "no2", "o3"]
METEOROLOGY = ["temperature", "humidity"]
VARIABLES = POLLUTANTS + METEOROLOGY

UNITS = {
    "pm25": "ug/m3",
    "pm10": "ug/m3",
    "no2": "ppb",
    "o3": "ppb",
    "temperature": "degC",
    "humidity": "percent",
}

# Physically possible ranges. A reading outside these is an instrument fault,
# not an extreme measurement: negative mass concentrations cannot occur, and
# the upper bounds sit above the worst values ever recorded at surface sites.
VALID_RANGES = {
    "pm25": (0.0, 500.0),          # ug/m3
    "pm10": (0.0, 600.0),          # ug/m3
    "no2": (0.0, 200.0),           # ppb
    "o3": (0.0, 200.0),            # ppb
    "temperature": (-40.0, 50.0),  # degrees C
    "humidity": (0.0, 100.0),      # percent
}

# Approximate lower detection limits for typical low-cost sensors. Real
# instruments report small positive noise near their floor rather than exact
# zeros, which matters because runs of identical zeros are indistinguishable
# from a stuck sensor.
DETECTION_LIMITS = {
    "pm25": 0.8,
    "pm10": 2.0,
    "no2": 0.5,
    "o3": 1.5,
}

# Sentinel values data loggers write in place of a reading when a sensor fails.
# These are an industry convention (not an artifact of this benchmark); the
# hazard is that they are numerically valid floats, so a pipeline that does not
# convert them to NaN will silently average them into its statistics.
SENTINEL_CODES = (-999.0, 9999.0, -9999.0)


# Physical relations between variables measured by the same instrument at the
# same hour: (lower, upper) meaning lower <= upper. PM2.5 is by definition the
# fine fraction of PM10, so a monitor reporting more fine than total particles
# has a fault in one channel. Only hard identities belong here; statistical
# tendencies (NO2 vs O3 anticorrelation) do not.
CONSISTENCY_RULES = (
    ("pm25", "pm10"),
)
