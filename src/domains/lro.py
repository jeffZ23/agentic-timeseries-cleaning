"""Logan River Observatory priors: a snow-fed mountain river in northern Utah.

Six aquatic sites run by Utah State University, from the headwaters at Franklin
Basin down Logan Canyon to the valley at Mendon, plus the Blacksmith Fork
tributary. What sets it apart from the Illinois River work:

  * the record carries a technician's verdict on every reading (see
    lro_load.py), so detection can be scored rather than only demonstrated;
  * snowmelt, not rainfall, shapes the year: stage and turbidity peak in
    May-June, and winter brings ice that freezes sensors in place;
  * the dataloggers write their own error codes: -9999 for a missing reading
    and +/-7999 for one outside the sensor's range.
"""

from __future__ import annotations

VARIABLES = [
    "water_temp",
    "spec_conductance",
    "ph",
    "dissolved_oxygen",
    "turbidity",
    "stage",
]
PRIMARY_VARS = ["spec_conductance", "ph", "dissolved_oxygen", "turbidity", "stage"]
ANCILLARY = ["water_temp"]

UNITS = {
    "water_temp": "degC",
    "spec_conductance": "uS/cm",
    "ph": "std",
    "dissolved_oxygen": "mg/L",
    "turbidity": "NTU",
    "stage": "cm",
}

# Physically possible values for this river. Wider than anything the record
# shows when the sensors work, narrow enough to catch the ones that do not
# (pH 0.0 and 90.8, dissolved oxygen 1,572 mg/L are all in the raw data).
VALID_RANGES = {
    "water_temp": (-0.5, 30.0),        # a snow-fed stream never approaches 30 C
    "spec_conductance": (0.0, 2000.0),
    "ph": (4.0, 11.0),                 # natural waters; outside is an instrument fault
    "dissolved_oxygen": (0.0, 25.0),
    "turbidity": (0.0, 4000.0),
    "stage": (0.0, 400.0),             # cm above a local datum
}

DETECTION_LIMITS = {
    "turbidity": 0.1,
    "dissolved_oxygen": 0.1,
    "spec_conductance": 1.0,
}

# Campbell Scientific loggers: -9999 for no reading, +/-7999 for over-range.
SENTINEL_CODES = (-9999.0, 7999.0, -7999.0)

CONSISTENCY_RULES = ()

# Upstream to downstream on the main stem, then the tributary.
LRO_SITES = (
    {"site": "FranklinBasin", "name": "Logan River at Franklin Basin", "position": "headwaters"},
    {"site": "TonyGrove", "name": "Logan River near Tony Grove", "position": "upper canyon"},
    {"site": "WaterLab", "name": "Logan River at the Water Lab", "position": "canyon mouth"},
    {"site": "MainStreet", "name": "Logan River at Main Street", "position": "city"},
    {"site": "Mendon", "name": "Logan River at Mendon Road", "position": "valley"},
    {"site": "BlackSmithFork", "name": "Blacksmith Fork", "position": "tributary"},
)
