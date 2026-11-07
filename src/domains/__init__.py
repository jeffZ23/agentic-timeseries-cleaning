"""Selectable measurement domains.

Each module states what a practitioner knows before seeing data: the variables,
their units, physically possible ranges, detection limits, logger sentinel
codes, and any cross-channel constraints. The cleaning tools are written against
this vocabulary, so moving from one river network to another changes the priors
without touching a detector.

  hydrology   USGS gauges on the Illinois River (src/hydro_fetch.py)
  lro         Logan River Observatory, Utah, with a technician's answer key
              (src/lro_fetch.py, src/lro_load.py)
  generic     any uploaded time series: nothing assumed about the river
"""

from __future__ import annotations

from domains import generic, hydrology, lro

REGISTRY = {"generic": generic, "hydrology": hydrology, "lro": lro}
