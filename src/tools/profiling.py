"""profile_data -- reconnaissance the agent runs first.

Returns a compact statistical portrait of every (sensor, variable) series plus
network-level red flags, so the agent can reason about *which* cleaning tools
are warranted before touching the data. Purely diagnostic: never mutates.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from domain import SENTINEL_CODES, VALID_RANGES
from tools.session import CleaningSession, timed


@timed
def profile_data(session: CleaningSession, max_series_reported: int = 24) -> dict:
    """Profile the working panel: per-series stats and network-level red flags.

    Reports, per (sensor, variable): count, missing fraction, min/max/mean/std,
    how far outside the physical valid range the extremes fall, count of
    sentinel codes, and a crude regularity check on the timestamp grid. Also
    flags structural problems (duplicate keys, off-grid timestamps) that the
    agent should resolve before any value-level cleaning.

    Args:
        max_series_reported: cap the per-series list so the summary stays small
            for the model context; the aggregate counts always cover everything.
    """
    df = session.frame
    sentinels = set(SENTINEL_CODES)

    # -- structural checks (whole table) ------------------------------------
    dup_keys = int(
        df.duplicated(subset=["timestamp", "sensor_id", "variable"]).sum()
    )
    off_grid = int((df["timestamp"].dt.minute != 0).sum() + (df["timestamp"].dt.second != 0).sum())
    out_of_order = 0
    for _, pos in session.groups():
        ts = df.iloc[pos]["timestamp"].to_numpy()
        # `pos` is already time-sorted; compare against the frame's native order.
        native = np.sort(pos)
        if not np.array_equal(pos, native):
            out_of_order += int((pos != native).sum())

    # -- per-series statistics ----------------------------------------------
    series_stats: list[dict] = []
    n_series = 0
    total_missing = 0
    total_cells = 0
    for (sensor, variable), pos in session.groups():
        block = df.iloc[pos]["value"].to_numpy(dtype=float)
        n_series += 1
        n = len(block)
        missing = int(np.isnan(block).sum())
        total_missing += missing
        total_cells += n
        finite = block[np.isfinite(block)]
        low, high = VALID_RANGES.get(variable, (-np.inf, np.inf))
        stat = {
            "sensor_id": sensor,
            "variable": variable,
            "n": n,
            "missing_frac": round(missing / n, 4) if n else None,
            "min": _round(np.nanmin(block) if finite.size else np.nan),
            "max": _round(np.nanmax(block) if finite.size else np.nan),
            "mean": _round(np.nanmean(block) if finite.size else np.nan),
            "std": _round(np.nanstd(block) if finite.size else np.nan),
            "n_below_range": int((finite < low).sum()),
            "n_above_range": int((finite > high).sum()),
            "n_sentinel": int(np.isin(finite, list(sentinels)).sum()),
        }
        series_stats.append(stat)

    # Surface the most damaged series first, since those drive the agent's plan.
    series_stats.sort(
        key=lambda s: (
            (s["missing_frac"] or 0)
            + 0.001 * (s["n_below_range"] + s["n_above_range"] + s["n_sentinel"])
        ),
        reverse=True,
    )

    return {
        "n_rows": int(len(df)),
        "n_sensors": int(df["sensor_id"].nunique()),
        "n_variables": int(df["variable"].nunique()),
        "n_series": n_series,
        "time_range": [str(df["timestamp"].min()), str(df["timestamp"].max())],
        "structural": {
            "duplicate_keys": dup_keys,
            "off_grid_timestamps": off_grid,
            "out_of_order_rows": out_of_order,
        },
        "missing": {
            "total_missing_cells": total_missing,
            "overall_missing_frac": round(total_missing / total_cells, 4)
            if total_cells
            else None,
        },
        "series": series_stats[:max_series_reported],
        "series_truncated": max(0, len(series_stats) - max_series_reported),
    }


def _round(x: float, nd: int = 3):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    return round(float(x), nd)
