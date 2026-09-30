"""Compare our flags with USGS's own quality codes for the same readings.

Every USGS instantaneous value carries qualifier codes: A (approved), P
(provisional), e (estimated), Eqp (equipment malfunction), and so on. Before a
record is approved, a USGS hydrographer reviews it, corrects fouling and
calibration drift, and deletes values that cannot be trusted. So on this data:

  * a flag on an approved reading is a disagreement with that review;
  * a reading USGS deleted survives only as a gap;
  * e, Eqp and P mark the few readings USGS itself treats as doubtful.

USGS approval is expert judgement, not ground truth, but it is the only
independent verdict available for real data.

The detectors run with their defaults and no expert memory, so this measures
the detectors themselves.

Usage:
    python src/compare_usgs.py --data data_hydro
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import tools as T
from tools.session import ORIGINAL_VALUE, CleaningSession
from webapp.state import STAGES

KEY = ["timestamp", "sensor_id", "variable"]
GAP = "gap (no USGS value)"

# Most doubtful first: an hour takes the worst status among its 15-minute values.
STATUS_ORDER = ["equipment malfunction", "estimated", "provisional", "other", "approved"]

DETECTORS = {
    "flag_sentinel": "error code",
    "flag_impossible": "impossible",
    "flag_flatline": "stuck",
    "flag_spike": "spike",
    "flag_drift_corrected": "drift",
}


def _status(codes: str) -> str:
    parts = set(codes.split(","))
    if "Eqp" in parts:
        return "equipment malfunction"
    if "e" in parts:
        return "estimated"
    if "P" in parts:
        return "provisional"
    if "A" in parts:
        return "approved"
    return "other"


def hourly_status(path: Path) -> pd.DataFrame:
    """Worst USGS status per hourly cell, labelled the way the hourly resample is."""
    q = pd.read_csv(
        path, parse_dates=["timestamp"],
        dtype={"sensor_id": str, "qualifiers": str}, keep_default_na=False,
    )
    q["timestamp"] = q["timestamp"].dt.floor("h")
    q["status"] = q["qualifiers"].map(_status)
    q["rank"] = q["status"].map(STATUS_ORDER.index)
    return q.sort_values("rank").drop_duplicates(KEY)[KEY + ["status"]]


def run_detectors(data: Path) -> pd.DataFrame:
    session = CleaningSession.from_csv(str(data / "dirty.csv"))
    for name, _ in STAGES:
        getattr(T, name)(session)
    return session.frame


def near_gap(cells: pd.DataFrame, min_gap: int = 2, within: int = 24) -> pd.Series:
    """Is this reading within `within` hours of a gap in the USGS record?

    Only gaps inside a series' reporting period count, and only those of at
    least `min_gap` hours: every series has a one-hour hole at the spring
    daylight-saving change, which says nothing about data quality.
    """
    out = pd.Series(False, index=cells.index)
    kernel = np.ones(2 * within + 1)
    for _, block in cells.sort_values("timestamp").groupby(["sensor_id", "variable"]):
        missing = (block["status"] == GAP).to_numpy()
        valued = np.flatnonzero(~missing)
        if valued.size == 0:
            continue
        gap = np.zeros(missing.size, dtype=bool)
        edges = np.diff(np.r_[0, missing.astype(int), 0])
        for start, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            if end - start >= min_gap and start > valued[0] and end <= valued[-1]:
                gap[start:end] = True
        near = np.convolve(gap, kernel, mode="same") > 0
        out[block.index] = near & ~missing
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data_hydro")
    args = parser.parse_args()
    data = Path(args.data)

    frame = run_detectors(data)
    flags = [c for c in DETECTORS if c in frame.columns]
    cells = frame[KEY + flags].merge(hourly_status(data / "usgs_qualifiers.csv"), on=KEY, how="left")
    cells["status"] = cells["status"].fillna(GAP)
    cells["any"] = cells[flags].any(axis=1)

    # 1. Where our flags fall, by USGS status.
    table = cells.groupby("status")[flags + ["any"]].sum()
    table.insert(0, "hours", cells.groupby("status").size())
    table["% flagged"] = (100 * table["any"] / table["hours"]).round(1)
    order = [s for s in [*STATUS_ORDER, GAP] if s in table.index]
    print("\nOur flags by USGS status (hourly readings)\n")
    print(table.loc[order].rename(columns=DETECTORS).to_string())

    # 2. Which approved readings we disagree with.
    approved = cells[cells["status"] == "approved"]
    by_series = approved.groupby(["sensor_id", "variable"])[flags].sum().astype(int)
    by_series = by_series[by_series.sum(axis=1) > 0].rename(columns=DETECTORS)
    by_series["% of series"] = (
        100 * approved.groupby(["sensor_id", "variable"])["any"].mean()
    ).round(1)
    print("\nFlags on USGS-approved readings, by series\n")
    print(by_series.to_string())

    # 3. How big are the drift corrections next to each series' normal range?
    # USGS has already calibrated approved data, so a large correction here is
    # a large disagreement, not a small one.
    if "flag_drift_corrected" in frame.columns:
        fixed = frame[frame["flag_drift_corrected"] & frame["value"].notna()]
        size = (fixed["value"] - fixed[ORIGINAL_VALUE]).abs()
        size = size.groupby([fixed["sensor_id"], fixed["variable"]]).median()
        q = frame.groupby(["sensor_id", "variable"])[ORIGINAL_VALUE].quantile([0.1, 0.9]).unstack()
        normal = (q[0.9] - q[0.1]).reindex(size.index)
        print("\nDrift corrections: median size vs the series' 10th-90th percentile range\n")
        for (sensor, variable), s in size.items():
            n = normal[(sensor, variable)]
            print(f"  {sensor} {variable:<17} {s:>8.2f} vs {n:>7.1f}  ({s / n:.0%} of normal range)")

    # 4. Do our flags sit next to stretches USGS removed or never recorded?
    cells["near_gap"] = near_gap(cells)
    valued = cells[cells["status"] != GAP]
    base = valued["near_gap"].mean()
    print(f"\nWithin 24 h of a USGS gap (>= 2 h): {base:.1%} of all readings")
    for f in flags:
        hit = valued[valued[f]]
        if len(hit):
            rate = hit["near_gap"].mean()
            print(f"  {DETECTORS[f]:<10} {rate:6.1%} of its {len(hit):,} flags"
                  f"  ({rate / base:.1f}x the base rate)")


if __name__ == "__main__":
    main()
