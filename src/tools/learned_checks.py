"""Extra checks, designed from the faults the built-in checks miss.

The five built-in checks catch spikes, stuck sensors, error codes and
impossible values. Technicians fix more than that: ice periods, an oxygen
sensor whose daily rise and fall flattens as it fouls, a sensor reading high
for days before it is cleaned. This module is the menu extra checks are built
from -- a fixed set of check types, each a plain condition on one piece of a
reading's evidence with a bounded setting -- and the code that runs them.

A menu rather than free-form code keeps every check readable and auditable:
"flag water level more than 8 typical spreads from its one-week normal for at
least 6 hours in a row, December to March, at Tony Grove" says exactly what it
does, and nothing outside the menu can run.

Checks are designed by review/check_agent.py (by Claude, or by a plain search
over the same menu) and stored as JSON with their track record.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from domain import SENTINEL_CODES, UNITS, VALID_RANGES
from tools.session import ORIGINAL_VALUE, CleaningSession

# --------------------------------------------------------------------------
# Evidence for every reading
# --------------------------------------------------------------------------

FEATURES = {
    "dev_day": "distance from its 1-day normal, in typical spreads",
    "dev_week": "distance from its 1-week normal, in typical spreads",
    "jump": "change since the previous hour, in typical hourly changes",
    "still_hours": "hours in a row the sensor repeated exactly this value",
    "daily_cycle": "size of its daily rise and fall over 3 days, relative to usual (1 = usual)",
    "away_from_others": "how far it departs from the other stations, in typical spreads",
    "water_temp_here": "water temperature at the same station and hour, deg C",
    "value": "the reading itself",
}


def _scale(x: pd.Series, floor: float) -> float:
    m = float(np.nanmedian(x)) if x.notna().any() else 0.0
    return max(m, floor)


def _run_lengths(values: np.ndarray) -> np.ndarray:
    """For each reading, the length of the run of identical values it sits in."""
    out = np.zeros(values.size)
    finite = np.isfinite(values)
    same = np.r_[False, finite[1:] & finite[:-1] & np.isclose(values[1:], values[:-1], rtol=0, atol=1e-9)]
    starts = np.flatnonzero(~same)
    ends = np.r_[starts[1:], values.size]
    for a, b in zip(starts, ends):
        out[a:b] = b - a
    out[~finite] = np.nan
    return out


def reading_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Evidence for every reading, aligned to `frame`'s rows.

    Computed from the original values with logger error codes and impossible
    values set aside, so a -9999 cannot define the "normal" others are judged
    against. Assumes the hourly grid `standardize_timeline` produces.
    """
    col = ORIGINAL_VALUE if ORIGINAL_VALUE in frame.columns else "value"
    raw = frame[col].astype(float)
    bad = raw.isin(SENTINEL_CODES)
    for variable, (lo, hi) in VALID_RANGES.items():
        m = frame["variable"] == variable
        bad |= m & ((raw < lo) | (raw > hi))
    plausible = raw.where(~bad)

    feats = pd.DataFrame(index=frame.index)
    feats["month"] = frame["timestamp"].dt.month
    feats["value"] = plausible
    for name in ("dev_day", "dev_week", "jump", "still_hours", "daily_cycle", "away_from_others"):
        feats[name] = np.nan

    peers = (frame.assign(v=plausible)
             .pivot_table(index="timestamp", columns=["variable", "sensor_id"], values="v", aggfunc="first"))

    for (sensor, variable), idx in frame.groupby(["sensor_id", "variable"], sort=False).groups.items():
        block = frame.loc[idx].sort_values("timestamp")
        v = plausible.loc[block.index]
        arr = v.to_numpy()
        gaps = np.diff(np.unique(arr[np.isfinite(arr)]))
        step = float(np.median(gaps[gaps > 1e-9])) if (gaps > 1e-9).any() else 1e-6

        dev_d = (v - v.rolling(25, center=True, min_periods=6).median()).abs()
        dev_w = (v - v.rolling(169, center=True, min_periods=24).median()).abs()
        diff = v.diff().abs()
        rng = v.rolling(25, center=True, min_periods=12).max() - v.rolling(25, center=True, min_periods=12).min()
        cyc = rng.rolling(73, center=True, min_periods=24).mean()

        feats.loc[block.index, "dev_day"] = (dev_d / _scale(dev_d, step)).to_numpy()
        feats.loc[block.index, "dev_week"] = (dev_w / _scale(dev_w, step)).to_numpy()
        feats.loc[block.index, "jump"] = (diff / _scale(diff[diff > 0], step)).to_numpy()
        feats.loc[block.index, "still_hours"] = _run_lengths(arr)
        feats.loc[block.index, "daily_cycle"] = (cyc / _scale(rng, step)).to_numpy()

        others = [c for c in peers.columns if c[0] == variable and c[1] != sensor]
        if others:
            ref = peers[others].median(axis=1).reindex(block["timestamp"]).to_numpy()
            d = pd.Series(arr - ref, index=block.index)
            away = (d - d.rolling(169, center=True, min_periods=24).median()).abs()
            feats.loc[block.index, "away_from_others"] = (away / _scale(away, step)).to_numpy()

    # Water temperature at the same station and hour, for ice and similar checks.
    temp = frame[frame["variable"] == "water_temp"].assign(t=plausible)[["timestamp", "sensor_id", "t"]]
    temp = temp.drop_duplicates(["timestamp", "sensor_id"])
    feats["water_temp_here"] = (frame[["timestamp", "sensor_id"]]
                                .merge(temp, on=["timestamp", "sensor_id"], how="left")["t"].to_numpy())
    return feats


# --------------------------------------------------------------------------
# The menu
# --------------------------------------------------------------------------

def _value_bounds(variable: str) -> tuple[float, float]:
    lo, hi = VALID_RANGES.get(variable, (-1e9, 1e9))
    return float(lo), float(hi)


# type -> (feature, comparison, (lowest, highest) setting, what it says)
CHECK_TYPES = {
    "far_from_day_normal": ("dev_day", ">=", (3.0, 60.0),
                            "sits more than {k} typical spreads from its 1-day normal"),
    "far_from_week_normal": ("dev_week", ">=", (2.0, 60.0),
                             "sits more than {k} typical spreads from its 1-week normal"),
    "sudden_jump": ("jump", ">=", (3.0, 200.0),
                    "changes more than {k} times its typical hourly change in one hour"),
    "stuck": ("still_hours", ">=", (2.0, 336.0),
              "repeats exactly the same value for at least {k} hours"),
    "daily_cycle_lost": ("daily_cycle", "<=", (0.02, 0.8),
                         "loses its daily rise and fall (below {k} of the usual size)"),
    "away_from_others": ("away_from_others", ">=", (2.0, 60.0),
                         "departs from the other stations by more than {k} typical spreads"),
    "below": ("value", "<=", None, "is at or below {k} {unit}"),
    "above": ("value", ">=", None, "is at or above {k} {unit}"),
    "near_freezing": ("water_temp_here", "<=", (-0.5, 3.0),
                      "is measured while the water at this station is at or below {k} C"),
}

MAX_MIN_HOURS = 336


def validate_check(check: dict, sites: set[str]) -> tuple[bool, str]:
    """Is this check on the menu, with settings inside their bounds?"""
    kind = check.get("type")
    if kind not in CHECK_TYPES:
        return False, f"unknown check type {kind!r}"
    variable = check.get("variable")
    if variable not in VALID_RANGES:
        return False, f"unknown measurement {variable!r}"
    try:
        k = float(check["k"])
    except (KeyError, TypeError, ValueError):
        return False, "setting k must be a number"
    bounds = CHECK_TYPES[kind][2] or _value_bounds(variable)
    if not bounds[0] <= k <= bounds[1]:
        return False, f"k={k} outside {bounds}"
    h = check.get("min_hours", 1)
    if not isinstance(h, (int, float)) or not 1 <= h <= MAX_MIN_HOURS:
        return False, f"min_hours={h} outside 1-{MAX_MIN_HOURS}"
    if check.get("sites") and not set(check["sites"]) <= sites:
        return False, f"unknown stations {sorted(set(check['sites']) - sites)}"
    if check.get("months") and not all(isinstance(m, int) and 1 <= m <= 12 for m in check["months"]):
        return False, "months must be integers 1-12"
    return True, ""


def describe(check: dict) -> str:
    feature, _, _, says = CHECK_TYPES[check["type"]]
    unit = _unit(check["variable"])
    text = f"{check['variable'].replace('_', ' ')} {says.format(k=_fmt(check['k']), unit=unit)}"
    if check.get("min_hours", 1) > 1:
        text += f", for at least {int(check['min_hours'])} hours in a row"
    if check.get("months"):
        text += ", in months " + ",".join(str(m) for m in check["months"])
    if check.get("sites"):
        text += ", at " + ", ".join(check["sites"])
    return text


def _unit(variable: str) -> str:
    unit = UNITS.get(variable, "")
    return "" if unit == "std" else unit          # pH has no unit to print


def _fmt(x) -> str:
    return f"{x:g}"


def apply_check(check: dict, frame: pd.DataFrame, feats: pd.DataFrame) -> np.ndarray:
    """The readings this check flags, as a boolean array aligned to `frame`."""
    feature, op, _, _ = CHECK_TYPES[check["type"]]
    x = feats[feature].to_numpy(dtype=float)
    k = float(check["k"])
    with np.errstate(invalid="ignore"):
        hit = (x >= k) if op == ">=" else (x <= k)
    hit &= np.isfinite(x)
    hit &= (frame["variable"] == check["variable"]).to_numpy()
    if check.get("sites"):
        hit &= frame["sensor_id"].isin(check["sites"]).to_numpy()
    if check.get("months"):
        hit &= feats["month"].isin(check["months"]).to_numpy()
    h = int(check.get("min_hours", 1))
    if h > 1 and hit.any():
        hit = _sustained(hit, frame, h)
    return hit


def _sustained(hit: np.ndarray, frame: pd.DataFrame, hours: int) -> np.ndarray:
    """Keep only runs of at least `hours` consecutive hits within one series."""
    series = (frame["sensor_id"].astype(str) + "|" + frame["variable"].astype(str)).to_numpy()
    order = np.lexsort((frame["timestamp"].to_numpy(), series))
    h_sorted = hit[order]
    s_sorted = series[order]
    boundary = np.r_[True, s_sorted[1:] != s_sorted[:-1]]
    start = h_sorted & (boundary | ~np.r_[False, h_sorted[:-1]])
    run_id = np.cumsum(start) * h_sorted
    counts = np.bincount(run_id)
    keep_sorted = h_sorted & (counts[run_id] >= hours)
    keep = np.zeros_like(hit)
    keep[order] = keep_sorted
    return keep


# --------------------------------------------------------------------------
# Running accepted checks as a detection stage
# --------------------------------------------------------------------------

def load_checks(directory: Path | str) -> list[dict]:
    d = Path(directory)
    return [json.loads(p.read_text()) for p in sorted(d.glob("*.json"))] if d.exists() else []


def apply_learned_checks(session: CleaningSession, checks: list[dict]) -> dict:
    """Flag readings with the accepted extra checks; originals are kept.

    Each flagged reading records which check raised it (the one with the best
    track record, if several did), so the review card can say so.
    """
    df = session.frame
    session.preserve_original()
    flag = session.ensure_flag("learned")
    feats = reading_features(df)
    which = np.full(len(df), "", dtype=object)
    best = np.zeros(len(df))
    counts = {}
    for check in checks:
        hit = apply_check(check, df, feats)
        precision = float((check.get("track_record") or {}).get("precision", 0.5))
        better = hit & (precision > best)
        which[better] = check["id"]
        best[better] = precision
        counts[check["id"]] = int(hit.sum())
    df[flag] = which != ""
    df["learned_check"] = which
    session.learned_checks = {c["id"]: c for c in checks}
    return {"checks": len(checks), "flagged": int((which != "").sum()), "by_check": counts}
