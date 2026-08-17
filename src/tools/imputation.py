"""impute_gaps -- fill missing values with a gap-length-aware strategy.

Not all gaps deserve the same treatment. A single missing hour is well served
by linear interpolation; a multi-day sensor outage is not -- interpolating
across it invents a straight line through real diurnal structure. This tool
chooses per gap:

  short gaps   -> time-weighted linear interpolation
  long gaps    -> diurnal climatology (hour-of-day x month mean for that
                  series) so the filled stretch keeps its daily shape
  very long    -> optionally left as NaN (better an honest gap than a fiction)

The threshold between short and long is a parameter the agent can reason about
from the profile, not a hard-coded constant.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tools.session import CleaningSession, timed


@timed
def impute_gaps(
    session: CleaningSession,
    short_gap_max: int = 6,
    long_gap_max: int = 24 * 7,
) -> dict:
    """Fill NaN runs; method depends on gap length.

    Args:
        short_gap_max: gaps up to this many samples are linearly interpolated.
        long_gap_max: gaps longer than short_gap_max and up to this are filled
            from the series' diurnal climatology; gaps longer than this are
            left missing.

    Adds a `flag_imputed` marker and records, per gap-length class, how many
    cells were filled versus deliberately left as NaN.
    """
    df = session.frame
    session.preserve_original()
    flag = session.ensure_flag("imputed")

    values = df["value"].to_numpy(dtype=float)
    n_short = n_long = n_left = 0

    for (sensor, variable), pos in session.groups():
        block = pd.Series(values[pos], index=df.iloc[pos]["timestamp"].to_numpy())
        if not block.isna().any():
            continue
        climatology = _diurnal_climatology(block)

        filled = block.copy()
        for start, end in _nan_runs(block.to_numpy()):
            length = end - start
            gap_idx = block.index[start:end]
            if length <= short_gap_max:
                # Linear needs anchors on both sides; interpolate handles edges.
                filled.loc[gap_idx] = (
                    block.interpolate(method="time", limit_area="inside")
                    .loc[gap_idx]
                )
                n_short += length
            elif length <= long_gap_max:
                filled.loc[gap_idx] = climatology.reindex(gap_idx).to_numpy()
                n_long += length
            else:
                n_left += length  # leave as NaN

        newly = filled.notna() & block.isna()
        abs_idx = pos[newly.to_numpy()]
        values[abs_idx] = filled[newly].to_numpy()
        df.loc[df.index[abs_idx], flag] = True

    df["value"] = values

    return {
        "short_gap_max": short_gap_max,
        "long_gap_max": long_gap_max,
        "filled_short_linear": n_short,
        "filled_long_climatology": n_long,
        "left_as_nan": n_left,
        "remaining_missing": int(np.isnan(values).sum()),
    }


def _diurnal_climatology(block: pd.Series) -> pd.Series:
    """Expected value by (month, hour), broadcast back over the series index.

    Captures both seasonal level and daily shape, so a long-gap fill looks like
    a plausible week rather than a flat line.
    """
    idx = pd.DatetimeIndex(block.index)
    frame = pd.DataFrame(
        {"value": block.to_numpy(), "month": idx.month, "hour": idx.hour}
    )
    means = frame.groupby(["month", "hour"])["value"].transform("mean")
    # Fall back to hour-only, then global mean, where a (month,hour) cell is empty.
    means = means.fillna(frame.groupby("hour")["value"].transform("mean"))
    means = means.fillna(frame["value"].mean())
    return pd.Series(means.to_numpy(), index=block.index)


def _nan_runs(values: np.ndarray):
    """Yield (start, end) half-open ranges of consecutive NaNs."""
    mask = np.isnan(values)
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return
    breaks = np.where(np.diff(idx) > 1)[0]
    starts = np.r_[idx[0], idx[breaks + 1]]
    ends = np.r_[idx[breaks], idx[-1]] + 1
    yield from zip(starts.tolist(), ends.tolist())
