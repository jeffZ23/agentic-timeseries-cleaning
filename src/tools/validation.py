"""validate_ranges -- physical plausibility and sentinel-code screening.

Marks two kinds of fault and sets the reading aside: logger error codes
(-9999, 7999, ...) that were never converted, and physically impossible values
(negative turbidity, pH 90).

This is the cheapest, highest-precision cleaning step: it uses only per-variable
prior knowledge (valid ranges, known error codes), so it should run early. It
flags rather than silently drops, and copies originals aside first.
"""

from __future__ import annotations

import numpy as np

import domain
from tools.session import CleaningSession, timed


@timed
def validate_ranges(
    session: CleaningSession, drop_to_nan: bool = True, tol: float = 0.0
) -> dict:
    """Flag sentinel codes and out-of-range values; optionally NaN them.

    Args:
        drop_to_nan: if True, replace offending values with NaN (the original
            is kept in `value_original`). If False, only set flags.
        tol: fractional tolerance on the valid range, so values a hair outside a
            hard bound are not treated as faults. Applied as range widened by
            tol * span.

    Uses the active domain's `VALID_RANGES` and `SENTINEL_CODES` (domain.py).
    """
    df = session.frame
    session.preserve_original()
    flag_sentinel = session.ensure_flag("sentinel")
    flag_range = session.ensure_flag("impossible")

    sentinels = np.array(domain.SENTINEL_CODES, dtype=float)
    values = df["value"].to_numpy(dtype=float)

    n_sentinel = 0
    n_range = 0
    per_variable: dict[str, dict] = {}

    for variable, (low, high) in domain.VALID_RANGES.items():
        mask_var = (df["variable"] == variable).to_numpy()
        if not mask_var.any():
            continue
        span = high - low
        lo = low - tol * span
        hi = high + tol * span

        v = values[mask_var]
        is_sentinel = np.isin(v, sentinels)
        # Out of range, but do not double-count sentinels as range violations.
        is_range = (~is_sentinel) & np.isfinite(v) & ((v < lo) | (v > hi))

        idx = np.where(mask_var)[0]
        df.loc[df.index[idx[is_sentinel]], flag_sentinel] = True
        df.loc[df.index[idx[is_range]], flag_range] = True

        if drop_to_nan:
            values[idx[is_sentinel | is_range]] = np.nan

        n_sentinel += int(is_sentinel.sum())
        n_range += int(is_range.sum())
        per_variable[variable] = {
            "sentinel": int(is_sentinel.sum()),
            "out_of_range": int(is_range.sum()),
        }

    # A measurement the domain sets no limits for can still carry error codes.
    for variable in df["variable"].unique():
        if variable in domain.VALID_RANGES:
            continue
        idx = np.where((df["variable"] == variable).to_numpy())[0]
        is_sentinel = np.isin(values[idx], sentinels)
        df.loc[df.index[idx[is_sentinel]], flag_sentinel] = True
        if drop_to_nan:
            values[idx[is_sentinel]] = np.nan
        n_sentinel += int(is_sentinel.sum())
        per_variable[variable] = {"sentinel": int(is_sentinel.sum()), "out_of_range": 0}

    if drop_to_nan:
        df["value"] = values

    return {
        "sentinels_found": n_sentinel,
        "out_of_range_found": n_range,
        "converted_to_nan": bool(drop_to_nan),
        "by_variable": {k: v for k, v in per_variable.items() if v["sentinel"] or v["out_of_range"]},
    }
