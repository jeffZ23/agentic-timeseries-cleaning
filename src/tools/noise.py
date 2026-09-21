"""Noise-burst detection: a *collective* anomaly of variance, not of level.

When a sensor's precision degrades -- a failing laser, condensation on the
optics, a loose connector -- every individual reading stays in range and near
the local median, so neither range validation nor a Hampel filter sees a
fault. What changes is the scatter: hour-to-hour jitter several times larger
than the instrument's normal noise floor, sustained for days.

Method: the high-frequency residual (second difference, which cancels local
trend) has a rolling robust scale (MAD). Compare it with the series' own long-run noise
floor; a sustained ratio above `ratio` is a burst. Real pollution episodes are
excluded the same way `detect_outliers` excludes them -- by asking the rest of
the network: regional weather makes *every* sensor's scatter rise together,
whereas a hardware fault is local to one instrument.

Repair defaults to smoothing rather than deletion: the signal is still present
under the noise, and a rolling median over the burst recovers most of it,
whereas NaN-ing a ten-day span would hand it to climatology imputation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tools.outliers import _MAD_TO_SIGMA, _runs
from tools.session import CleaningSession, timed


def _local_scale(values: np.ndarray, scale_window: int) -> np.ndarray:
    """Rolling robust sigma of the high-frequency residual.

    The residual is the second difference, x[t-1] - 2x[t] + x[t+1], scaled by
    sqrt(6) so that for white noise it has the noise's own sigma. Second
    differences cancel any locally linear trend, which matters: against a
    smoothly rising temperature curve a centred rolling median returns the
    point itself, the residual is exactly zero, and the "noise floor"
    collapses -- every real hour then looks like a burst. Curvature of a
    diurnal cycle leaks in only at A*omega^2/sqrt(6), a few percent of the
    signal amplitude, far below any instrument's noise.
    """
    x = np.asarray(values, dtype=float)
    d2 = np.full_like(x, np.nan)
    d2[1:-1] = np.abs(x[:-2] - 2.0 * x[1:-1] + x[2:]) / np.sqrt(6.0)
    mad = pd.Series(d2).rolling(
        scale_window, center=True, min_periods=max(6, scale_window // 3)
    ).median()
    return (_MAD_TO_SIGMA * mad).to_numpy()


@timed
def detect_noise_bursts(
    session: CleaningSession,
    ratio: float = 3.0,
    min_run: int = 24,
    scale_window: int = 48,
    network_corroboration: float = 0.5,
    repair: str = "smooth",
    floor_window: int = 24 * 60,
    smooth_window: int = 5,
) -> dict:
    """Flag sustained spans where a sensor's scatter far exceeds its own noise floor.

    Args:
        ratio: local robust sigma must exceed the series' noise floor by this
            factor to count. The floor is the median local sigma over the
            whole record, so a sensor is judged against itself.
        min_run: minimum consecutive hours above `ratio` to call a burst.
            Short excursions are left to the spike detector.
        scale_window: hours over which local sigma is estimated.
        network_corroboration: if at least this fraction of the *other*
            sensors also show elevated scatter (ratio/2) at the same hours,
            the span is regional variability, not a fault, and is spared.
        repair: "smooth" replaces the burst with a rolling median of itself,
            "nan" removes it for imputation, "flag" leaves values untouched.
        floor_window: hours of the slow rolling median that defines the
            sensor's normal noise floor (default two months).
        smooth_window: hours of the median used by repair="smooth".

    On synthetic data repair="nan" scores marginally better because the
    climatology that imputation falls back on is exact there; on a real
    archive a smoothed, flagged reading is worth more than an invented one.
    """
    if repair not in ("smooth", "nan", "flag"):
        raise ValueError("repair must be 'smooth', 'nan' or 'flag'")

    df = session.frame
    session.preserve_original()
    flag = session.ensure_flag("noise_burst")
    values = df["value"].to_numpy(dtype=float)

    # Pass 1: local sigma ratio for every series, and per (variable, hour) the
    # share of sensors whose scatter is elevated -- the network's view.
    ratios: dict[tuple[str, str], np.ndarray] = {}
    elevated: dict[str, dict] = {}
    for (sensor, variable), pos in session.groups():
        scale = _local_scale(values[pos], scale_window)
        # The noise floor follows the season: a slow rolling median of local
        # sigma, so winter's naturally rougher PM does not read as a burst
        # against summer's calm. A burst of days barely moves a floor of
        # months. Short records fall back to the whole-series median.
        floor = (
            pd.Series(scale)
            .rolling(floor_window, center=True, min_periods=max(scale_window, floor_window // 6))
            .median()
            .to_numpy()
        )
        global_floor = np.nanmedian(scale)
        if not np.isfinite(global_floor) or global_floor <= 0:
            continue
        floor = np.where(np.isfinite(floor) & (floor > 0), floor, global_floor)
        r = scale / floor
        ratios[(sensor, variable)] = r
        ts = df["timestamp"].to_numpy()[pos]
        e = elevated.setdefault(variable, {"n": {}, "hi": {}})
        for t, rv in zip(ts, r):
            if not np.isfinite(rv):
                continue
            e["n"][t] = e["n"].get(t, 0) + 1
            if rv > ratio / 2:
                e["hi"][t] = e["hi"].get(t, 0) + 1

    # Pass 2: sustained runs, minus those the network corroborates.
    n_flagged = n_spared = n_bursts = 0
    n_series_adjusted = 0
    for (sensor, variable), pos in session.groups():
        p = session.detector_params("noise_burst", sensor, variable, ratio=ratio, min_run=min_run)
        if p["ratio"] != ratio or p["min_run"] != min_run:
            n_series_adjusted += 1
        r = ratios.get((sensor, variable))
        if r is None:
            continue
        ts = df["timestamp"].to_numpy()[pos]
        e = elevated[variable]
        above = np.nan_to_num(r, nan=0.0) > p["ratio"]
        for start, end in _runs(above):
            if end - start < int(p["min_run"]):
                continue
            # Fraction of OTHER sensors elevated over this span.
            others_hi = others_n = 0
            for t, rv in zip(ts[start:end], r[start:end]):
                n_t = e["n"].get(t, 0) - 1
                if n_t <= 0:
                    continue
                others_n += n_t
                others_hi += e["hi"].get(t, 0) - (1 if rv > ratio / 2 else 0)
            if others_n and others_hi / others_n >= network_corroboration:
                n_spared += end - start
                continue
            idx = pos[start:end]
            df.loc[df.index[idx], flag] = True
            n_flagged += len(idx)
            n_bursts += 1
            if repair == "nan":
                values[idx] = np.nan
            elif repair == "smooth":
                # A short centred median roughly halves the scatter while
                # keeping the diurnal shape; wider windows trade noise for
                # bias on curved signals. NaN-aware over earlier removals.
                seg = pd.Series(values[idx])
                values[idx] = seg.rolling(smooth_window, center=True, min_periods=2).median().to_numpy()

    if repair != "flag":
        df["value"] = values

    return {
        "ratio": ratio,
        "min_run": min_run,
        "floor_window": floor_window,
        "bursts_found": n_bursts,
        "noise_burst_points": n_flagged,
        "points_spared_by_network": n_spared,
        "series_adjusted_by_memory": n_series_adjusted,
        "repair": repair,
    }
