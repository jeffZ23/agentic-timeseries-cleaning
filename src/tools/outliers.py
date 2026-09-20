"""Outlier and flatline detection.

`detect_outliers` is the tool where the domain argument lives. A generic
threshold flags every extreme value, which for air quality means deleting real
multi-day pollution episodes -- destroying exactly the signal a scientist
cares about. This tool uses a Hampel filter (robust rolling median + MAD) but
adds an *episode guard*: a run of consecutive high values that is corroborated
by the sensor's neighbours is treated as a genuine regional event, not a fault.

`detect_flatlines` catches stuck sensors, whose readings are individually
plausible and so invisible to any value-threshold method -- only their
repetition betrays them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tools.session import CleaningSession, timed

_MAD_TO_SIGMA = 1.4826  # makes MAD a consistent estimator of sigma for normals


def _hampel(values: np.ndarray, window: int, n_sigma: float):
    """Return (is_outlier, rolling_median) via a centered Hampel filter."""
    s = pd.Series(values)
    med = s.rolling(window, center=True, min_periods=max(3, window // 3)).median()
    mad = (s - med).abs().rolling(
        window, center=True, min_periods=max(3, window // 3)
    ).median()
    sigma = _MAD_TO_SIGMA * mad
    # Guard against zero MAD in flat regions (handled by detect_flatlines).
    sigma = sigma.replace(0.0, np.nan)
    deviation = (s - med).abs() / sigma
    is_outlier = (deviation > n_sigma).fillna(False).to_numpy()
    return is_outlier, med.to_numpy()


@timed
def detect_outliers(
    session: CleaningSession,
    window: int = 25,
    n_sigma: float = 5.0,
    episode_min_run: int = 3,
    episode_corroboration: float = 0.5,
    drop_to_nan: bool = True,
) -> dict:
    """Flag transient spikes with a Hampel filter, preserving real episodes.

    Args:
        window: rolling window (samples) for the robust median/MAD baseline.
        n_sigma: robust z threshold above which a point is a candidate outlier.
        episode_min_run: a candidate belonging to a run of at least this many
            consecutive candidates is considered a possible real event, not a
            transient spike.
        episode_corroboration: if, during such a run, at least this fraction of
            the *other* sensors are also elevated (top-tercile of their own
            distribution) at the same timestamps, the run is spared as a genuine
            regional pollution episode.
        drop_to_nan: replace confirmed spikes with NaN for later imputation.

    Rationale: sensor faults are brief and local; regional haze is sustained and
    spatially coherent. The episode guard encodes that physical distinction,
    which a univariate threshold (e.g. TSci's Curator) cannot express.
    """
    df = session.frame
    session.preserve_original()
    flag = session.ensure_flag("spike")

    # Precompute, per variable and timestamp, whether "many sensors are high",
    # used to corroborate candidate episodes across the network.
    elevated_frac = _network_elevation(df)

    n_candidates = 0
    n_spikes = 0
    n_episode_spared = 0
    n_series_adjusted = 0
    values = df["value"].to_numpy(dtype=float)

    for (sensor, variable), pos in session.groups():
        # Memory may have tightened or loosened this series specifically.
        p = session.detector_params(
            "spike", sensor, variable,
            window=window, n_sigma=n_sigma,
            episode_min_run=episode_min_run,
            episode_corroboration=episode_corroboration,
        )
        if p["n_sigma"] != n_sigma or p["window"] != window:
            n_series_adjusted += 1

        block = values[pos]
        if np.isfinite(block).sum() < p["window"]:
            continue
        candidate, _ = _hampel(block, int(p["window"]), float(p["n_sigma"]))
        n_candidates += int(candidate.sum())

        confirmed = candidate.copy()
        ts = df.iloc[pos]["timestamp"].to_numpy()
        for start, end in _runs(candidate):
            if end - start >= p["episode_min_run"]:
                frac = elevated_frac.get(variable)
                if frac is not None:
                    corr = frac.reindex(pd.DatetimeIndex(ts[start:end])).to_numpy()
                    if np.nanmean(corr) >= p["episode_corroboration"]:
                        confirmed[start:end] = False  # spare the episode
                        n_episode_spared += end - start

        n_spikes += int(confirmed.sum())
        abs_idx = pos[confirmed]
        df.loc[df.index[abs_idx], flag] = True
        if drop_to_nan:
            values[abs_idx] = np.nan

    if drop_to_nan:
        df["value"] = values

    return {
        "window": window,
        "n_sigma": n_sigma,
        "candidates": n_candidates,
        "spikes_confirmed": n_spikes,
        "episode_points_spared": n_episode_spared,
        "series_adjusted_by_memory": n_series_adjusted,
        "converted_to_nan": bool(drop_to_nan),
    }


def _network_elevation(df: pd.DataFrame) -> dict[str, pd.Series]:
    """For each variable: fraction of sensors in their own top tercile per time.

    A high value means "most of the network is elevated right now", the
    signature of a real regional event rather than one sensor misbehaving.
    """
    out: dict[str, pd.Series] = {}
    for variable, block in df.groupby("variable"):
        wide = block.pivot_table(
            index="timestamp", columns="sensor_id", values="value", aggfunc="median"
        )
        thresh = wide.quantile(0.66)
        elevated = wide.gt(thresh, axis=1)
        out[variable] = elevated.mean(axis=1)
    return out


def _runs(mask: np.ndarray):
    """Yield (start, end) half-open index ranges of consecutive True values."""
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return
    breaks = np.where(np.diff(idx) > 1)[0]
    starts = np.r_[idx[0], idx[breaks + 1]]
    ends = np.r_[idx[breaks], idx[-1]] + 1
    yield from zip(starts.tolist(), ends.tolist())


@timed
def detect_flatlines(
    session: CleaningSession,
    min_run: int = 6,
    atol: float = 1e-6,
    drop_to_nan: bool = True,
) -> dict:
    """Flag runs where a sensor repeats (near-)identical values -- a stuck sensor.

    Args:
        min_run: minimum consecutive equal samples to call a flatline.
        atol: absolute tolerance for "equal". Kept near-exact on purpose: a
            stuck sensor repeats its last reading bit-for-bit, whereas a
            genuinely stable period (overnight ozone near the detection floor,
            flat humidity) still fluctuates at the least-significant digit. A
            loose tolerance here flags those real plateaus as faults -- the
            precision trap that a naive constant-run detector falls into.
        drop_to_nan: NaN the flagged run for later imputation.

    Only repetition reveals this fault; the values themselves are in range, so
    no threshold method would catch it.
    """
    df = session.frame
    session.preserve_original()
    flag = session.ensure_flag("flatline")

    n_flat = 0
    n_series_adjusted = 0
    values = df["value"].to_numpy(dtype=float)
    for (sensor, variable), pos in session.groups():
        p = session.detector_params("flatline", sensor, variable, min_run=min_run)
        if p["min_run"] != min_run:
            n_series_adjusted += 1
        block = values[pos]
        # Consecutive equal within a tight absolute tolerance (NaNs break runs).
        equal = np.isclose(
            block[1:], block[:-1], rtol=0.0, atol=atol, equal_nan=False
        )
        equal = np.r_[False, equal]
        for start, end in _runs(equal):
            run_len = end - start + 1  # equal[i] compares i to i-1
            if run_len >= int(p["min_run"]):
                abs_idx = pos[start - 1 : end]
                df.loc[df.index[abs_idx], flag] = True
                if drop_to_nan:
                    values[abs_idx] = np.nan
                n_flat += len(abs_idx)

    if drop_to_nan:
        df["value"] = values

    return {
        "min_run": min_run,
        "flatline_points": n_flat,
        "series_adjusted_by_memory": n_series_adjusted,
        "converted_to_nan": bool(drop_to_nan),
    }
