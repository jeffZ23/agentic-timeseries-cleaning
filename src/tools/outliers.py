"""Outlier and flatline detection.

`detect_outliers` is the tool where the domain argument lives. A generic
threshold flags every extreme value, which for a river means deleting real
storm and snowmelt peaks -- destroying exactly the signal a hydrologist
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


def _reporting_step(values: np.ndarray) -> float | None:
    """Smallest change this instrument reports, estimated from the data."""
    finite = values[np.isfinite(values)]
    if finite.size < 50:
        return None
    gaps = np.diff(np.unique(finite))
    gaps = gaps[gaps > 1e-9]
    return float(np.median(gaps)) if gaps.size else None


def _sigma_floor(values: np.ndarray) -> float | None:
    """The smallest spread a spike should be measured against.

    The series' typical hour-to-hour change (standard deviation of hourly
    differences, trimmed to the 1st-99th percentile so the spikes being hunted
    cannot inflate it), and never less than one reporting step.

    One reporting step alone is too small a floor: it turned previously skipped
    flat windows into hypersensitive ones, and a river rising 0.05 ft in an hour
    -- five steps, and entirely normal -- was flagged. Compared on the golden
    set (which has ground truth), this floor raised spike precision from 0.56 to
    0.70 at unchanged recall, and cut flags on the real Illinois River record
    from 1,594 to 730.
    """
    finite = values[np.isfinite(values)]
    if finite.size < 50:
        return None
    step = _reporting_step(values) or 0.0
    d = np.abs(np.diff(finite))
    lo, hi = np.percentile(d, [1, 99])
    core = d[(d >= lo) & (d <= hi)]
    typical = float(core.std()) if core.size else 0.0
    floor = max(step, typical)
    return floor if floor > 1e-9 else None


def _hampel(values: np.ndarray, window: int, n_sigma: float):
    """Return (is_outlier, rolling_median) via a centered Hampel filter."""
    s = pd.Series(values)
    med = s.rolling(window, center=True, min_periods=max(3, window // 3)).median()
    mad = (s - med).abs().rolling(
        window, center=True, min_periods=max(3, window // 3)
    ).median()
    sigma = _MAD_TO_SIGMA * mad

    # Floor the spread at the series' typical hour-to-hour change. A local
    # spread below that is an artefact of quantisation on a calm stretch, not
    # a measurement of how variable the channel is. On calm stretches of real Illinois River data more than half
    # of a 25-hour window is identical, the MAD collapses, and one reporting
    # step above the median scored z = 9.5e12 -- a "sudden jump" of 0.025 mg/L.
    #
    # The earlier guard, `replace(0.0, nan)`, never fired: rolling-median
    # arithmetic leaves ~1e-15 rather than an exact zero. Flooring is correct
    # where that guard was only ever lucky.
    floor = _sigma_floor(values)
    if floor is not None:
        sigma = sigma.clip(lower=floor)
    sigma = sigma.where(sigma > 1e-9)
    deviation = (s - med).abs() / sigma
    is_outlier = (deviation > n_sigma).fillna(False).to_numpy()
    return is_outlier, med.to_numpy(), deviation.to_numpy()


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
            regional event, such as a storm or snowmelt peak.
        drop_to_nan: set confirmed spikes aside as NaN (original kept in value_original).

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
    spike_z = np.full(len(df), np.nan)
    spike_med = np.full(len(df), np.nan)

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
        candidate, local_med, deviation = _hampel(block, int(p["window"]), float(p["n_sigma"]))
        # Keep the detector's own numbers so the review card can show the
        # evidence that actually raised the flag, not a separately computed
        # approximation that may contradict it.
        spike_z[pos] = deviation
        spike_med[pos] = local_med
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
    df["spike_z"] = spike_z
    df["spike_local_median"] = spike_med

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


def _chance_run_length(values: np.ndarray, tolerate: float = 1.0) -> int | None:
    """Longest flat run this instrument produces by chance, at its own tie rate.

    Coarse quantisation makes consecutive readings repeat: on real Illinois
    River data 32-44% of successive dissolved-oxygen and water-temperature
    readings are exactly equal, because the instrument reports to 0.1 mg/L and
    the river changes more slowly than that. Runs of six identical values are
    then completely unremarkable -- judging every channel by one fixed run
    length produced 8,748 false flatline candidates, more than every other
    detector combined.

    Treating consecutive ties as roughly independent with probability p, a run
    of length L occurs about n * p**(L-1) times in n samples. Solving for the L
    at which fewer than `tolerate` runs are expected by chance gives a
    threshold matched to this instrument's actual behaviour. A genuinely stuck
    sensor sits far above it.
    """
    finite = values[np.isfinite(values)]
    if finite.size < 200:
        return None
    ties = np.isclose(finite[1:], finite[:-1], rtol=0.0, atol=1e-9)
    p = float(ties.mean())
    if p <= 0.01:
        return None          # essentially never repeats; the default is fine
    if p >= 0.98:
        return None          # constant series; a threshold cannot help here
    n = float(finite.size)
    import math
    length = math.log(max(tolerate, 1e-6) / n) / math.log(p) + 1.0
    return int(math.ceil(length))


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
            genuinely stable period (low-flow nights, water near freezing)
            still fluctuates at the least-significant digit. A
            loose tolerance here flags those real plateaus as faults -- the
            precision trap that a naive constant-run detector falls into.
        drop_to_nan: set the flagged run aside as NaN (original kept).

    Only repetition reveals this fault; the values themselves are in range, so
    no threshold method would catch it.
    """
    df = session.frame
    session.preserve_original()
    flag = session.ensure_flag("flatline")

    n_flat = 0
    n_series_adjusted = 0
    n_resolution_scaled = 0
    values = df["value"].to_numpy(dtype=float)
    for (sensor, variable), pos in session.groups():
        p = session.detector_params("flatline", sensor, variable, min_run=min_run)
        if p["min_run"] != min_run:
            n_series_adjusted += 1
        block = values[pos]

        # Scale the run threshold by the instrument's reporting resolution.
        # A coarsely quantised channel repeats values as a matter of course:
        # dissolved oxygen reported to 0.1 mg/L sits on the same number for
        # hours on a calm night, and that is the instrument working correctly.
        # Judging it by the same run length as a finely resolved channel
        # produced 8,748 false flatline candidates on real Illinois River data
        # -- more than every other detector combined.
        effective_min_run = int(p["min_run"])
        chance = _chance_run_length(block)
        if chance is not None and chance > effective_min_run:
            effective_min_run = chance
            n_resolution_scaled += 1
        # Consecutive equal within a tight absolute tolerance (NaNs break runs).
        equal = np.isclose(
            block[1:], block[:-1], rtol=0.0, atol=atol, equal_nan=False
        )
        equal = np.r_[False, equal]
        for start, end in _runs(equal):
            run_len = end - start + 1  # equal[i] compares i to i-1
            if run_len >= effective_min_run:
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
        "series_resolution_scaled": n_resolution_scaled,
        "converted_to_nan": bool(drop_to_nan),
    }
