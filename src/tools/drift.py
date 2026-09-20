"""correct_drift -- cross-sensor calibration correction.

Drift is invisible in any single reading: a sensor that slowly reads 30% high,
or jumps after a recalibration, produces individually plausible values. The
fault only shows up as a *relative* change against sensors measuring the same
regional signal. This tool compares each sensor to a robust network reference
built from its peers, then removes slow (linear) drift and abrupt (step)
offsets from the residual.

This is the clearest illustration of why multivariate, multi-sensor framing
matters -- the correction is structurally impossible for a univariate agent.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tools.session import CleaningSession, timed


@timed
def correct_drift(
    session: CleaningSession,
    min_offset: float = 2.0,
    step_min_segment: int = 24 * 5,
    step_snr: float = 4.0,
    trend_snr: float = 4.0,
) -> dict:
    """Estimate and remove per-sensor drift relative to the network reference.

    Args:
        min_offset: minimum absolute correction (in the variable's units) worth
            applying; smaller estimates are treated as noise and left alone.
        step_min_segment: minimum samples on each side of a detected change
            point for it to count as a recalibration step (via CUSUM).
        step_snr: a step is only corrected if its magnitude exceeds this many
            robust standard deviations of the residual -- the guard that stops
            healthy sensors, whose residual wanders naturally, being "fixed".
        trend_snr: analogous signal-to-noise gate for the slow linear drift
            component (total drift over the record vs residual noise).

    Method, per (sensor, variable):
      1. Build a leave-one-out network reference = median of the *other*
         sensors of the same variable at each timestamp.
      2. residual = sensor - reference. A healthy sensor has a flat, near-zero
         residual; drift shows up as slope, recalibration as a level shift.
      3. Detect the largest level shift (CUSUM). Correct it only if it clears
         both `min_offset` and `step_snr` (this also repairs unit switches,
         which read as a large sustained offset).
      4. On the de-stepped residual, fit a robust line; remove the slow drift
         only if the total drift clears `min_offset` and `trend_snr`.
    A series that trips neither gate is left completely untouched. Corrections
    are applied to `value`; originals are preserved beforehand.
    """
    df = session.frame
    session.preserve_original()
    flag = session.ensure_flag("drift_corrected")

    corrections: list[dict] = []
    n_series_adjusted = 0
    values = df["value"].to_numpy(dtype=float)

    for variable, vblock in df.groupby("variable"):
        wide = vblock.pivot_table(
            index="timestamp", columns="sensor_id", values="value", aggfunc="median"
        ).sort_index()
        sensors = list(wide.columns)
        if len(sensors) < 3:
            continue  # need peers to form a reference

        # Two-pass reference. A plain median of peers is contaminated when
        # several sensors drift at once (a drifting sensor pulls the reference,
        # making healthy neighbours look drifted and hiding the real culprits).
        # Pass 1 flags likely drifters with a loose gate; pass 2 rebuilds the
        # reference from only the sensors that looked stable.
        drift_score = {}
        for sensor in sensors:
            resid = _residual(wide, sensor, sensors)
            if resid is None:
                drift_score[sensor] = np.inf
                continue
            noise = max(_robust_scale(np.diff(resid[np.isfinite(resid)])), 1e-6)
            step, cp = _cusum_step(resid, step_min_segment)
            _, total = _linear_drift(resid if cp is None else _destep(resid, cp, step))
            drift_score[sensor] = max(abs(step), abs(total)) / noise

        ranked = sorted(sensors, key=lambda s: drift_score[s])
        # Trust the most stable sensors; always keep at least 3 to form a median.
        n_trust = max(3, int(np.ceil(len(sensors) / 2)))
        trusted = [s for s in ranked[:n_trust] if np.isfinite(drift_score[s])]

        for sensor in sensors:
            # Memory may demand stronger evidence before touching this sensor.
            p = session.detector_params("drift", sensor, variable, min_offset=min_offset)
            series_min_offset = float(p["min_offset"])
            if series_min_offset != min_offset:
                n_series_adjusted += 1

            peers = [s for s in trusted if s != sensor]
            if len(peers) < 2:  # fall back to all peers if trust set too small
                peers = [s for s in sensors if s != sensor]
            resid = _residual(wide, sensor, sensors, peers=peers)
            if resid is None:
                continue
            noise = max(_robust_scale(np.diff(resid[np.isfinite(resid)])), 1e-6)

            correction = np.zeros(len(resid))
            applied = {"step": None, "trend": None}

            step_offset, cp = _cusum_step(resid, step_min_segment)
            if (
                cp is not None
                and abs(step_offset) >= series_min_offset
                and abs(step_offset) >= step_snr * noise
            ):
                # A change point says *where* the level shifts, not which side is
                # wrong. Correcting the later segment unconditionally is a real
                # error: when a fault is a bounded window -- a unit switch that
                # runs for a month and then stops -- the change point lands where
                # the sensor RETURNS to normal, and correcting "after" adjusts the
                # healthy data while leaving the corrupted window untouched.
                #
                # A healthy sensor sits at residual ~0 against its peers, so the
                # displaced side is the faulty one. Correct whichever segment is
                # further from zero, and bring it back to zero rather than merely
                # equalising the two.
                before = float(np.nanmean(resid[:cp]))
                after = float(np.nanmean(resid[cp:]))

                if abs(before) > abs(after):
                    correction[:cp] += before
                    segment, offset_applied = "before", before
                else:
                    correction[cp:] += after
                    segment, offset_applied = "after", after

                applied["step"] = {
                    "offset": round(offset_applied, 3),
                    "segment_corrected": segment,
                    "change_point": str(wide.index[cp]),
                }

            destepped = resid - correction
            slope, total = _linear_drift(destepped)
            if abs(total) >= series_min_offset and abs(total) >= trend_snr * noise:
                t = np.arange(len(destepped), dtype=float)
                correction += slope * (t - t.mean())
                applied["trend"] = {"total_drift": round(float(total), 3)}

            if applied["step"] is None and applied["trend"] is None:
                continue  # healthy sensor: leave untouched

            key_mask = (
                (df["sensor_id"] == sensor) & (df["variable"] == variable)
            ).to_numpy()
            idx = np.where(key_mask)[0]
            ts = df.iloc[idx]["timestamp"].to_numpy()
            corr_series = pd.Series(correction, index=wide.index)
            corr_vals = np.nan_to_num(
                corr_series.reindex(pd.DatetimeIndex(ts)).to_numpy(), nan=0.0
            )
            values[idx] = values[idx] - corr_vals
            df.loc[df.index[idx[corr_vals != 0]], flag] = True

            corrections.append(
                {
                    "sensor_id": sensor,
                    "variable": variable,
                    "max_correction": round(float(np.abs(corr_vals).max()), 3),
                    **{k: v for k, v in applied.items() if v is not None},
                }
            )

    df["value"] = values

    return {
        "series_corrected": len(corrections),
        "series_adjusted_by_memory": n_series_adjusted,
        "min_offset": min_offset,
        "corrections": sorted(corrections, key=lambda c: -c["max_correction"]),
    }


def _residual(wide: pd.DataFrame, sensor: str, sensors, peers=None):
    """sensor minus the median of `peers` (default: all other sensors)."""
    peers = peers if peers is not None else [s for s in sensors if s != sensor]
    if not peers:
        return None
    reference = wide[peers].median(axis=1)
    resid = (wide[sensor] - reference).interpolate(limit_direction="both").to_numpy(
        dtype=float
    )
    return resid if np.isfinite(resid).any() else None


def _destep(resid: np.ndarray, cp: int, step: float) -> np.ndarray:
    out = resid.copy()
    out[cp:] -= step
    return out


def _robust_scale(x: np.ndarray) -> float:
    """MAD-based standard-deviation estimate, robust to outliers/drift."""
    x = x[np.isfinite(x)]
    if x.size == 0:
        return 0.0
    mad = np.median(np.abs(x - np.median(x)))
    return 1.4826 * float(mad)


def _cusum_step(resid: np.ndarray, min_segment: int):
    """Largest sustained level shift, via CUSUM change point.

    Returns (offset, change_point_index) where offset is the mean after the
    change point minus the mean before it. Returns (0, None) if no candidate
    respects the minimum segment length.
    """
    finite = np.isfinite(resid)
    if finite.sum() < 2 * min_segment:
        return 0.0, None
    centered = resid - np.nanmean(resid)
    cusum = np.nancumsum(centered)
    cp = int(np.argmax(np.abs(cusum)))
    if cp < min_segment or cp > len(resid) - min_segment:
        return 0.0, None
    before = np.nanmean(resid[:cp])
    after = np.nanmean(resid[cp:])
    return after - before, cp


def _linear_drift(resid: np.ndarray):
    """Least-squares slope of residual vs sample index, and total drift.

    `total` is slope * (n - 1): the end-to-end drift the line represents,
    compared against the noise floor by the caller.
    """
    y = resid.astype(float)
    mask = np.isfinite(y)
    if mask.sum() < 2:
        return 0.0, 0.0
    t = np.arange(len(y), dtype=float)
    slope = np.polyfit(t[mask], y[mask], 1)[0]
    return slope, slope * (len(y) - 1)
