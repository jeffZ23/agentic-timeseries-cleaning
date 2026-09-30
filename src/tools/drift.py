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

from review.peers import peer_agreement
from tools.session import CleaningSession, timed


@timed
def correct_drift(
    session: CleaningSession,
    min_offset: float = 2.0,
    step_min_segment: int = 24 * 5,
    step_snr: float = 4.0,
    trend_snr: float = 4.0,
    step_agree_window: int = 24 * 30,
    practical_floor: float = 1.25,
    require_informative_peers: bool = True,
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
        practical_floor: minimum correction as a multiple of the series' own
            residual scatter. Applied alongside min_offset so the floor adapts
            to each variable's natural variability.
        step_agree_window: samples within which two sensors' change points count
            as simultaneous. A level shift shared by a majority of the network
            inside this window is treated as a regional/seasonal change and is
            not corrected.
        require_informative_peers: correct a series only where the other
            stations measurably move with it (review/peers.py). Without that,
            the network reference is not evidence of anything.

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
    n_network_shifts_spared = 0
    n_uninformative = 0
    # Peers count if they move with this station at the day scale or, where a
    # shared daily cycle dominates, hour to hour.
    agreement: dict = {}
    if require_informative_peers:
        for horizon in (24, 1):
            for key, a in peer_agreement(df, "value", horizon=horizon).items():
                if a["informative"] or key not in agreement:
                    agreement[key] = a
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
            noise = _noise_floor(resid)
            step, cp = _cusum_step(resid, step_min_segment)
            _, total = _linear_drift(resid if cp is None else _destep(resid, cp, step))
            n = len(resid)
            se_step = noise * np.sqrt(2.0 / max(1, n // 2)) if cp is not None else np.inf
            se_total = noise * np.sqrt(12.0 / max(2, n))
            drift_score[sensor] = max(abs(step) / se_step, abs(total) / se_total)

        ranked = sorted(sensors, key=lambda s: drift_score[s])
        # Exclude only the worst third as likely drifters and trust the rest.
        # Trusting just the three "most stable" left each sensor with two peers,
        # and a median of two is whichever one happens to have data that hour:
        # the reference itself jumped between instruments and manufactured
        # 15-20 unit steps on perfectly healthy sensors.
        n_trust = max(3, len(sensors) - len(sensors) // 3)
        trusted = [s for s in ranked[:n_trust] if np.isfinite(drift_score[s])]

        candidates: dict = {}
        resid_by_sensor: dict = {}
        for sensor in sensors:
            # The reference is only evidence if the other stations normally move
            # with this one. On the Illinois River and the Logan River most do
            # not, and correcting against them changed 28% and 35% of readings
            # that technicians had approved as they were.
            if require_informative_peers and not agreement.get(
                (sensor, variable), {}
            ).get("informative", False):
                n_uninformative += 1
                continue
            # Memory may demand stronger evidence before touching this sensor.
            p = session.detector_params("drift", sensor, variable, min_offset=min_offset)
            series_min_offset = float(p["min_offset"])
            if series_min_offset != min_offset:
                n_series_adjusted += 1

            peers = [s for s in trusted if s != sensor]
            if len(peers) < 3:  # a median needs three; fall back to all peers
                peers = [s for s in sensors if s != sensor]
            resid = _residual(wide, sensor, sensors, peers=peers)
            if resid is None:
                continue
            noise = _noise_floor(resid)
            resid_by_sensor[sensor] = resid
            # Practical floor scales with the series: a 2.5-unit shift means
            # something on temperature (scatter ~1.8) and nothing on humidity
            # (scatter ~5). An absolute floor alone cannot express that.
            series_min_offset = max(series_min_offset, practical_floor * noise)

            correction = np.zeros(len(resid))
            applied = {"step": None, "trend": None}

            step_offset, cp = _cusum_step(resid, step_min_segment)
            # Significance must be judged against the standard error of the two
            # segment means, not the per-point scatter. Calibration drift is
            # small per hour and obvious over weeks: demanding a sustained
            # 1,000-hour shift exceed four times the hour-to-hour noise would
            # reject every real drift in the benchmark (it did). min_offset
            # remains the floor for *practical* significance.
            if cp is not None:
                n_b, n_a = cp, len(resid) - cp
                se_step = noise * np.sqrt(1.0 / max(1, n_b) + 1.0 / max(1, n_a))
            if (
                cp is not None
                and abs(step_offset) >= series_min_offset
                and abs(step_offset) >= step_snr * se_step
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
            # Standard error of the fitted end-to-end change for a line over n
            # equally spaced points is sigma * sqrt(12 / n).
            se_total = noise * np.sqrt(12.0 / max(2, len(destepped)))
            if abs(total) >= series_min_offset and abs(total) >= trend_snr * se_total:
                t = np.arange(len(destepped), dtype=float)
                correction += slope * (t - t.mean())
                applied["trend"] = {"total_drift": round(float(total), 3)}

            if applied["step"] is None and applied["trend"] is None:
                continue  # healthy sensor: leave untouched

            candidates[sensor] = (correction, applied, cp if applied["step"] else None)

        # (B) Network corroboration guard. A calibration fault belongs to one
        # instrument. When most sensors of a variable show a level shift of the
        # same sign within the same few weeks, that is the season changing how
        # sites relate to each other -- heating season lifting roadside PM more
        # than background, humidity regimes shifting in spring -- not five
        # sensors failing in unison. Correcting it would erase a real regional
        # signal, the drift analogue of deleting a pollution episode. Such
        # shared steps are suppressed; only isolated shifts survive to be
        # corrected. Same principle as the episode guard, applied to drift.
        steps = {
            s: (cp, c[1]["step"]["offset"])
            for s, c in candidates.items()
            if c[1]["step"] and (cp := c[2]) is not None
        }
        corroborated: set[str] = set()
        if len(steps) >= 2:
            for s, (cp, off) in steps.items():
                agree = sum(
                    1
                    for s2, (cp2, off2) in steps.items()
                    if s2 != s
                    and abs(cp2 - cp) <= step_agree_window
                    and np.sign(off2) == np.sign(off)
                )
                # Count self; require a majority of ALL sensors, not just of
                # those with candidates, so two noisy sensors cannot outvote four
                # quiet ones.
                if (agree + 1) / len(sensors) >= 0.5:
                    corroborated.add(s)

        # Same guard for slow trends. A slope shared by most sensors of a
        # variable, in the same direction, is seasonality expressing itself
        # differently across sites (heating season lifts roadside PM2.5 more
        # than a background site), not every instrument drifting in unison.
        trends = {
            s: c[1]["trend"]["total_drift"]
            for s, c in candidates.items()
            if c[1]["trend"] is not None
        }
        trend_corroborated: set[str] = set()
        if len(trends) >= 2:
            for s, tot in trends.items():
                agree = sum(1 for s2, t2 in trends.items() if s2 != s and np.sign(t2) == np.sign(tot))
                if (agree + 1) / len(sensors) >= 0.5:
                    trend_corroborated.add(s)

        # (C) Apply what survives.
        for sensor, (correction, applied, cp) in candidates.items():
            if sensor in trend_corroborated and applied["trend"] is not None:
                # Remove the trend component; keep any independent step.
                destep = resid_by_sensor[sensor].copy()
                if applied["step"] is not None and cp is not None:
                    b = float(np.nanmean(destep[:cp])); a = float(np.nanmean(destep[cp:]))
                    if abs(b) > abs(a): destep[:cp] -= b
                    else: destep[cp:] -= a
                slope, _ = _linear_drift(destep)
                tt = np.arange(len(destep), dtype=float)
                correction = correction - slope * (tt - tt.mean())
                applied = dict(applied, trend=None)
                n_network_shifts_spared += 1
                if applied["step"] is None:
                    continue
            if sensor in corroborated:
                # Drop the step; keep any independent trend component.
                if applied["trend"] is None:
                    n_network_shifts_spared += 1
                    continue
                before = float(np.nanmean(resid_by_sensor[sensor][:cp]))
                after = float(np.nanmean(resid_by_sensor[sensor][cp:]))
                correction = correction.copy()
                if abs(before) > abs(after):
                    correction[:cp] -= before
                else:
                    correction[cp:] -= after
                applied = dict(applied, step=None)
                n_network_shifts_spared += 1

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
        "network_wide_shifts_spared": n_network_shifts_spared,
        "series_skipped_uninformative_peers": n_uninformative,
        "min_offset": min_offset,
        "corrections": sorted(corrections, key=lambda c: -c["max_correction"]),
    }


def _residual(wide: pd.DataFrame, sensor: str, sensors, peers=None):
    """Departure of `sensor` from its peers, after aligning scale and offset.

    A plain difference, sensor - median(peers), is the wrong residual for a
    heterogeneous network. Sensors legitimately sit at different levels -- a
    background site reads a fraction of a roadside one -- so the difference
    oscillates with the shared diurnal signal by several units every day. That
    structural swing then looks like "noise" to the step test and drowns a real
    recalibration jump; on the golden set it hid all eight drifting series.

    The standard remedy from co-location calibration: fit sensor ~ a*ref + b
    robustly, then take the residual from that fit. For a healthy sensor the
    result is flat regardless of its scale; drift appears as a level shift or
    ramp against that flat baseline. The fit is trimmed iteratively so a drift
    window covering a minority of the record does not pull the line toward it.
    """
    peers = peers if peers is not None else [s for s in sensors if s != sensor]
    if not peers:
        return None
    reference = wide[peers].median(axis=1).to_numpy(dtype=float)
    subject = wide[sensor].to_numpy(dtype=float)

    ok = np.isfinite(reference) & np.isfinite(subject)
    if ok.sum() < 48:
        return None

    x, y = reference[ok], subject[ok]
    # Anchor the fit on the majority mode of the plain difference: points whose
    # sensor-minus-reference sits near the median. A drift window covering a
    # minority of the record is thereby excluded from the baseline fit rather
    # than pulling the line toward itself, and the step then appears in full.
    diff = y - x
    med = np.median(diff)
    scale = _robust_scale(diff - med)
    keep = np.abs(diff - med) < 2.5 * max(scale, 1e-9)
    if keep.sum() < 24:
        keep = np.ones_like(keep, dtype=bool)
    a, b = np.polyfit(x[keep], y[keep], 1)
    # One refinement pass against the fitted line.
    r = y - (a * x + b)
    scale = _robust_scale(r)
    if scale > 1e-9:
        keep = np.abs(r) < 2.5 * scale
        if keep.sum() >= 24:
            a, b = np.polyfit(x[keep], y[keep], 1)

    # A wildly non-physical gain means the fit failed (e.g. a flat reference);
    # fall back to the plain difference rather than trust it.
    if not (0.2 <= a <= 5.0):
        a, b = 1.0, 0.0

    resid = pd.Series(subject - (a * reference + b)).interpolate(
        limit_direction="both"
    ).to_numpy(dtype=float)
    return resid if np.isfinite(resid).any() else None


def _destep(resid: np.ndarray, cp: int, step: float) -> np.ndarray:
    out = resid.copy()
    out[cp:] -= step
    return out


def _noise_floor(resid: np.ndarray, window: int = 24) -> float:
    """Point-to-point scatter of a residual, insensitive to level shifts.

    The naive estimate -- robust scale of first differences -- is wrong in two
    ways that compound. Differencing white noise inflates sigma by sqrt(2), and
    any genuine hour-to-hour air-quality variation that survives peer
    subtraction leaks in as "noise". Together they roughly doubled the floor, so
    a plain 9.6-unit recalibration step scored 3.5 sigma against a 4 sigma gate
    and was never corrected. Measuring scatter around a rolling median instead
    captures what the step test actually needs: how much the residual wanders
    when the level is *not* changing.
    """
    s = pd.Series(resid)
    local = s.rolling(window, center=True, min_periods=max(3, window // 3)).median()
    scatter = (s - local).to_numpy()
    return max(_robust_scale(scatter[np.isfinite(scatter)]), 1e-6)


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
    n = len(resid)
    # The guard exists to stop a "step" being declared from a handful of points
    # at the very edge of the record. It must scale with the record: an
    # absolute five-day minimum on each side is sensible for a year of data and
    # impossible for a ten-day window (only one index could ever qualify). Cap
    # it at a quarter of the series so the middle half is always searchable.
    min_segment = max(3, min(int(min_segment), n // 4))
    if finite.sum() < 2 * min_segment:
        return 0.0, None
    centered = resid - np.nanmean(resid)
    cusum = np.nancumsum(centered)
    # CUSUM peaks on the last point of the old level; the change begins at the
    # next index. Using the peak itself as the boundary shifts the step by one
    # sample and misplaces the correction by one hour.
    cp = int(np.argmax(np.abs(cusum))) + 1
    if cp < min_segment or cp > n - min_segment:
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
