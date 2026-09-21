"""Golden sets for the remaining deterministic tools.

Each test injects one known defect into the smooth panel and asserts the tool
repairs exactly that and nothing else.
"""

import numpy as np
import pandas as pd

from conftest import SENSORS, cell_mask, smooth_panel
from tools import correct_drift, impute_gaps, standardize_timeline, validate_ranges


# --- validate_ranges ---------------------------------------------------------

def test_sentinels_and_impossible_values_become_nan(session_factory):
    df = smooth_panel()
    sent = cell_mask(df, "S1", "2024-06-02 03:00", "2024-06-02 03:00")
    neg = cell_mask(df, "S2", "2024-06-02 04:00", "2024-06-02 04:00")
    df.loc[sent, "value"] = -999.0
    df.loc[neg, "value"] = -4.2

    s = session_factory(df)
    out = validate_ranges(s, drop_to_nan=True)

    assert out["sentinels_found"] == 1 and out["out_of_range_found"] == 1
    assert np.isnan(s.frame.loc[sent, "value"]).all()
    assert np.isnan(s.frame.loc[neg, "value"]).all()
    assert s.frame.loc[sent, "flag_sentinel"].all()
    assert s.frame.loc[neg, "flag_impossible"].all()
    # Everything in range is untouched.
    ok = ~(sent | neg)
    assert np.allclose(s.frame.loc[ok, "value"], df.loc[ok, "value"])


# --- standardize_timeline ----------------------------------------------------

def test_timeline_repairs_jitter_duplicates_and_gaps(session_factory):
    df = smooth_panel()
    n0 = len(df)
    # jitter: shift some timestamps by a few minutes
    j = df.sample(frac=0.05, random_state=1).index
    df.loc[j, "timestamp"] = df.loc[j, "timestamp"] + pd.Timedelta(minutes=7)
    # duplicates: repeat 20 rows
    df = pd.concat([df, df.sample(20, random_state=2)], ignore_index=True)
    # a gap: drop 6 hours from one sensor
    gap = cell_mask(df, "S4", "2024-06-03 00:00", "2024-06-03 05:00")
    df = df[~gap].reset_index(drop=True)

    s = session_factory(df)
    out = standardize_timeline(s, freq="h")

    f = s.frame
    assert (f["timestamp"].dt.minute == 0).all(), "off-grid timestamps survived"
    assert not f.duplicated(subset=["timestamp", "sensor_id", "variable"]).any()
    # every series sits on the full regular grid
    per_series = f.groupby(["sensor_id", "variable"]).size()
    assert per_series.nunique() == 1, "series lengths differ -- grid not uniform"
    # the dropped 6 hours came back as explicit NaN
    back = cell_mask(f, "S4", "2024-06-03 00:00", "2024-06-03 05:00")
    assert back.sum() == 6 and np.isnan(f.loc[back, "value"]).all()
    assert out["duplicate_keys_collapsed"] >= 20


# --- correct_drift -----------------------------------------------------------

def test_step_offset_on_one_sensor_is_corrected_and_peers_untouched(session_factory):
    df = smooth_panel()
    step = cell_mask(df, "S1", "2024-06-07 00:00", "2024-06-10 23:00")
    df.loc[step, "value"] = df.loc[step, "value"] + 8.0  # recalibration jump, ~60%

    s = session_factory(df)
    out = correct_drift(s, min_offset=2.0)

    corrected = s.frame.loc[step, "value"].to_numpy()
    truth = smooth_panel().loc[step, "value"].to_numpy()
    assert np.abs(corrected - truth).mean() < 1.5, "step was not removed"
    assert s.frame.loc[step, "flag_drift_corrected"].all()
    # peers were never drifting and must not have been "corrected"
    for peer in SENSORS[1:]:
        pm = (s.frame["sensor_id"] == peer).to_numpy()
        assert not s.frame.loc[pm, "flag_drift_corrected"].any(), f"{peer} falsely corrected"
    assert out["series_corrected"] == 1


def test_healthy_network_gets_no_drift_corrections(session_factory):
    s = session_factory(smooth_panel())
    out = correct_drift(s, min_offset=2.0)
    assert out["series_corrected"] == 0, "drift correction fired on a clean network"


# --- impute_gaps -------------------------------------------------------------

def test_imputation_policy_by_gap_length(session_factory):
    df = smooth_panel()
    short = cell_mask(df, "S1", "2024-06-02 10:00", "2024-06-02 12:00")   # 3h
    long_ = cell_mask(df, "S1", "2024-06-05 00:00", "2024-06-06 23:00")   # 48h
    huge = cell_mask(df, "S2", "2024-06-02 00:00", "2024-06-09 23:00")    # 192h
    for m in (short, long_, huge):
        df.loc[m, "value"] = np.nan

    s = session_factory(df)
    out = impute_gaps(s, short_gap_max=6, long_gap_max=168)
    f = s.frame

    assert not np.isnan(f.loc[short, "value"]).any(), "short gap left unfilled"
    assert not np.isnan(f.loc[long_, "value"]).any(), "long gap left unfilled"
    assert np.isnan(f.loc[huge, "value"]).all(), "a gap beyond long_gap_max must stay NaN"
    assert out["filled_short_linear"] == 3
    assert out["filled_long_climatology"] == 48
    assert out["left_as_nan"] == 192
    # short-gap fill must be close to the smooth truth
    truth = smooth_panel().loc[short, "value"].to_numpy()
    assert np.abs(f.loc[short, "value"].to_numpy() - truth).max() < 1.0


# --- detect_noise_bursts -----------------------------------------------------

from tools import check_consistency, detect_noise_bursts


def test_noise_burst_is_found_smoothed_and_neighbours_untouched(session_factory):
    """A collective anomaly: every reading in range and near the median, only
    the scatter is wrong. Repair must recover the signal, not delete it."""
    df = smooth_panel(hours=24 * 30)   # a month: a burst is a minority of the record
    rng = np.random.default_rng(7)
    burst = cell_mask(df, "S2", "2024-06-10 00:00", "2024-06-12 23:00")   # 72 h
    df.loc[burst, "value"] = df.loc[burst, "value"] + rng.normal(0, 1.5, burst.sum())  # 6x native 0.25

    s = session_factory(df)
    out = detect_noise_bursts(s, ratio=3.0, min_run=24)

    f = s.frame
    assert out["bursts_found"] == 1
    hit = f.loc[burst, "flag_noise_burst"].mean()
    # A 48 h scale window blurs each edge by ~a day, so a 72 h burst is
    # recovered in the middle and shaved at both ends.
    assert hit > 0.7, f"only {hit:.0%} of the burst was flagged"
    assert not f.loc[~burst, "flag_noise_burst"].any(), "flagged outside the burst"
    # smoothed values are closer to the truth than the noisy ones were
    flagged = burst & f["flag_noise_burst"].to_numpy()
    truth = smooth_panel(hours=24 * 30).loc[flagged, "value"].to_numpy()
    before = np.abs(df.loc[flagged, "value"].to_numpy() - truth).mean()
    after = np.nanmean(np.abs(f.loc[flagged, "value"].to_numpy() - truth))
    assert after < 0.75 * before, f"smoothing did not help: {before:.2f} -> {after:.2f}"
    assert np.isnan(f.loc[flagged, "value"]).sum() <= 2, "smooth repair must not delete"


def test_network_wide_variability_is_not_a_noise_burst(session_factory):
    """Weather makes every sensor noisier at once; that is not a fault."""
    df = smooth_panel(hours=24 * 30)
    rng = np.random.default_rng(8)
    for sensor in SENSORS:
        span = cell_mask(df, sensor, "2024-06-10 00:00", "2024-06-12 23:00")
        df.loc[span, "value"] = df.loc[span, "value"] + rng.normal(0, 1.5, span.sum())
    s = session_factory(df)
    out = detect_noise_bursts(s, ratio=3.0, min_run=24)
    assert out["bursts_found"] == 0, "regional variability flagged as a sensor fault"
    assert out["points_spared_by_network"] > 0


# --- check_consistency -------------------------------------------------------

def _pm_panel() -> pd.DataFrame:
    pm25 = smooth_panel("pm25", base=12.0)
    pm10 = smooth_panel("pm10", base=20.0, seed=1)
    return pd.concat([pm25, pm10], ignore_index=True)


def test_pm25_above_pm10_blames_the_channel_that_left_the_network(session_factory):
    df = _pm_panel()
    # S3's PM10 channel drops by 12 for two days: PM10 falls below PM2.5.
    bad = cell_mask(df, "S3", "2024-06-05 00:00", "2024-06-06 23:00") & (df["variable"] == "pm10").to_numpy()
    df.loc[bad, "value"] = df.loc[bad, "value"] - 12.0
    s = session_factory(df)
    out = check_consistency(s)

    f = s.frame
    assert out["violating_hours"] == 48
    assert f.loc[bad, "flag_inconsistent"].all(), "the faulty PM10 hours were not flagged"
    assert np.isnan(f.loc[bad, "value"]).all()
    pm25_same = cell_mask(df, "S3", "2024-06-05 00:00", "2024-06-06 23:00") & (df["variable"] == "pm25").to_numpy()
    assert not f.loc[pm25_same, "flag_inconsistent"].any(), "the healthy PM2.5 channel was blamed"
    assert out["blamed_channel"] == {"pm10": 48}


def test_consistent_panel_raises_no_flags(session_factory):
    s = session_factory(_pm_panel())
    out = check_consistency(s)
    assert out["violating_hours"] == 0 and out["inconsistent_points"] == 0
