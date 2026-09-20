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
