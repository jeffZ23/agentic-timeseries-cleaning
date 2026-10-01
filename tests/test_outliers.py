"""Golden set for the spike and stuck-sensor checks.

A transient spike on one sensor must be flagged. A sustained rise shared by the
whole network must be spared -- getting that wrong is how naive cleaning
deletes real storm peaks. A sensor repeating one value bit-for-bit is stuck; a
slowly varying one is not.
"""

import numpy as np

from conftest import SENSORS, cell_mask, smooth_panel
from tools import detect_flatlines, detect_outliers


def test_isolated_spike_is_flagged(session_factory):
    df = smooth_panel()
    spike_at = "2024-06-05 14:00"
    m = cell_mask(df, "S1", spike_at, spike_at)
    df.loc[m, "value"] = 180.0  # ~15x the local level, on one sensor only

    s = session_factory(df)
    detect_outliers(s, window=25, n_sigma=5.0)

    assert s.frame.loc[m, "flag_spike"].all(), "the injected spike was not flagged"
    # Nothing else on S1 should be flagged.
    others = (s.frame["sensor_id"] == "S1").to_numpy() & ~m
    assert not s.frame.loc[others, "flag_spike"].any(), "false positives on a clean series"


def test_network_wide_episode_is_spared(session_factory):
    """Three days of elevation on ALL sensors is a real event, not a fault."""
    df = smooth_panel()
    for sensor in SENSORS:
        m = cell_mask(df, sensor, "2024-06-04 00:00", "2024-06-06 23:00")
        df.loc[m, "value"] = df.loc[m, "value"] * 4.0  # a storm reaching every station

    s = session_factory(df)
    out = detect_outliers(s, window=25, n_sigma=5.0, episode_min_run=3, episode_corroboration=0.5)

    ep = cell_mask(s.frame, "S1", "2024-06-04 00:00", "2024-06-06 23:00")
    flagged_in_episode = int(s.frame.loc[ep, "flag_spike"].sum())
    assert flagged_in_episode == 0, (
        f"{flagged_in_episode} episode points were flagged as spikes -- "
        "the episode guard failed; this is the failure mode of naive cleaning"
    )
    # Values must be untouched, not just unflagged.
    assert np.allclose(s.frame.loc[ep, "value"], df.loc[ep, "value"])


def test_single_sensor_sustained_excursion_is_not_an_episode(session_factory):
    """Same shape as an episode, but only one sensor moves -> fault."""
    df = smooth_panel()
    m = cell_mask(df, "S2", "2024-06-04 00:00", "2024-06-04 05:00")
    df.loc[m, "value"] = 120.0

    s = session_factory(df)
    detect_outliers(s, window=25, n_sigma=5.0)

    assert s.frame.loc[m, "flag_spike"].all(), (
        "a sustained excursion with no network corroboration must still be flagged"
    )


def test_flatline_exact_repeat_is_flagged_but_natural_plateau_is_not(session_factory):
    df = smooth_panel()
    stuck = cell_mask(df, "S3", "2024-06-07 00:00", "2024-06-07 11:00")
    df.loc[stuck, "value"] = 9.87  # bit-identical for 12h

    s = session_factory(df)
    detect_flatlines(s, min_run=6)

    assert s.frame.loc[stuck, "flag_flatline"].all(), "stuck sensor not detected"
    # The smooth panel has slowly varying but never identical values elsewhere.
    elsewhere = (s.frame["sensor_id"] == "S3").to_numpy() & ~stuck
    assert not s.frame.loc[elsewhere, "flag_flatline"].any(), (
        "natural slow variation was mistaken for a flatline"
    )
