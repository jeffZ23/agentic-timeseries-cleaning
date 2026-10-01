"""The product's one pass over a dataset (review/loop.py), end to end.

The web application and the experiments both call `scan`, so this is the path
an analyst's data actually takes.
"""

import pandas as pd

from conftest import cell_mask, smooth_panel
from review.knowledge import KnowledgeBase
from review.loop import scan
from review.memory import MemoryStore


def test_scan_finds_the_injected_faults_and_nothing_is_lost(session_factory, tmp_path):
    df = smooth_panel()
    spike = cell_mask(df, "S1", "2024-06-05 14:00", "2024-06-05 14:00")
    stuck = cell_mask(df, "S3", "2024-06-07 00:00", "2024-06-07 11:00")
    code = cell_mask(df, "S2", "2024-06-02 03:00", "2024-06-02 03:00")
    df.loc[spike, "value"] = 180.0
    df.loc[stuck, "value"] = 9.87
    df.loc[code, "value"] = -9999.0

    s = session_factory(df)
    out = scan(s, MemoryStore(tmp_path / "m.sqlite"), KnowledgeBase(tmp_path / "k").load())

    found = {(p.sensor_id, p.detector) for p in out["points"]}
    assert {("S1", "spike"), ("S3", "flatline"), ("S2", "sentinel")} <= found
    assert [st["stage"] for st in out["stage_log"]] == [
        "standardize_timeline", "validate_ranges", "detect_flatlines",
        "detect_outliers", "correct_drift",
    ]
    # Flagged readings are set aside, never destroyed.
    assert (s.frame.loc[spike, "value_original"] == 180.0).all()


def test_a_stuck_stretch_is_judged_against_its_own_season():
    """Calm winters, lively summers: the baseline must come from the season the
    stretch is in, over a window as long as the stretch, without the stretch."""
    import numpy as np
    from review.points import _typical_change

    hours = np.arange(365 * 24)
    summer = (hours // 24 >= 60) & (hours // 24 < 330)   # lively most of the year
    rng = np.random.default_rng(0)
    series = np.where(summer, 15 + 4 * np.sin(2 * np.pi * hours / 24), 0.3) + rng.normal(0, 0.05, hours.size)
    start, end = 15 * 24, 15 * 24 + 48           # a 48-hour stretch in mid-January
    series[start:end] = 0.3                        # stuck, bit-for-bit

    change, h, scope = _typical_change(series, start, end)
    assert scope == "season" and h == 48
    assert change < 1.0, "a calm winter must not be judged against summer swings"
    whole_year = np.median(pd.Series(series).rolling(48).apply(lambda w: w.max() - w.min()).dropna())
    assert whole_year > 5 * change
