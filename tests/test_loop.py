"""The product's one pass over a dataset (review/loop.py), end to end.

The web application and the experiments both call `scan`, so this is the path
an analyst's data actually takes.
"""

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
