"""Extra checks built from the menu (tools/learned_checks.py)."""

import numpy as np

from conftest import cell_mask, smooth_panel
from review.loop import scan
from tools.learned_checks import apply_check, describe, reading_features, validate_check


def test_a_check_flags_only_sustained_departures_where_scoped(session_factory):
    df = smooth_panel()
    long_ = cell_mask(df, "S1", "2024-06-04 00:00", "2024-06-04 09:00")   # 10 h, a fouled sensor
    brief = cell_mask(df, "S2", "2024-06-04 00:00", "2024-06-04 01:00")   # 2 h
    df.loc[long_ | brief, "value"] = df.loc[long_ | brief, "value"] + 15.0
    feats = reading_features(df)

    check = {"variable": "turbidity", "type": "far_from_week_normal", "k": 5, "min_hours": 6,
             "sites": None, "months": None}
    hit = apply_check(check, df, feats)
    assert hit[long_].sum() >= 8, "the sustained departure was missed"
    assert not hit[brief].any(), "a 2-hour blip must not pass a 6-hour check"
    elsewhere = ~(long_ | brief)
    assert not hit[elsewhere].any()

    only_s2 = dict(check, min_hours=1, sites=["S2"])
    assert not apply_check(only_s2, df, feats)[long_].any(), "scope to S2 must leave S1 alone"
    assert "for at least 6 hours in a row" in describe(check)


def test_only_menu_checks_with_settings_in_bounds_are_allowed():
    sites = {"S1", "S2"}
    good = {"variable": "turbidity", "type": "stuck", "k": 12, "min_hours": 1}
    assert validate_check(good, sites)[0]
    for bad in (dict(good, type="delete_everything"), dict(good, k=1000), dict(good, min_hours=0),
                dict(good, sites=["S9"]), dict(good, months=[13]), dict(good, variable="pm25")):
        assert not validate_check(bad, sites)[0], bad


def test_a_reading_raised_by_an_extra_check_carries_its_track_record(session_factory):
    df = smooth_panel()
    m = cell_mask(df, "S1", "2024-06-04 00:00", "2024-06-04 09:00")
    df.loc[m, "value"] = df.loc[m, "value"] + 15.0
    check = {"id": "t1", "name": "fouled sensor", "variable": "turbidity", "type": "far_from_week_normal",
             "k": 5, "min_hours": 6, "sites": None, "months": None, "description": "x", "rationale": "y",
             "author": "Claude", "track_record": {"precision": 0.72}}
    out = scan(session_factory(df), checks=[check])
    learned = [p for p in out["points"] if p.detector == "learned"]
    assert learned and all(p.evidence["check_id"] == "t1" for p in learned)
    assert all(abs(p.confidence - 0.72) < 1e-9 for p in learned if p.label is None)
    assert out["stage_log"][-1]["stage"] == "learned_checks"
