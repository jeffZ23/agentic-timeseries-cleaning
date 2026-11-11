"""Uploading a dataset, splitting it, and reviewing it in time order."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

import domain
from review.memory import MemoryStore
from review.points import AnomalyPoint
from webapp import intake
from webapp.state import AppState


def _long(months=36, sites=("A", "B"), start="2015-01-01"):
    t = pd.date_range(start, periods=months * 30 * 24, freq="h")
    rows = []
    for k, s in enumerate(sites):
        rows.append(pd.DataFrame({"timestamp": t, "site": s, "param": "temp",
                                  "reading": 10 + np.sin(np.arange(len(t)) / 24) + k}))
    return pd.concat(rows, ignore_index=True)


def _csv(tmp_path, df, name="in.csv", **kw):
    path = tmp_path / name
    df.to_csv(path, index=False, **kw)
    return path


# -- reading a file ---------------------------------------------------------------

def test_a_long_file_with_its_own_column_names_is_understood(tmp_path):
    seen = intake.inspect(_csv(tmp_path, _long()))
    assert seen["ok"], seen["error"]
    m = seen["mapping"]
    assert (m["timestamp"], m["site"], m["variable"], m["value"]) == ("timestamp", "site", "param", "reading")
    assert seen["stations"] == ["A", "B"] and seen["measurements"] == ["temp"]


def test_longer_column_names_still_give_their_role_away(tmp_path):
    df = _long().rename(columns={"timestamp": "Date Time", "site": "Station Name", "param": "Parameter", "reading": "Result"})
    m = intake.inspect(_csv(tmp_path, df))["mapping"]
    assert (m["timestamp"], m["site"], m["variable"], m["value"]) == ("Date Time", "Station Name", "Parameter", "Result")


def test_rows_that_collapse_into_one_reading_are_called_out(tmp_path):
    df = _long().rename(columns={"site": "kind", "param": "what"})
    seen = intake.inspect(_csv(tmp_path, df))
    assert any("repeat the same time" in n for n in seen["notes"])


def test_a_wide_file_becomes_one_series_per_column(tmp_path):
    t = pd.date_range("2018-01-01", periods=200, freq="h")
    path = _csv(tmp_path, pd.DataFrame({"When": t.astype(str), "temp": np.arange(200.0), "ph": 7.0, "note": "x"}))
    seen = intake.inspect(path, default_site="Mill")
    assert seen["ok"] and seen["mapping"]["timestamp"] == "When"
    df, _, _ = intake.load_canonical(path, seen["mapping"], "Mill")
    assert set(df["variable"]) == {"temp", "ph"} and set(df["sensor_id"]) == {"Mill"}
    stations, _, _ = intake.load_canonical(path, {**seen["mapping"], "columns_are": "stations"}, "Mill")
    assert set(stations["sensor_id"]) == {"temp", "ph"}, "columns can be stations instead"


def test_data_coarser_than_hourly_is_refused_with_the_reason(tmp_path):
    t = pd.date_range("2018-01-01", periods=400, freq="D")
    seen = intake.inspect(_csv(tmp_path, pd.DataFrame({"date": t, "value": 1.0})))
    assert not seen["ok"] and "hourly" in seen["error"]


def test_names_from_a_file_cannot_carry_markup(tmp_path):
    t = pd.date_range("2018-01-01", periods=60, freq="h")
    path = _csv(tmp_path, pd.DataFrame({"timestamp": t, "site": "<img src=x onerror=alert(1)>'", "value": 1.0}))
    df, _, _ = intake.load_canonical(path, intake.inspect(path)["mapping"])
    assert not set("<>'\"") & set(df["sensor_id"].iloc[0])


def test_a_label_column_becomes_an_hourly_answer_key(tmp_path):
    t = pd.date_range("2018-01-01", periods=4, freq="30min")
    path = _csv(tmp_path, pd.DataFrame({"timestamp": t, "value": [1.0, 2, 3, 4], "label": ["ok", "ok", "ok", "bad"]}))
    _, truth, _ = intake.load_canonical(path, {"timestamp": "timestamp", "value": "value", "label": "label"})
    assert set(truth["label"]) >= {"anomaly"} and set(truth["label"]) <= {"anomaly", "clean", "mixed"}
    assert truth.groupby("timestamp")["label"].size().max() == 1


# -- the split --------------------------------------------------------------------

def test_two_years_or_more_hold_out_a_whole_year_of_quarters():
    df, _, _ = _as_canonical(_long(months=60))
    s = intake.propose_split(df)
    assert s["val_start"] == s["train_end"]
    held = df[df["timestamp"] >= s["val_start"]]["timestamp"]
    assert held.dt.quarter.nunique() == 4 and held.dt.to_period("Q").nunique() == 4, "every season, once"
    assert pd.Timestamp(s["val_start"]).month in (1, 4, 7, 10) and pd.Timestamp(s["val_start"]).day == 1
    assert not s["warnings"]


def test_a_short_record_says_what_its_validation_cannot_cover():
    df, _, _ = _as_canonical(_long(months=15))
    s = intake.propose_split(df)
    assert s["val_start"] and any("every season" in w for w in s["warnings"])


def test_too_short_a_record_holds_nothing_back_and_says_so():
    df, _, _ = _as_canonical(_long(months=4))
    s = intake.propose_split(df)
    assert s["val_start"] is None and s["train_end"] is None and "too short" in s["warnings"][0]


def test_a_sparse_last_quarter_does_not_count_as_a_quarter_of_validation():
    df, _, _ = _as_canonical(_long(months=60))
    s = intake.propose_split(df[df["timestamp"] <= "2019-10-05"])      # five days into a new quarter
    assert s["val_start"] == "2018-10-01 00:00:00", "four whole quarters, plus those few days"


def test_a_station_missing_from_one_side_is_named():
    df, _, _ = _as_canonical(_long(months=48))
    s = intake.propose_split(df[~((df["sensor_id"] == "B") & (df["timestamp"] > "2017-06-01"))])
    assert any("never validated" in w and "B" in w for w in s["warnings"])


def _as_canonical(df):
    return df.rename(columns={"site": "sensor_id", "param": "variable", "reading": "value"}), None, None


# -- reviewing in time order ------------------------------------------------------

def _dataset(tmp_path, months=30):
    """Stuck stretches every month on two stations, on disk with a chosen holdout."""
    t = pd.date_range("2016-01-01", periods=months * 30 * 24, freq="h")
    rows = []
    for s, phase in (("A", 0.0), ("B", 0.4)):
        v = 10 + 3 * np.sin(np.arange(len(t)) / 24 + phase) + 0.01 * np.arange(len(t)) % 2
        v = v.copy()
        for m in range(1, months):
            v[m * 720: m * 720 + 10] = v[m * 720]
        rows.append(pd.DataFrame({"timestamp": t, "sensor_id": s, "variable": "temp", "value": v}))
    data = tmp_path / "data"
    data.mkdir()
    pd.concat(rows).to_csv(data / "dirty.csv", index=False)
    return data


def _run(tmp_path, **kw):
    data = _dataset(tmp_path)
    st = AppState(knowledge_dir=tmp_path / "k", walk="Q")
    st.use_dataset(data)
    st.run_pipeline()
    assert st.status == "ready", st.error
    return st


def test_questions_only_come_from_training_and_the_holdout_never_loads(tmp_path):
    st = _run(tmp_path)
    assert st.val_start and st.train_end == st.val_start
    assert st.session.frame["timestamp"].max() < pd.Timestamp(st.val_start)
    assert max(p.timestamp for p in st.points) < st.val_start
    assert {st._period_of(p) for p in st.queue} == {st.period}, "one period at a time"


def test_an_update_leaves_reviewed_quarters_and_changes_only_later_ones(tmp_path):
    st = _run(tmp_path)
    first = st.period
    answered = st.queue[0]
    st.label_point(answered.id, "normal", "calm")
    reviewed_before = [p for p in st.points if st._period_of(p) == first]
    state_before = {p.id: (p.confidence, p.verdict, p.label) for p in reviewed_before}
    st.update_timeline()

    assert st.status == "ready", st.error
    assert st.period > first and st.frozen_until
    reviewed_after = {p.id: (p.confidence, p.verdict, p.label) for p in st.points if p.timestamp < st.frozen_until}
    assert reviewed_after == state_before, "a finished quarter stays exactly as it was reviewed"
    assert {st._period_of(p) for p in st.queue} == {st.period}

    # A later answer must not reach back either.
    st.label_point(st.queue[0].id, "anomaly", "stuck")
    assert {p.id: (p.confidence, p.verdict, p.label) for p in st.points if p.timestamp < st.frozen_until} == state_before


def test_a_restart_picks_up_where_it_left_off_with_reviewed_quarters_intact(tmp_path):
    st = _run(tmp_path)
    st.label_point(st.queue[0].id, "normal", "calm")
    st.update_timeline()
    frozen = {p.id: (p.confidence, p.label) for p in st.points if p.timestamp < st.frozen_until}

    again = AppState(knowledge_dir=tmp_path / "k", walk="Q")
    again.use_dataset(st.data_dir)
    again.run_pipeline()
    assert again.status == "ready", again.error
    assert (again.period, again.frozen_until) == (st.period, st.frozen_until)
    assert {p.id: (p.confidence, p.label) for p in again.points if p.timestamp < again.frozen_until} == frozen
    assert again.curve == st.curve


def test_each_period_is_measured_before_anyone_answers_about_it(tmp_path):
    st = _run(tmp_path)
    assert st.curve[0]["period"] == st.period and st.curve[0]["clean"]
    first = st.curve[0]
    st.label_point(st.queue[0].id, "normal", "calm")
    st.update_timeline()
    assert st.curve[0] == first, "the measurement is not overwritten by later knowledge"
    assert st.curve[1]["period"] == st.period and st.curve[1]["clean"] and st.curve[1]["answers"] == 1


def test_a_period_with_answers_already_in_memory_is_not_called_a_fair_test(tmp_path):
    st = _run(tmp_path)
    later = next(p for p in st.points if st._period_of(p) > st.period)
    st.memory.record_point(_answered(later), "old-session", source="human")
    st.curve = []
    st._record_period()
    assert not st.curve[0]["clean"]


def _answered(p):
    p.label, p.label_reason, p.labeled_by = "normal", "seen before", "someone"
    return p


def test_validation_scores_the_holdout_with_and_without_memory_and_changes_nothing(tmp_path):
    st = _run(tmp_path)
    st.label_point(st.queue[0].id, "normal", "calm")
    n_before = st.memory.stats()["n_decisions"]
    points_before = len(st.points)
    digest = _folder_digest(st.knowledge_dir, skip={"segments.json", "memory.sqlite-wal", "memory.sqlite-shm"})
    st.run_validation()

    assert st.error == "" and st.status == "ready"
    v = st.validation
    assert v["period"][0] == st.val_start[:10] and not v["scored"] and v["looks"] == 1
    assert v["with_memory"]["flagged"] and v["without_memory"]["flagged"]
    assert v["n_answers_inside"] == 0
    assert st.memory.stats()["n_decisions"] == n_before and len(st.points) == points_before
    assert _folder_digest(st.knowledge_dir, skip={"segments.json", "memory.sqlite-wal", "memory.sqlite-shm"}) == digest
    st.run_validation()
    assert st.validation["looks"] == 2, "repeat looks are counted"


def _folder_digest(folder: Path, skip) -> str:
    h = hashlib.sha1()
    for f in sorted(folder.rglob("*")):
        if f.is_file() and f.name not in skip:
            h.update(f.name.encode() + f.read_bytes())
    return h.hexdigest()


def test_an_answer_inside_the_holdout_is_reported(tmp_path):
    st = _run(tmp_path)
    p = AnomalyPoint(id="x", sensor_id="A", variable="temp", detector="flatline",
                     timestamp=str(pd.Timestamp(st.val_start) + pd.Timedelta(days=3)),
                     value=1.0, evidence={"value": 1.0, "month": 1, "run_length": 8})
    st.memory.record_point(_answered(p), "old-session", source="human")
    st.run_validation()
    assert st.validation["n_answers_inside"] == 1


def test_changing_the_split_restarts_the_periods_but_keeps_answers(tmp_path):
    st = _run(tmp_path)
    st.label_point(st.queue[0].id, "normal", "calm")
    st.update_timeline()
    n = st.memory.stats()["n_decisions"]
    out = st.set_split("2016-01-01", "2017-01-01")
    assert out["ok"] and st.val_start == "2017-01-01 00:00:00"
    assert st.frozen_until is None and st.curve == [] and not st.points
    assert st.memory.stats()["n_decisions"] == n
    assert not st.set_split("2018-01-01", "2017-01-01")["ok"]


# -- an upload runs end to end ----------------------------------------------------

def test_an_uploaded_file_runs_with_error_codes_caught_and_no_foreign_limits(tmp_path):
    t = pd.date_range("2016-01-01", periods=30 * 30 * 24, freq="h")
    rows = []
    for s in ("Up", "Down"):
        v = 1000 + 50 * np.sin(np.arange(len(t)) / 24)      # far outside any river's stage limit
        v[500] = -9999.0
        rows.append(pd.DataFrame({"when": t, "gauge": s, "flow_lps": v}))
    upload = tmp_path / "up"
    upload.mkdir()
    pd.concat(rows).to_csv(upload / "original.csv", index=False)
    seen = intake.inspect(upload / "original.csv")
    assert seen["ok"], seen["error"]
    intake.save_dataset(upload, "up", seen["mapping"], seen["split"])

    before = domain.DOMAIN_NAME
    try:
        st = AppState(knowledge_dir=upload / "knowledge", walk="Q", checks=["from another river"])
        st.use_dataset(upload)
        assert st.checks == [] and domain.VALID_RANGES == {}
        st.run_pipeline()
        assert st.status == "ready", st.error
        by = {}
        for p in st.points:
            by[p.detector] = by.get(p.detector, 0) + 1
        assert by.get("sentinel") == 2 and "impossible" not in by
        assert st.memory is not None and (upload / "knowledge" / "memory.sqlite").exists()
    finally:
        domain.activate(before)


def test_keeping_the_proposed_split_keeps_its_reasons_and_warnings(tmp_path, monkeypatch):
    from webapp import server

    monkeypatch.setattr(server, "UPLOADS", tmp_path)
    folder = tmp_path / "short"
    folder.mkdir()
    _long(months=15).to_csv(folder / "original.csv", index=False)
    cut = intake.inspect(folder / "original.csv")["split"]["train_end"]
    before = domain.DOMAIN_NAME
    try:
        assert server._use_upload({"id": "short", "train_end": cut[:10]})["ok"]
        saved = server.STATE._metadata()["review_split"]
        assert saved["warnings"] and saved["reasons"] != ["You set this split."]
    finally:
        domain.activate(before)


# -- zooming the whole record -----------------------------------------------------

def test_zooming_in_shows_every_hour_and_a_click_lists_the_flags_with_where_review_stands(tmp_path, monkeypatch):
    from webapp import server

    st = _run(tmp_path)
    monkeypatch.setattr(server, "STATE", st)
    server._CACHE.clear()
    whole = server.timeline("temp", "checks")
    assert whole["bins"] == server.TIMELINE_BINS and not whole["hourly"]

    flagged = next(p for p in st.points if p.detector == "flatline")
    t = pd.Timestamp(flagged.timestamp)
    near = server.timeline("temp", "checks", str(t - pd.Timedelta(hours=12)), str(t + pd.Timedelta(hours=12)))
    assert near["hourly"] and near["bins"] == 25 and near["t0"] == str(t - pd.Timedelta(hours=12))
    assert sum(s["n_marked"] for s in near["stations"]) >= 1

    st.label_point(flagged.id, "normal", "calm")
    r = server.readings(flagged.sensor_id, "temp", str(t - pd.Timedelta(hours=6)), str(t + pd.Timedelta(hours=6)))
    row = next(f for f in r["flags"] if f["t"] == flagged.timestamp[:16])
    assert "flatline" in row["checks"] and row["decided"] == "normal" and row["by"] == "you"
    assert len(r["t"]) == 13 and r["red"][6]


def test_the_detail_never_reveals_anything_inside_the_holdout(tmp_path, monkeypatch):
    from webapp import server

    st = _run(tmp_path)
    monkeypatch.setattr(server, "STATE", st)
    server._CACHE.clear()
    t = pd.Timestamp(st.val_start)
    r = server.readings("A", "temp", str(t - pd.Timedelta(days=2)), str(t + pd.Timedelta(days=60)))
    assert r["end"] == str(t - pd.Timedelta(days=2) + server.DETAIL_MAX), "capped at two weeks"
    assert all(f["t"] < st.val_start[:16] for f in r["flags"])
    assert not any(red for x, red in zip(r["t"], r["red"]) if x >= st.val_start[:16])
