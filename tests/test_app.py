"""Answers given in the application (src/webapp/state.py)."""

from pathlib import Path

import numpy as np
import pandas as pd

from review.memory import MemoryStore
from review.points import AnomalyPoint
from review.technician import TechnicianReviewer
from webapp.state import RECORD, AppState


def _stretch(n=12, start_hour=0):
    """A 12-hour stuck stretch on one sensor, as the checks would report it."""
    pts = []
    for i in range(n):
        h = start_hour + i
        p = AnomalyPoint(id=f"p{h}", sensor_id="S1", variable="water_temp", detector="flatline",
                         timestamp=f"2019-01-10 {h:02d}:00:00", value=0.0, run_index=0,
                         run_length=n, run_position=i,
                         evidence={"value": 0.0, "month": 1, "run_length": n, "robust_z_local": 0.0})
        p.confidence, p.verdict = 0.7, "dubious"
        pts.append(p)
    return pts


def _state(tmp_path: Path, points) -> AppState:
    st = AppState(data_dir=tmp_path, knowledge_dir=tmp_path / "k")
    st.memory = MemoryStore(tmp_path / "m.sqlite")
    st.points, st.queue = points, list(points)
    return st


def test_marking_part_of_a_stretch_answers_both_parts_as_two_votes(tmp_path):
    pts = _stretch()
    st = _state(tmp_path, pts)
    out = st.label_range("p5", "2019-01-10 03:00", "2019-01-10 07:00", "sensor fouled mid-morning")

    assert out["ok"] and out["n_errors"] == 5 and out["n_fine"] == 7
    assert [p.label for p in pts] == ["normal"] * 3 + ["anomaly"] * 5 + ["normal"] * 4
    # Two judgements, two votes: the asked reading and one on the other side.
    direct = [p.id for p in pts if p.label_source == "human"]
    assert len(direct) == 2 and "p5" in direct
    counts = st.memory.calibration()[("flatline", "S1", "water_temp")]
    assert counts == {"confirmed": 1, "rejected": 1}
    assert not st.queue, "answered readings leave the queue"


def test_readings_beyond_the_chart_and_earlier_answers_are_left_alone(tmp_path):
    pts = _stretch()
    pts[0].label, pts[0].label_source = "anomaly", "ledger"     # decided last week
    st = _state(tmp_path, pts)
    out = st.label_range("p5", "2019-01-10 04:00", "2019-01-10 06:00", "",
                         view_start="2019-01-10 00:00", view_end="2019-01-10 09:00")

    assert out["ok"]
    assert pts[0].label == "anomaly" and pts[0].label_source == "ledger"
    assert all(p.label is None for p in pts[10:]), "unseen readings must stay undecided"
    assert [p.label for p in pts[1:10]] == ["normal"] * 3 + ["anomaly"] * 3 + ["normal"] * 3


def test_marking_outside_the_stretch_saves_nothing(tmp_path):
    pts = _stretch()
    st = _state(tmp_path, pts)
    out = st.label_range("p5", "2019-01-11 00:00", "2019-01-11 05:00", "")
    assert not out["ok"] and all(p.label is None for p in pts)


def _with_record(tmp_path: Path, split: str = "learn") -> tuple[AppState, list]:
    """Three flagged readings and the technician's record of them: removed, accepted, unclear."""
    pts = _stretch(n=3)
    truth = pd.DataFrame({
        "timestamp": pd.to_datetime(["2019-01-10 00:00", "2019-01-10 01:00", "2019-01-10 02:00"]),
        "sensor_id": "S1", "variable": "water_temp",
        "label": ["anomaly", "clean", "mixed"], "action": ["deleted", "kept", "kept"],
        "code": [2.0, np.nan, np.nan], "corrected": [np.nan, 0.0, 0.0], "raw": [0.0, 0.0, 0.0],
    })
    st = _state(tmp_path, pts)
    st.truth, st.answer_key, st.split = truth, TechnicianReviewer(truth, name=RECORD), split
    return st, pts


def test_the_record_answers_the_batch_as_itself_and_skips_what_it_cannot_settle(tmp_path):
    st, pts = _with_record(tmp_path)
    out = st.autofill()

    assert out["ok"] and out["answered"] == 2 and out["skipped"] == 1 and out["n_errors"] == 1
    assert [p.label for p in pts] == ["anomaly", "normal", None]
    assert "removed it" in pts[0].label_reason
    rows = [tuple(r) for r in st.memory._conn.execute("SELECT reviewer, source FROM decisions")]
    assert rows == [(RECORD, "oracle")] * 2, "the ledger says the record answered, not the analyst"
    assert st.answer_counts() == {"you": 0, "record": 2, "stretch": 0, "memory": 0}
    assert "p2" in st.unanswerable and all(p.id != "p2" for p in st.queue), "not asked again"
    assert st.progress[-1]["event"] == "Answered 2 from the record"
    assert st.progress[-1]["precision"] == 1.0


def test_the_record_never_answers_on_test_data(tmp_path):
    st, pts = _with_record(tmp_path, split="test_later_year")
    out = st.autofill()
    assert not out["ok"] and all(p.label is None for p in pts)
    assert st.memory.stats()["n_decisions"] == 0


def test_answers_given_before_a_rerun_still_reach_rule_writing(tmp_path):
    pts = _stretch(n=3)
    st = _state(tmp_path, pts)
    st.provider = object()                       # the LLM version
    st.label_point("p1", "anomaly", "sensor buried in ice")

    # What run_pipeline does: keep the unwritten answers, then take the new
    # pass, where the answer comes back recalled from the ledger.
    st.pending_rules = st.answers_for_rules()
    st.points = _stretch(n=3)
    st.points[1].label, st.points[1].label_source = "anomaly", "ledger"

    fresh = st.answers_for_rules()
    assert [p.id for p in fresh] == ["p1"] and fresh[0].label_reason == "sensor buried in ice"
    st.distilled_ids.add("p1")
    assert st.answers_for_rules() == [], "nothing is written up twice"
