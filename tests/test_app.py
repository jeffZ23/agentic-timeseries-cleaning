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
    assert out["update_due"], "a batch answered from the record updates the timeline"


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


def test_a_finished_batch_asks_for_an_update(tmp_path):
    pts = _stretch(n=12)
    st = _state(tmp_path, pts)
    st.batch_size = 2
    assert not st.label_point("p0", "normal", "")["update_due"]
    assert st.label_point("p1", "normal", "")["update_due"]


def test_the_update_summary_says_what_changed_and_why(tmp_path):
    from review.knowledge import KnowledgeBase, make_item

    st = _state(tmp_path, [])
    st.knowledge = KnowledgeBase(tmp_path / "k")
    rule = make_item(kind="rule", statement="Winter stuck readings are ice", scope={"detector": "flatline"},
                     action="suppress", rationale="", author="a", session_id="s", origin="distilled")
    st.knowledge.add(rule)
    st.knowledge.load()
    old = _stretch(n=6)
    old[0].label, old[0].label_source = "normal", "human"          # the answer given
    before = {p.id: (p.label, p.verdict, p.confidence, p.detector, p.timestamp, p.label_source) for p in old}

    new = _stretch(n=5)                                            # p5 is no longer flagged
    new[0].label, new[0].label_source = "normal", "ledger"
    new[1].confidence, new[1].verdict = 0.05, "likely_false"       # dismissed by the rule
    new[1].evidence["rule"] = rule.id
    new[2].confidence, new[2].verdict = 0.95, "definite"           # confirmed by similar answers
    new[3].confidence = 0.75                                       # moved, same lean as before
    new[4].confidence = 0.3                                        # flipped: leaned error, now fine
    st.points = new

    out = st._what_changed(before, 1, {"ok": True, "rules": [{"id": rule.id, "statement": rule.statement, "action": "suppress"}]})
    assert (out["settled_error"], out["settled_fine"], out["no_longer_flagged"], out["rescored"]) == (1, 1, 1, 1)
    assert out["no_longer_flagged_by_check"] == {"flatline": 1}
    assert out["leans_fine"] == 1 and out["leans_error"] == 0
    assert out["later"] == 4, "the answer was at the first hour; the four changes are after it"
    assert out["rules_written"][0]["n_settled"] == 1
    assert {e["cause"] for e in out["examples"]} == {f"Rule: {rule.statement}", "Similar past answers"}


def test_a_rule_turned_off_acts_on_nothing_and_stays_off(tmp_path):
    from review.knowledge import KnowledgeBase, make_item

    def rule():
        return make_item(kind="rule", statement="Stuck is fine", scope={"detector": "flatline"},
                         action="suppress", rationale="", author="a", session_id="s")

    kb = KnowledgeBase(tmp_path)
    kb.add(rule())
    kb.load()
    pts = _stretch(n=1)
    assert kb.apply(pts)["n_shifted"] == 1
    assert kb.set_disabled(rule().id)
    kb.load()
    assert kb.apply(_stretch(n=1))["n_shifted"] == 0
    kb.add(rule())                                  # proposed again by a later batch
    kb.load()
    assert kb.items[0].disabled and kb.items[0].n_supporting == 2


def test_questions_avoid_readings_like_ones_already_answered(tmp_path):
    from review.points import select_active_batch

    def flag(i, month, value):
        p = AnomalyPoint(id=f"f{i}", sensor_id=f"S{i}", variable="water_temp", detector="flatline",
                         timestamp=f"2019-{month:02d}-10 00:00:00", value=value,
                         evidence={"value": value, "month": month, "run_length": 12, "robust_z_local": value})
        p.confidence, p.verdict = 0.5, "dubious"
        return p

    winter, summer = flag(1, 1, 0.0), flag(2, 7, 20.0)
    done = flag(3, 1, 0.0)
    done.label = "normal"
    assert select_active_batch([winter, summer], budget=1, answered=[done])[0] is summer
    assert len(select_active_batch([winter, summer], budget=2, answered=[done])) == 2, "asked late, not never"


def test_walking_forward_asks_one_period_and_moves_on(tmp_path):
    jan, apr = _stretch(n=2), _stretch(n=2, start_hour=4)
    for p in apr:
        p.timestamp = p.timestamp.replace("2019-01", "2019-04")
    for p in apr:
        p.id += "x"
    st = _state(tmp_path, jan + apr)
    st.set_walk("Q")
    assert st.period == "2019Q1" and {p.timestamp[:7] for p in st.queue} == {"2019-01"}
    assert st._next_period(after="2019Q1") == "2019Q2"
    assert st._next_period(after="2019Q2") is None


class _FakeProvider:
    """Stands in for Claude: proposes one rule from the answers."""

    def __init__(self, fail=False):
        self.fail = fail

    def complete(self, system, user_message):
        if self.fail:
            raise RuntimeError("no credit")
        return ('[{"kind": "rule", "statement": "These stuck readings are fine", "action": "suppress", '
                '"scope": {"detector": "flatline", "sensor_id": "S1", "variable": "turbidity"}, "rationale": "answers"}]')


def _dataset(tmp_path):
    """A small panel with one stuck stretch, on disk as the app reads it."""
    from conftest import smooth_panel

    df = smooth_panel()
    series = df[df["sensor_id"] == df["sensor_id"].iloc[0]].index[100:130]
    df.loc[series, "value"] = df.loc[series[0], "value"]
    data = tmp_path / "data"
    data.mkdir()
    df.to_csv(data / "dirty.csv", index=False)
    return data, str(df["sensor_id"].iloc[0])


def _labelled_state(tmp_path, provider):
    data, sensor = _dataset(tmp_path)
    st = AppState(data_dir=data, knowledge_dir=tmp_path / "k", provider=provider)
    st.run_pipeline()
    assert st.status == "ready", st.error
    stuck = [p for p in st.points if p.detector == "flatline" and p.sensor_id == sensor]
    for p in stuck[:2]:
        st.label_point(p.id, "normal", "calm period")
    return st, stuck


def test_the_update_writes_rules_rescans_and_keeps_every_answer(tmp_path):
    st, stuck = _labelled_state(tmp_path, _FakeProvider())
    st.update_timeline()

    assert st.status == "ready" and st.answers_since_update == 0
    assert st.last_update["n_answers"] == 2
    assert [r["action"] for r in st.last_update["rules_written"]] == ["suppress"]
    assert st.answers_for_rules() == [], "those answers are written up"
    now = {p.id: p for p in st.points}
    assert all(now[p.id].label == "normal" for p in stuck[:2]), "answers survive the re-scan"


def test_a_failed_rule_write_still_updates_and_keeps_the_answers_for_next_time(tmp_path):
    st, stuck = _labelled_state(tmp_path, _FakeProvider(fail=True))
    st.update_timeline()

    assert st.status == "ready"
    assert "no credit" in st.last_update["rules_error"]
    assert len(st.answers_for_rules()) == 2


def test_a_stalled_model_call_is_bounded():
    from llm.anthropic_provider import AnthropicProvider

    p = AnthropicProvider("m", api_key="not-a-key", extra={"timeout": 120, "max_retries": 0, "temperature": 0})
    assert p.client.timeout == 120 and p.client.max_retries == 0
    assert p.extra == {"temperature": 0}, "request options still reach each call"
