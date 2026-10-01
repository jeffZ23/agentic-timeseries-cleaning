"""Golden set for learning from answers: the properties that make it safe.

These are the guarantees an agency relies on. Each is a small, exact scenario:
a repeat is recalled, a disagreement is surfaced not averaged, calibration
waits for evidence and then moves a bounded step, a single voice can never
promote a rule to act alone, a model-written rule can only move a check the way
its evidence points, and past answers steer similar new readings.
"""

import json

from review.distill import _consistent, distill_points
from review.knowledge import KnowledgeBase, KnowledgeItem, make_item
from review.loop import recall_points
from review.memory import MIN_EVIDENCE, MemoryStore
from review.points import AnomalyPoint, classify, propagate_labels


def _point(pid="p1", detector="spike", sensor="S1", variable="turbidity", value=10.0,
           month=6, z=8.0, run=1, conf=0.6, label=None, who="alice") -> AnomalyPoint:
    p = AnomalyPoint(
        id=pid, sensor_id=sensor, variable=variable, detector=detector, value=value,
        timestamp=f"2019-{month:02d}-15 12:00:00", run_length=run,
        evidence={"value": value, "month": month, "hour": 12, "robust_z_local": z,
                  "robust_z_series": z / 2, "network_residual_z": None,
                  "pct_in_series": 0.9, "run_length": run, "peers_informative": False},
    )
    p.confidence, p.verdict = conf, classify(conf)
    if label:
        p.label, p.labeled_by, p.label_source, p.label_reason = label, who, "human", "because"
    return p


def _answer(mem, label, who="alice", session="s1", **kw) -> AnomalyPoint:
    p = _point(label=label, who=who, **kw)
    mem.record_point(p, session, source="human")
    return p


# --- the ledger -------------------------------------------------------------

def test_an_answered_reading_is_recalled_and_not_asked_again(tmp_path):
    mem = MemoryStore(tmp_path / "m.sqlite")
    _answer(mem, "normal", pid="r1")
    again = _point(pid="r1")
    assert recall_points([again], mem) == 1
    assert again.label == "normal" and again.label_source == "ledger"


def test_reviewer_disagreement_is_a_conflict_not_a_coin_flip(tmp_path):
    mem = MemoryStore(tmp_path / "m.sqlite")
    _answer(mem, "normal", who="alice", pid="r1")
    _answer(mem, "anomaly", who="bob", pid="r1")
    r = mem.recall("r1")
    assert r.conflict and r.verdict is None
    assert recall_points([_point(pid="r1")], mem) == 0, "a disagreement must go back to a person"


def test_an_answer_extended_to_a_stretch_counts_once(tmp_path):
    mem = MemoryStore(tmp_path / "m.sqlite")
    p = _answer(mem, "normal", pid="anchor")
    for i in range(10):   # "apply my answer to all readings in this stretch"
        mate = _point(pid=f"mate{i}", label="normal")
        mem.record_point(mate, "s1", source="stretch")
    assert recall_points([_point(pid="mate3")], mem) == 1, "stretch answers still settle readings"
    counts = mem.calibration()[("spike", "S1", "turbidity")]
    assert counts["rejected"] == 1, "one judgement must not calibrate like eleven"
    assert [e["id"] for e in mem.labeled_examples()] == [p.id]


# --- calibration -------------------------------------------------------------

def test_calibration_waits_for_evidence_then_tightens_one_bounded_step(tmp_path):
    mem = MemoryStore(tmp_path / "m.sqlite")
    defaults = {"spike": {"n_sigma": 5.0}}
    for i in range(MIN_EVIDENCE - 1):
        _answer(mem, "normal", pid=f"r{i}")
    assert mem.build_policy(defaults).overrides == {}, "acted before there was evidence"
    _answer(mem, "normal", pid="last")
    pol = mem.build_policy(defaults)
    assert pol.params("spike", "S1", "turbidity", {"n_sigma": 5.0})["n_sigma"] == 7.5
    assert pol.params("spike", "S2", "turbidity", {"n_sigma": 5.0})["n_sigma"] == 5.0
    assert pol.changes and pol.changes[0]["rejected"] == MIN_EVIDENCE


def test_confirmations_never_loosen_a_check(tmp_path):
    mem = MemoryStore(tmp_path / "m.sqlite")
    for i in range(15):
        _answer(mem, "anomaly", pid=f"r{i}", sensor=f"S{i % 3}")
    assert mem.build_policy({"spike": {"n_sigma": 5.0}}).overrides == {}


def test_network_wide_tightening_needs_many_stations(tmp_path):
    mem = MemoryStore(tmp_path / "m.sqlite")
    for i in range(12):   # two stations only: not network-wide evidence
        _answer(mem, "normal", pid=f"a{i}", sensor=f"S{i % 2}", variable=f"v{i % 4}")
    assert ("spike", "*", "*") not in mem.build_policy({"spike": {"n_sigma": 5.0}}).overrides
    for i in range(6):
        _answer(mem, "normal", pid=f"b{i}", sensor="S2", variable=f"v{i % 4}")
    pol = mem.build_policy({"spike": {"n_sigma": 5.0}})
    assert pol.params("spike", "S9", "other", {"n_sigma": 5.0})["n_sigma"] == 7.5


# --- rules: confidence is earned, and graded --------------------------------

def _rule(kb_dir, author, session, action="suppress", scope=None, **kw) -> KnowledgeItem:
    kb = KnowledgeBase(kb_dir)
    kb.add(make_item(kind="rule", statement="x is fine", rationale="", author=author,
                     session_id=session, action=action,
                     scope=scope or {"detector": "spike", "sensor_id": "S1"}, **kw))
    return kb.load().items[0]


def test_one_session_or_one_person_never_earns_high(tmp_path):
    assert _rule(tmp_path, "alice", "s1").confidence == "medium"
    for s in ("s2", "s3"):
        item = _rule(tmp_path, "alice", s)
    assert item.n_supporting == 3 and item.confidence == "medium", "one voice repeated is still one voice"


def test_three_sessions_from_two_people_earn_high_and_settle_readings(tmp_path):
    _rule(tmp_path, "alice", "s1")
    _rule(tmp_path, "bob", "s2")
    item = _rule(tmp_path, "alice", "s3")
    assert item.confidence == "high"
    p = _point()
    assert KnowledgeBase(tmp_path).load().apply([p])["n_settled"] == 1
    assert p.label == "normal" and p.label_source == "rule"


def test_a_medium_rule_only_leans_a_decision(tmp_path):
    _rule(tmp_path, "alice", "s1")
    p = _point(conf=0.6)
    out = KnowledgeBase(tmp_path).load().apply([p])
    assert out == {"n_settled": 0, "n_shifted": 1}
    assert p.label is None and abs(p.confidence - 0.35) < 1e-9


def test_rule_conditions_on_value_month_and_stretch_length():
    ice = KnowledgeItem(id="ice", kind="rule", statement="near 0 C in winter is ice",
                        action="suppress", scope={"detector": "flatline", "variable": "water_temp",
                                                  "months": [12, 1, 2], "value_min": -0.5,
                                                  "value_max": 0.5, "min_run_length": 6})
    winter = _point(detector="flatline", variable="water_temp", value=0.0, month=1, run=24)
    summer = _point(detector="flatline", variable="water_temp", value=0.0, month=7, run=24)
    warm = _point(detector="flatline", variable="water_temp", value=4.0, month=1, run=24)
    brief = _point(detector="flatline", variable="water_temp", value=0.0, month=1, run=3)
    assert ice.matches(winter)
    assert not any(ice.matches(p) for p in (summer, warm, brief))


def test_a_person_written_rule_may_set_a_threshold_either_way(tmp_path):
    mem = MemoryStore(tmp_path / "m.sqlite")
    for i in range(12):   # calibration: stricter everywhere
        _answer(mem, "normal", pid=f"r{i}", sensor=f"S{i % 3}", variable=f"v{i % 2}")
    rule = make_item(kind="sensor_note", statement="S7 is a reference-grade unit",
                     scope={"detector": "spike", "sensor_id": "S7"}, action="advisory",
                     rationale="", author="jeff", session_id="s1", detector_params={"n_sigma": 4.0})
    pol = mem.build_policy({"spike": {"n_sigma": 5.0}}, rules=[rule])
    assert pol.params("spike", "S0", "v0", {"n_sigma": 5.0})["n_sigma"] == 7.5
    assert pol.params("spike", "S7", "v0", {"n_sigma": 5.0})["n_sigma"] == 4.0


def _distilled(action, scope, params) -> KnowledgeItem:
    return make_item(kind="rule", statement="s", scope=scope, action=action, rationale="",
                     author="technician", session_id="s1", detector_params=params,
                     origin="distilled")


def test_a_model_written_suppress_rule_cannot_loosen_what_calibration_tightened(tmp_path):
    mem = MemoryStore(tmp_path / "m.sqlite")
    for i in range(6):   # calibration: stuck-sensor check on S1/ph 6 -> 12 hours
        _answer(mem, "normal", pid=f"f{i}", detector="flatline", variable="ph")
    rule = _distilled("suppress", {"detector": "flatline", "sensor_id": "S1", "variable": "ph"},
                      {"min_run": 8})
    pol = mem.build_policy({"flatline": {"min_run": 6}}, rules=[rule])
    assert pol.params("flatline", "S1", "ph", {"min_run": 6})["min_run"] == 12


def test_a_model_written_threshold_needs_a_whole_series_scope(tmp_path):
    mem = MemoryStore(tmp_path / "m.sqlite")
    rule = _distilled("suppress", {"detector": "flatline", "sensor_id": "S1", "variable": "ph",
                                   "value_min": 8.2, "value_max": 8.4}, {"min_run": 20})
    pol = mem.build_policy({"flatline": {"min_run": 6}}, rules=[rule])
    assert pol.params("flatline", "S1", "ph", {"min_run": 6})["min_run"] == 6


def test_differently_worded_rules_with_the_same_behaviour_merge(tmp_path):
    kb = KnowledgeBase(tmp_path)
    for i, text in enumerate(["Spikes at S1 are fine.", "S1 spike flags are false alarms."]):
        kb.add(make_item(kind="rule", statement=text, scope={"detector": "spike", "sensor_id": "S1"},
                         action="suppress", rationale="", author="alice", session_id=f"s{i}"))
    items = kb.load().items
    assert len(items) == 1 and items[0].n_supporting == 2


# --- rule-writing: direction is checked, not trusted --------------------------

def test_a_rule_pointing_against_the_answers_is_refused():
    confirmed = [_point(pid=f"c{i}", label="anomaly") for i in range(3)]
    suppress = make_item(kind="rule", statement="s", scope={"detector": "spike"}, action="suppress",
                         rationale="", author="a", session_id="s")
    assert not _consistent(suppress, confirmed)[0]
    confirm = make_item(kind="rule", statement="s", scope={"detector": "spike"}, action="confirm",
                        rationale="", author="a", session_id="s")
    assert _consistent(confirm, confirmed)[0]


def test_an_acting_rule_must_match_some_answer_but_advice_need_not():
    answers = [_point(label="normal")]
    elsewhere = {"detector": "flatline", "sensor_id": "S9"}
    for action, ok in (("suppress", False), ("advisory", True)):
        item = make_item(kind="rule", statement="s", scope=elsewhere, action=action,
                         rationale="", author="a", session_id="s")
        assert _consistent(item, answers)[0] is ok


class _FakeModel:
    """Stands in for the API: returns a fixed reply and records the prompt."""

    def __init__(self, reply):
        self.reply, self.prompts = reply, []

    def complete(self, *, system, user_message):
        self.prompts.append(user_message)
        return self.reply


def test_rule_writing_keeps_safe_rules_and_reports_refused_ones(tmp_path):
    answers = [_point(pid=f"n{i}", label="normal", who="technician") for i in range(3)]
    reply = json.dumps([
        {"kind": "rule", "statement": "S1 turbidity spikes are false alarms.", "action": "suppress",
         "scope": {"detector": "spike", "sensor_id": "S1", "variable": "turbidity"}, "rationale": "3 of 3"},
        {"kind": "rule", "statement": "Everything is fine.", "action": "suppress", "scope": {},
         "rationale": "no scope"},
        {"kind": "rule", "statement": "Bad key.", "action": "suppress",
         "scope": {"detector": "spike", "colour": "red"}, "rationale": ""},
    ])
    model = _FakeModel(reply)
    kb = KnowledgeBase(tmp_path)
    out = distill_points(answers, model, kb, "s1",
                         history=[{"detector": "spike", "sensor": "S1", "variable": "turbidity",
                                   "confirmed": 0, "rejected": 7}])
    assert out["n_items"] == 1 and len(out["rejected"]) == 2
    item = kb.load().items[0]
    assert item.origin == "distilled" and item.author == "technician"
    assert "prior_history" in model.prompts[0], "earlier sessions must reach the model"


def test_history_digest_covers_earlier_sessions_only(tmp_path):
    mem = MemoryStore(tmp_path / "m.sqlite")
    for i in range(3):
        _answer(mem, "normal", pid=f"old{i}", session="earlier")
    now = _answer(mem, "anomaly", pid="new", session="now")
    digest = mem.history_digest([now], exclude_session="now")
    assert digest == [{"detector": "spike", "sensor": "S1", "variable": "turbidity",
                       "confirmed": 0, "rejected": 3, "n_sessions": 1,
                       "reviewers": ["alice"], "example_reasons": ["because"]}]


# --- past answers steer new readings ------------------------------------------

def test_past_answers_steer_similar_new_readings_in_a_new_dataset(tmp_path):
    mem = MemoryStore(tmp_path / "m.sqlite")
    for i in range(8):   # last year: modest spikes here were all false alarms
        _answer(mem, "normal", pid=f"old{i}", z=7.0 + 0.1 * i)
    similar = _point(pid="new-similar", z=7.3, conf=0.6)
    different = _point(pid="new-different", z=40.0, run=12, month=12, conf=0.6)
    propagate_labels([similar, different], examples=mem.labeled_examples())
    assert similar.confidence < 0.5, "close past answers should have flipped this call"
    assert similar.confidence < different.confidence
    assert similar.label is None, "past answers inform; they never decide on their own"
