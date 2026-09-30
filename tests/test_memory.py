"""Golden set for the memory tiers: the properties that make learning safe.

These are the guarantees an agency relies on. Each is a small, exact scenario:
a repeat is recalled, a disagreement is surfaced not averaged, calibration
waits for evidence and then moves bounded, and a single voice can never
promote a rule to act on its own.
"""

from review.candidates import AnomalyEvent
from review.knowledge import KnowledgeBase, KnowledgeItem, make_item
from review.memory import MIN_EVIDENCE, MemoryStore


def _event(eid="e1", detector="spike", sensor="S1", variable="pm25", **kw) -> AnomalyEvent:
    e = AnomalyEvent(
        id=eid, sensor_id=sensor, variable=variable, detector=detector,
        start="2024-06-01 00:00:00", end="2024-06-01 02:00:00", n_points=3,
        runs=[["2024-06-01 00:00:00", "2024-06-01 02:00:00"]], confidence=0.5, verdict="dubious",
    )
    for k, v in kw.items():
        setattr(e, k, v)
    return e


def _decided(e: AnomalyEvent, verdict: str, who: str, reason="because") -> AnomalyEvent:
    e.human_verdict, e.human_reason, e.reviewed_by, e.reviewed_at = verdict, reason, who, "t"
    return e


# --- episodic --------------------------------------------------------------

def test_exact_repeat_is_recalled_and_not_asked_again(tmp_path):
    mem = MemoryStore(tmp_path / "m.sqlite")
    mem.record(_decided(_event(), "rejected", "alice", "fireworks"), "s1", "human")

    again = _event()  # same content -> same id
    out = mem.apply_recall([again])
    assert out["n_recalled"] == 1
    assert again.human_verdict == "rejected"
    assert again.reviewed_by == "ledger:alice"
    assert "fireworks" in again.human_reason


def test_reviewer_disagreement_is_a_conflict_not_a_coin_flip(tmp_path):
    mem = MemoryStore(tmp_path / "m.sqlite")
    mem.record(_decided(_event(), "rejected", "alice"), "s1", "human")
    mem.record(_decided(_event(), "confirmed", "bob"), "s2", "human")

    e = _event()
    out = mem.apply_recall([e])
    assert out["n_conflicts"] == 1 and out["n_recalled"] == 0
    assert not e.is_settled, "a disagreement must stay open for a third opinion"
    assert "disagreed" in e.explanation


def test_system_never_learns_from_its_own_recalls(tmp_path):
    mem = MemoryStore(tmp_path / "m.sqlite")
    e = _decided(_event(), "rejected", "ledger:alice")
    mem.record(e, "s1", "recall")  # non-primary source
    assert mem.recall("e1").verdict is None, "an echo was treated as a primary decision"
    assert mem.calibration() == {}, "echoes must not feed calibration"


# --- calibration -----------------------------------------------------------

def test_calibration_waits_for_evidence_then_tightens_within_bounds(tmp_path):
    mem = MemoryStore(tmp_path / "m.sqlite")
    defaults = {"spike": {"n_sigma": 5.0}}

    # below the evidence threshold: no change, however lopsided
    for i in range(MIN_EVIDENCE - 1):
        mem.record(_decided(_event(eid=f"r{i}"), "rejected", "alice"), f"s{i}", "human")
    assert mem.build_policy(defaults).overrides == {}

    # one more rejection crosses the threshold -> stricter on that series only
    mem.record(_decided(_event(eid="rX"), "rejected", "alice"), "sX", "human")
    pol = mem.build_policy(defaults)
    p = pol.params("spike", "S1", "pm25", {"n_sigma": 5.0})
    assert p["n_sigma"] > 5.0 and p["n_sigma"] <= 10.0, "adjustment missing or unbounded"
    assert pol.params("spike", "S2", "pm25", {"n_sigma": 5.0})["n_sigma"] == 5.0, (
        "calibration leaked onto a series with no evidence"
    )
    assert any("rejected" in n for n in pol.notes), "every adjustment must carry a reason"


# --- semantic: the hard gate ------------------------------------------------

def test_single_session_can_never_produce_a_high_confidence_rule(tmp_path):
    kb = KnowledgeBase(tmp_path)
    item = make_item(kind="rule", statement="x is fine", scope={"detector": "spike"},
                     action="suppress", rationale="", author="alice", session_id="s1",
                     confidence="high")  # declared high -- must be ignored
    kb.add(item)
    loaded = kb.load().items[0]
    assert loaded.confidence == "medium"


def test_same_person_three_times_is_still_not_high(tmp_path):
    kb = KnowledgeBase(tmp_path)
    for s in ("s1", "s2", "s3"):
        kb.add(make_item(kind="rule", statement="x is fine", scope={"detector": "spike"},
                         action="suppress", rationale="", author="alice", session_id=s))
    loaded = kb.load().items[0]
    assert loaded.n_supporting == 3 and loaded.confidence == "medium"


def test_three_sessions_from_two_reviewers_earns_high_and_then_auto_resolves(tmp_path):
    kb = KnowledgeBase(tmp_path)
    for s, who in (("s1", "alice"), ("s2", "bob"), ("s3", "alice")):
        kb.add(make_item(kind="rule", statement="x is fine", scope={"detector": "spike"},
                         action="suppress", rationale="", author=who, session_id=s))
    kb.load()
    assert kb.items[0].confidence == "high"
    assert sorted(kb.items[0].reviewers) == ["alice", "bob"]

    e = _event()
    out = kb.apply([e])
    assert out["n_auto_resolved"] == 1 and e.human_verdict == "rejected"
    assert e.reviewed_by.startswith("knowledge:")


def test_medium_rule_is_advisory_only(tmp_path):
    kb = KnowledgeBase(tmp_path)
    kb.add(make_item(kind="rule", statement="x is fine", scope={"detector": "spike"},
                     action="suppress", rationale="", author="alice", session_id="s1"))
    kb.load()
    e = _event()
    assert kb.apply([e])["n_auto_resolved"] == 0 and not e.is_settled
    assert "x is fine" in kb.advisory_context(), "medium knowledge must still inform triage"


def test_rule_detector_params_reach_the_policy(tmp_path):
    kb = KnowledgeBase(tmp_path)
    kb.add(make_item(kind="sensor_note", statement="S1 is a noisy unit",
                     scope={"detector": "spike", "sensor_id": "S1"}, action="advisory",
                     rationale="", author="alice", session_id="s1",
                     detector_params={"n_sigma": 7.0}))
    mem = MemoryStore(tmp_path / "m.sqlite")
    pol = mem.build_policy({"spike": {"n_sigma": 5.0}}, rules=kb.load().items)
    assert pol.params("spike", "S1", "pm25", {"n_sigma": 5.0})["n_sigma"] == 7.0
    assert pol.params("spike", "S2", "pm25", {"n_sigma": 5.0})["n_sigma"] == 5.0


# --- distillation: action must agree with the evidence ----------------------

from review.distill import _verdict_consistency


def _rule(action, scope=None):
    return make_item(kind="rule", statement="s", scope=scope or {"detector": "impossible"},
                     action=action, rationale="", author="alice", session_id="s1")


def test_suppress_rule_contradicting_confirmed_flags_is_rejected():
    """The exact failure from the first live run: 'these are genuine faults'
    tagged suppress, which would auto-dismiss flags the expert confirmed."""
    reviewed = [_decided(_event(eid=f"e{i}", detector="impossible"), "confirmed", "alice") for i in range(3)]
    ok, why = _verdict_consistency(_rule("suppress"), reviewed)
    assert not ok and "should be 'confirm'" in why


def test_confirm_rule_contradicting_rejected_flags_is_rejected():
    reviewed = [_decided(_event(eid=f"e{i}", detector="impossible"), "rejected", "alice") for i in range(3)]
    ok, why = _verdict_consistency(_rule("confirm"), reviewed)
    assert not ok and "should be 'suppress'" in why


def test_action_matching_the_evidence_passes():
    reviewed = [_decided(_event(eid=f"e{i}", detector="impossible"), "rejected", "alice") for i in range(3)]
    assert _verdict_consistency(_rule("suppress"), reviewed) == (True, "")


def test_acting_rule_with_no_matching_evidence_is_rejected_but_advisory_passes():
    reviewed = [_decided(_event(eid="e1", detector="spike"), "confirmed", "alice")]
    ok, _ = _verdict_consistency(_rule("confirm", {"detector": "flatline"}), reviewed)
    assert not ok
    assert _verdict_consistency(_rule("advisory", {"detector": "flatline"}), reviewed) == (True, "")


# --- identity: agreement must accumulate across different wordings -----------

def test_differently_worded_rules_with_same_behaviour_merge(tmp_path):
    """Two sessions never phrase a rule identically. If identity followed the
    wording, n_supporting would be stuck at 1 and `high` unreachable."""
    kb = KnowledgeBase(tmp_path)
    kb.add(make_item(kind="rule", statement="Flatline flags are genuine stuck-sensor faults.",
                     scope={"detector": "flatline"}, action="confirm", rationale="six events",
                     author="alice", session_id="s1"))
    kb.add(make_item(kind="rule", statement="A value pinned constant for hours is a real fault.",
                     scope={"detector": "flatline"}, action="confirm", rationale="two more",
                     author="bob", session_id="s2"))
    items = kb.load().items
    assert len(items) == 1
    assert items[0].n_supporting == 2 and sorted(items[0].reviewers) == ["alice", "bob"]
    assert items[0].statement.startswith("Flatline flags"), "first wording must stay stable"
    assert "two more" in items[0].rationale, "later evidence must be kept"


def test_same_scope_opposite_actions_stay_separate(tmp_path):
    kb = KnowledgeBase(tmp_path)
    kb.add(make_item(kind="rule", statement="a", scope={"detector": "spike"}, action="confirm",
                     rationale="", author="alice", session_id="s1"))
    kb.add(make_item(kind="rule", statement="b", scope={"detector": "spike"}, action="suppress",
                     rationale="", author="alice", session_id="s2"))
    assert len(kb.load().items) == 2


# --- ledger digest feeds distillation ---------------------------------------

from review.distill import distill_session


class _CapturingProvider:
    """Records the prompt it is given and proposes nothing. No API calls."""
    def __init__(self): self.system = self.user_message = None
    def complete(self, *, system, user_message):
        self.system, self.user_message = system, user_message
        return "[]"


def test_history_digest_summarises_prior_sessions_only(tmp_path):
    mem = MemoryStore(tmp_path / "m.sqlite")
    # two earlier sessions, two reviewers, on SUB002/no2 drift
    mem.record(_decided(_event(eid="a", detector="drift", sensor="SUB002", variable="no2"),
                        "rejected", "alice", "tracks neighbours"), "s1", "human")
    mem.record(_decided(_event(eid="b", detector="drift", sensor="SUB002", variable="no2"),
                        "confirmed", "bob", "recalibrated in March"), "s2", "human")
    # the current session's row must be excluded, and so must system echoes
    mem.record(_decided(_event(eid="c", detector="drift", sensor="SUB002", variable="no2"),
                        "rejected", "carol"), "s3", "human")
    mem.record(_decided(_event(eid="d", detector="drift", sensor="SUB002", variable="no2"),
                        "rejected", "ledger:alice"), "s0", "recall")

    now = [_event(eid="c", detector="drift", sensor="SUB002", variable="no2"),
           _event(eid="z", detector="spike", sensor="URB001", variable="pm25")]  # no history
    digest = mem.history_digest(now, exclude_session="s3")

    assert len(digest) == 1, "series without prior decisions must not appear"
    d = digest[0]
    assert (d["detector"], d["sensor"], d["variable"]) == ("drift", "SUB002", "no2")
    assert d["confirmed"] == 1 and d["rejected"] == 1
    assert d["n_sessions"] == 2 and d["reviewers"] == ["alice", "bob"]
    assert set(d["example_reasons"]) == {"tracks neighbours", "recalibrated in March"}


def test_distillation_prompt_carries_the_ledger_digest(tmp_path):
    kb = KnowledgeBase(tmp_path)
    prov = _CapturingProvider()
    reviewed = [_decided(_event(eid="e1", detector="drift", sensor="SUB002", variable="no2"),
                         "rejected", "carol", "siting difference")]
    history = [{"detector": "drift", "sensor": "SUB002", "variable": "no2",
                "confirmed": 1, "rejected": 1, "n_sessions": 2,
                "reviewers": ["alice", "bob"], "example_reasons": ["tracks neighbours"]}]

    out = distill_session(reviewed, prov, kb, "s3", history=history)

    assert out["n_history_series"] == 1
    assert "prior_history" in prov.user_message
    assert '"n_sessions": 2' in prov.user_message and "tracks neighbours" in prov.user_message
    assert "prior_history" in prov.system, "the model must be told how to weigh history"
    # and without history the section is simply absent
    distill_session(reviewed, prov, kb, "s3")
    assert "prior_history" not in prov.user_message


def test_confirmations_without_a_written_reason_still_reach_distillation(tmp_path):
    """Seen live: an analyst removed 22 flags without typing reasons and the
    distiller saw none of them. A verdict is evidence even when silent."""
    kb = KnowledgeBase(tmp_path)
    prov = _CapturingProvider()
    silent = [_decided(_event(eid=f"e{i}", detector="flatline"), "confirmed", "jeff", reason="")
              for i in range(3)]
    out = distill_session(silent, prov, kb, "s1")
    assert out["n_reviewed"] == 3
    assert prov.user_message.count('"expert_verdict": "confirmed"') == 3


# --- calibration levels: broad adjustments need broad evidence --------------

def test_network_wide_calibration_needs_many_sensors_and_then_applies_everywhere(tmp_path):
    """Rejections spread over the network tighten the detector everywhere;
    the same number on one sensor tightens only that sensor."""
    mem = MemoryStore(tmp_path / "m.sqlite")
    defaults = {"spike": {"n_sigma": 5.0}}
    for i in range(10):   # all on ONE sensor: not a network pattern
        mem.record(_decided(_event(eid=f"a{i}", sensor="S1", variable=["pm25", "no2"][i % 2]),
                            "rejected", "jeff"), f"s{i}", "human")
    pol = mem.build_policy(defaults)
    assert ("spike", "*", "*") not in pol.overrides, "one sensor is not the network"
    assert ("spike", "S1", "*") in pol.overrides, "10 decisions over 2 variables is a sensor pattern"
    assert pol.params("spike", "S9", "pm25", {"n_sigma": 5.0})["n_sigma"] == 5.0

    mem2 = MemoryStore(tmp_path / "m2.sqlite")
    for i in range(12):   # spread over three sensors -> network-wide
        mem2.record(_decided(_event(eid=f"b{i}", sensor=f"S{i % 3}", variable=["pm25", "no2"][i % 2]),
                             "rejected", "jeff"), f"s{i}", "human")
    pol2 = mem2.build_policy(defaults)
    assert ("spike", "*", "*") in pol2.overrides
    assert pol2.params("spike", "S9", "pm25", {"n_sigma": 5.0})["n_sigma"] == 7.5
    assert any("network-wide" in n for n in pol2.notes)


def test_confirmations_never_loosen_a_detector(tmp_path):
    """Seen live: 14/15 confirmed spikes loosened n_sigma 5.0 -> 4.25 and every
    added flag was false. The queue shows the extremes; confirming them says
    nothing about the marginal readings nobody saw."""
    mem = MemoryStore(tmp_path / "m.sqlite")
    for i in range(30):
        mem.record(_decided(_event(eid=f"c{i}", sensor=f"S{i % 3}", variable="pm25"),
                            "confirmed", "jeff"), f"s{i}", "human")
    pol = mem.build_policy({"spike": {"n_sigma": 5.0}, "drift": {"min_offset": 2.0}})
    assert pol.overrides == {}, f"confirmations moved a threshold: {pol.notes}"


def test_an_expert_rule_pin_beats_the_statistic(tmp_path):
    mem = MemoryStore(tmp_path / "m.sqlite")
    for i in range(12):   # network says: too many false spikes -> 7.5 everywhere
        mem.record(_decided(_event(eid=f"b{i}", sensor=f"S{i % 3}", variable="pm25"),
                            "rejected", "jeff"), f"s{i}", "human")
    kb = KnowledgeBase(tmp_path)
    kb.add(make_item(kind="sensor_note", statement="S7 is a reference-grade unit",
                     scope={"detector": "spike", "sensor_id": "S7"}, action="advisory",
                     rationale="", author="jeff", session_id="s1", detector_params={"n_sigma": 4.0}))
    pol = mem.build_policy({"spike": {"n_sigma": 5.0}}, rules=kb.load().items)
    assert pol.params("spike", "S0", "pm25", {"n_sigma": 5.0})["n_sigma"] == 7.5
    assert pol.params("spike", "S7", "pm25", {"n_sigma": 5.0})["n_sigma"] == 4.0


# --- rules a model wrote are held to the direction of their evidence ---------

def _distilled(action, scope, params):
    return make_item(kind="rule", statement="s", scope=scope, action=action, rationale="",
                     author="technician", session_id="s1", detector_params=params,
                     origin="distilled")


def test_distilled_suppress_rule_cannot_loosen_what_calibration_tightened(tmp_path):
    mem = MemoryStore(tmp_path / "m.sqlite")
    for i in range(6):   # calibration: flatline on S1/ph rejected -> min_run 6 -> 12
        mem.record(_decided(_event(eid=f"f{i}", sensor="S1", variable="ph", detector="flatline"),
                            "rejected", "jeff"), f"s{i}", "human")
    rule = _distilled("suppress", {"detector": "flatline", "sensor_id": "S1", "variable": "ph"},
                      {"min_run": 8})
    pol = mem.build_policy({"flatline": {"min_run": 6}}, rules=[rule])
    assert pol.params("flatline", "S1", "ph", {"min_run": 6})["min_run"] == 12


def test_distilled_rule_params_need_a_whole_series_scope(tmp_path):
    mem = MemoryStore(tmp_path / "m.sqlite")
    rule = _distilled("suppress", {"detector": "flatline", "sensor_id": "S1", "variable": "ph",
                                   "value_min": 8.2, "value_max": 8.4}, {"min_run": 20})
    pol = mem.build_policy({"flatline": {"min_run": 6}}, rules=[rule])
    assert pol.params("flatline", "S1", "ph", {"min_run": 6})["min_run"] == 6
