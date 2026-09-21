"""Distillation: turn what the expert said into knowledge the system keeps.

This is the step that makes the loop compound. Without it every review session
starts from zero and the expert answers the same question forever; with it, a
correction given once becomes a rule that resolves the same situation
automatically on every future dataset.

The hard part is not generating rules -- it is generating *safe* ones. A rule
that is too broad silently suppresses real faults across the whole archive,
which is a far worse failure than asking a redundant question. Three guards:

  scope must be explicit     every rule names the sensors, variables, detectors
                             or months it applies to; nothing is global
  evidence must repeat       a pattern seen once is recorded as advisory, not
                             as something that auto-resolves anything
  provenance is mandatory    each rule cites the expert and session that
                             justified it, so an auditor can trace any
                             suppressed anomaly back to a human decision
"""

from __future__ import annotations

import json
import re

from llm.base import LLMProvider
from review.candidates import AnomalyEvent
from review.knowledge import KnowledgeBase, make_item

DISTILL_SYSTEM = """\
You maintain the institutional knowledge base of a government air-quality \
monitoring agency. A domain expert has just reviewed automated anomaly flags and \
explained their decisions. Convert those explanations into reusable knowledge so \
the system does not ask the same question again.

Produce two kinds of item:
- "rule": a general pattern that will recur, e.g. network-wide elevation during \
a known seasonal event is a real episode rather than a fault.
- "sensor_note": a fact about one specific instrument, e.g. a particular sensor \
reads low after a recalibration.

Safety requirements, which matter more than coverage:
1. NEVER write a rule broader than the evidence supports. Every rule must be \
scoped by some combination of sensor_id, variable, detector, months, \
min_points, or network_elevated_min. A rule with an empty scope is forbidden.
2. The "action" field says what the system should do with FUTURE FLAGS that \
match this rule. It must agree with what the expert decided about the flags \
that support it. Exactly one of:
   - "confirm"  = the expert CONFIRMED these flags were real faults. Future \
matching flags are auto-accepted as faults and the readings removed.
   - "suppress" = the expert REJECTED these flags as false alarms; the readings \
were real data. Future matching flags are auto-dismissed and the readings kept. \
("suppress" suppresses the FLAG, never the readings.)
   - "advisory" = informs future reasoning without acting on its own.
   Use "confirm" or "suppress" only when the expert's verdict was unambiguous \
AND the pattern appeared more than once; otherwise "advisory". A rule whose \
action contradicts the expert's verdicts on its supporting events is rejected \
automatically, so check the direction before you write it.
3. Do not restate a single incident as a general law. If one spike on one day \
was judged real, that is a sensor_note, not a rule about all spikes.
4. Prefer few, well-supported items over many speculative ones. Returning an \
empty array is a valid and often correct answer.
5. If a "prior_history" section is supplied, it summarises what experts decided \
in EARLIER sessions about the same series. Use it: prior decisions count toward \
the "appeared more than once" requirement, and a rule supported by several \
sessions is more valuable than one supported by a single session. But if the \
history and this session's verdicts point in different directions for a scope, \
that scope is unsettled -- write "advisory", never "confirm" or "suppress".

Optionally, when the expert's reasoning implies a detector is tuned wrong for a \
specific sensor or variable (e.g. "this sensor is just noisier; those aren't \
spikes"), include "detector_params": an object pinning parameters for the \
scoped detector. Allowed keys: n_sigma (spike), min_run (flatline), min_offset \
(drift), ratio (noise_burst). This changes what gets flagged next time, not only what gets filtered.

Return ONLY a JSON array. Each object must have: "kind" ("rule"|"sensor_note"), \
"statement" (one sentence, the claim itself), "scope" (object; may include \
sensor_id, variable, detector, months as a list of integers, min_points, \
network_elevated_min), "action" ("suppress"|"confirm"|"advisory"), \
"rationale" (why this is justified, citing what the expert said), and \
optionally "detector_params". Do not include a confidence field: confidence is \
earned by repeated independent confirmation, never declared.\
"""


def _extract_json(text: str) -> list[dict]:
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fenced:
        text = fenced.group(1).strip()
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end == -1:
        return []
    try:
        parsed = json.loads(text[start : end + 1])
        return parsed if isinstance(parsed, list) else []
    except json.JSONDecodeError:
        return []


# Detector parameters a rule may pin, with hard bounds. Memory may make a
# detector stricter or looser; it may never disable one or set it to nonsense.
ALLOWED_DETECTOR_PARAMS = {
    "n_sigma": ("spike", 3.5, 10.0),
    "min_run": ("flatline", 4, 48),
    "min_offset": ("drift", 1.0, 12.0),
    "ratio": ("noise_burst", 2.0, 6.0),
}

ALLOWED_SCOPE_KEYS = {
    "sensor_id",
    "variable",
    "detector",
    "months",
    "min_points",
    "network_elevated_min",
}


def _is_safe(item: dict) -> tuple[bool, str]:
    """Reject knowledge that would be unsafe to apply automatically."""
    scope = item.get("scope")
    if not isinstance(scope, dict) or not scope:
        return False, "empty scope (would apply to every event)"
    unknown = set(scope) - ALLOWED_SCOPE_KEYS
    if unknown:
        return False, f"unknown scope keys: {sorted(unknown)}"
    if item.get("action") not in {"suppress", "confirm", "advisory"}:
        return False, "invalid action"
    if not str(item.get("statement", "")).strip():
        return False, "empty statement"
    params = item.get("detector_params") or {}
    if params:
        if not isinstance(params, dict):
            return False, "detector_params must be an object"
        detector = scope.get("detector")
        if not detector:
            return False, "detector_params requires scope.detector"
        for k, v in params.items():
            if k not in ALLOWED_DETECTOR_PARAMS:
                return False, f"unknown detector param {k}"
            owner, lo, hi = ALLOWED_DETECTOR_PARAMS[k]
            if owner != detector:
                return False, f"{k} does not belong to detector {detector}"
            if not isinstance(v, (int, float)) or not (lo <= v <= hi):
                return False, f"{k}={v} outside safe bounds [{lo}, {hi}]"
    return True, ""


def _verdict_consistency(item, reviewed: list[AnomalyEvent]) -> tuple[bool, str]:
    """Reject a rule whose action points the opposite way from the evidence.

    The first live run produced a rule reading "impossible-value flags ... are
    genuine faults" tagged `suppress` -- which would have taught the system to
    *dismiss* exactly the flags the expert had confirmed. Prompt wording helps,
    but a wrong direction here silently inverts a class of decisions, so the
    direction is checked against the expert's own verdicts on the events the
    rule matches rather than trusted from the model.
    """
    if item.action == "advisory":
        return True, ""
    matched = [e for e in reviewed if item.matches(e)]
    if not matched:
        # Nothing to check against; the rule would have no evidentiary basis
        # for acting on its own, so it may inform but not act.
        return False, "acting rule matches none of the reviewed events"
    confirmed = sum(e.human_verdict == "confirmed" for e in matched)
    rejected = sum(e.human_verdict == "rejected" for e in matched)
    if item.action == "confirm" and rejected > confirmed:
        return False, (
            f"action 'confirm' but experts rejected {rejected} of {len(matched)} "
            "matching flags (should be 'suppress')"
        )
    if item.action == "suppress" and confirmed > rejected:
        return False, (
            f"action 'suppress' but experts confirmed {confirmed} of {len(matched)} "
            "matching flags (should be 'confirm')"
        )
    if confirmed == rejected:
        return False, "experts split evenly on matching flags; rule may not act"
    return True, ""


def distill_session(
    events: list[AnomalyEvent],
    provider: LLMProvider,
    knowledge: KnowledgeBase,
    session_id: str,
    dry_run: bool = False,
    history: list[dict] | None = None,
) -> dict:
    """Convert reviewed events into persisted knowledge items.

    Only events a human actually ruled on are used; auto-resolved ones carry no
    new information. Items failing the safety checks are recorded as rejected
    rather than silently dropped, so the failure mode stays visible.

    `history` is the ledger digest from `MemoryStore.history_digest`: prior
    decisions on the same series from earlier sessions. It lets the model
    generalise from the full record instead of one session's slice. The
    consistency guard still checks a rule's direction against THIS session's
    verdicts only, so a rule must be grounded in what was just reviewed.
    """
    # Every decision a person made this session is evidence, with or without a
    # written reason: twelve silent confirmations of flatline flags say as much
    # about flatlines as one annotated rejection says about that sensor.
    reviewed = [
        e
        for e in events
        if e.is_settled
        and e.human_verdict in ("confirmed", "rejected")
        and not e.reviewed_by.startswith(("knowledge:", "ledger:"))
    ]
    if not reviewed:
        return {"n_reviewed": 0, "n_items": 0, "items": [], "rejected": []}

    payload = json.dumps(
        [
            {
                "sensor": e.sensor_id,
                "variable": e.variable,
                "detector": e.detector,
                "period": f"{e.start} -> {e.end}",
                "n_points": e.n_points,
                "evidence": e.evidence,
                "agent_said": e.explanation,
                "expert_verdict": e.human_verdict,
                "expert_reason": e.human_reason or "(no reason given)",
            }
            for e in reviewed
        ],
        indent=1,
    )

    user_message = (
        f"An expert reviewed {len(reviewed)} anomalies in this session. "
        f"Extract durable knowledge:\n\n{payload}"
    )
    if history:
        user_message += (
            f"\n\nprior_history -- decisions from earlier sessions on the same "
            f"series ({len(history)} series with a record):\n"
            + json.dumps(history, indent=1)
        )

    text = provider.complete(system=DISTILL_SYSTEM, user_message=user_message)

    author = next((e.reviewed_by for e in reviewed if e.reviewed_by), "expert")
    kept: list[dict] = []
    rejected: list[dict] = []
    n_history = len(history or [])

    for raw in _extract_json(text):
        ok, why = _is_safe(raw)
        if not ok:
            rejected.append({"statement": raw.get("statement", "?"), "reason": why})
            continue
        item = make_item(
            kind=raw.get("kind", "rule"),
            statement=str(raw["statement"]).strip(),
            scope=raw["scope"],
            action=raw["action"],
            rationale=str(raw.get("rationale", "")).strip(),
            author=author,
            session_id=session_id,
            detector_params=raw.get("detector_params") or {},
        )
        ok, why = _verdict_consistency(item, reviewed)
        if not ok:
            rejected.append({"statement": item.statement, "reason": why})
            continue
        if not dry_run:
            knowledge.add(item)
        kept.append(
            {
                "id": item.id,
                "kind": item.kind,
                "statement": item.statement,
                "action": item.action,
                "confidence": item.confidence,
                "scope": item.scope,
                "detector_params": item.detector_params,
            }
        )

    return {
        "n_reviewed": len(reviewed),
        "n_history_series": n_history,
        "n_items": len(kept),
        "items": kept,
        "rejected": rejected,
    }
