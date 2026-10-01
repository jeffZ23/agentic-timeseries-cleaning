"""Rule-writing: a model turns analysts' answers into rules the system keeps.

Without it, every lesson stays implicit in thresholds and similar-case votes;
with it, a pattern in the answers ("stuck readings near 0 C in winter are ice")
is written down where an analyst or auditor can read, check and remove it.

The hard part is not generating rules but generating *safe* ones. A rule that is
too broad silently dismisses real faults across the whole archive, a far worse
failure than asking a redundant question. So every proposed rule must pass:

  explicit scope       it names the checks, stations, measurements, months or
                       value ranges it covers; nothing is global
  safe parameters      any threshold it sets stays within hard bounds
  right direction      its action agrees with the answers it matches
  provenance           it records who answered and in which session

Rules that fail are reported as refused, never silently dropped.
"""

from __future__ import annotations

import json
import re

from llm.base import LLMProvider
from review.knowledge import KnowledgeBase, make_item

DISTILL_SYSTEM = """\
You maintain the institutional knowledge base of {agency}. Automated checks \
flagged individual sensor readings; an analyst then judged each one as a real \
fault ("confirmed") or a false alarm ("rejected"), with a reason. Turn those \
verdicts into a few reusable rules so future flags like them are handled \
correctly without asking again.

Each verdict comes with the evidence the checks computed: the detector that \
raised it (spike = sudden jump; flatline = the same value repeated; sentinel = \
a logger error code; impossible = outside physical limits), the reading's value, \
month, the length of the stretch it belongs to, and how far it sat from normal.

Safety requirements, which matter more than coverage:
1. Every rule needs an explicit scope, built only from: sensor_id, variable, \
detector, months (list of integers), value_min, value_max, min_run_length, \
max_run_length. Scope a rule as broadly as the verdicts consistently support, \
and no broader. Add a value, month or run-length condition only when it is \
what separates the confirmed flags from the rejected ones (e.g. stuck \
readings near 0 C were fine in winter but faults in summer) -- never just to \
fence in the values you happened to see, because a rule fitted to this \
session's exact values will not match next year's data.
2. "action" says what to do with FUTURE flags matching the rule, and must agree \
with the analyst's verdicts on the readings it matches:
   - "confirm"  = these were real faults; future matches are treated as faults
   - "suppress" = these were false alarms; the readings are real, future \
matching flags are dismissed ("suppress" suppresses the FLAG, never the reading)
   - "advisory" = context only
   Use "confirm" or "suppress" only when the matching verdicts clearly agree and \
there is more than one of them; otherwise "advisory". A rule whose action \
contradicts the verdicts it matches is rejected automatically.
3. Never turn one incident into a law. Prefer a few well-supported rules; an \
empty array is a valid answer.
4. If "prior_history" is given, it summarises verdicts from earlier sessions on \
the same series. Prior agreement strengthens a rule; if history and this \
session disagree for a scope, that scope is unsettled -- use "advisory".
5. If the verdicts show a detector is tuned wrongly for a sensor or variable \
(e.g. it keeps flagging ordinary changes, or misses faults the analyst \
describes), you may add "detector_params" pinning its parameters for that \
scope: n_sigma (spike, 3.5-10; higher flags less), min_run (flatline, 4-48 \
hours; higher flags less), min_offset (drift, 1-12). Parameters act on a whole \
series, so give them only on a rule scoped by detector, sensor_id and/or \
variable alone. A "suppress" rule's parameters can only make detection \
stricter and a "confirm" rule's only more sensitive; anything else is ignored.

Return ONLY a JSON array. Each object: "kind" ("rule"|"sensor_note"), \
"statement" (one sentence), "scope" (object), "action", "rationale" (why, \
citing the verdicts), and optionally "detector_params". No confidence field: \
confidence is earned by repeated independent agreement, never declared.\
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
}

ALLOWED_SCOPE_KEYS = {
    "sensor_id", "variable", "detector", "months",
    "value_min", "value_max", "min_run_length", "max_run_length",
}

_EVIDENCE = (
    "local_median", "usual_variation", "robust_z_local", "series_median",
    "own_typical_change", "baseline_hours", "baseline_scope",
    "peer_change_during_run", "peers_informative",
)


def _is_safe(item: dict) -> tuple[bool, str]:
    """Reject knowledge that would be unsafe to apply automatically."""
    scope = item.get("scope")
    if not isinstance(scope, dict) or not scope:
        return False, "empty scope (would apply to every reading)"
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


def _consistent(item, reviewed) -> tuple[bool, str]:
    """Reject a rule whose action points the opposite way from the answers.

    The first live run produced a rule reading "impossible-value flags are
    genuine faults" tagged `suppress` -- it would have taught the system to
    dismiss exactly what the expert confirmed. Prompt wording helps, but a
    wrong direction silently inverts a class of decisions, so the direction is
    checked against the answers on the readings the rule matches.
    """
    if item.action == "advisory":
        return True, ""
    matched = [p for p in reviewed if item.matches(p)]
    if not matched:
        return False, "acting rule matches none of the reviewed readings"
    confirmed = sum(p.label == "anomaly" for p in matched)
    rejected = sum(p.label == "normal" for p in matched)
    if item.action == "confirm" and rejected >= confirmed:
        return False, f"'confirm' but {rejected} of {len(matched)} matches were false alarms"
    if item.action == "suppress" and confirmed >= rejected:
        return False, f"'suppress' but {confirmed} of {len(matched)} matches were real faults"
    return True, ""


def distill_points(
    points,
    provider: LLMProvider,
    knowledge: KnowledgeBase,
    session_id: str,
    history: list[dict] | None = None,
    agency: str = "a government water-monitoring agency",
) -> dict:
    """Turn this session's point verdicts into persisted rules.

    Only readings a person judged this session are used. Rules must pass the
    guards above -- explicit scope, safe parameters, and a direction that
    agrees with the answers they match -- and are stored with provenance.
    """
    reviewed = [p for p in points if p.label in ("anomaly", "normal") and p.label_source == "human"]
    if not reviewed:
        return {"n_reviewed": 0, "n_items": 0, "items": [], "rejected": []}

    payload = json.dumps([
        {
            "sensor": p.sensor_id, "variable": p.variable, "detector": p.detector,
            "time": p.timestamp, "month": p.evidence.get("month"),
            "value": p.value, "run_length_hours": p.evidence.get("run_length", p.run_length),
            "evidence": {k: p.evidence.get(k) for k in _EVIDENCE if p.evidence.get(k) is not None},
            "verdict": "confirmed" if p.label == "anomaly" else "rejected",
            "reason": p.label_reason or "(no reason given)",
        }
        for p in reviewed
    ], indent=1)
    message = f"An analyst judged {len(reviewed)} flagged readings. Extract durable rules:\n\n{payload}"
    if history:
        message += ("\n\nprior_history -- verdicts from earlier sessions on the same series:\n"
                    + json.dumps(history, indent=1))

    text = provider.complete(system=DISTILL_SYSTEM.format(agency=agency), user_message=message)

    author = next((p.labeled_by for p in reviewed if p.labeled_by), "analyst")
    kept, rejected = [], []
    for raw in _extract_json(text):
        ok, why = _is_safe(raw)
        if not ok:
            rejected.append({"statement": raw.get("statement", "?"), "reason": why})
            continue
        item = make_item(
            kind=raw.get("kind", "rule"), statement=str(raw["statement"]).strip(),
            scope=raw["scope"], action=raw["action"],
            rationale=str(raw.get("rationale", "")).strip(),
            author=author, session_id=session_id,
            detector_params=raw.get("detector_params") or {},
            origin="distilled",
        )
        ok, why = _consistent(item, reviewed)
        if not ok:
            rejected.append({"statement": item.statement, "reason": why})
            continue
        knowledge.add(item)
        kept.append({"id": item.id, "statement": item.statement, "action": item.action,
                     "scope": item.scope, "detector_params": item.detector_params})
    return {"n_reviewed": len(reviewed), "n_items": len(kept), "items": kept,
            "rejected": rejected, "raw_response": text}
