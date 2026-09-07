"""Triage: the agent explains each anomaly and says how sure it is.

The deterministic detectors produce evidence; this step turns that evidence into
something a domain expert can act on -- a short explanation in their language,
a definite/dubious call, and a proposed action.

Two design commitments:

  The model narrates evidence, it does not invent it. Every number in an
  explanation comes from the event's `evidence` dict. This keeps explanations
  falsifiable, which matters when the output justifies changing a public
  air-quality record.

  Calibration is the goal, not confidence. A triage step that marks everything
  definite is useless: the value of the loop comes from correctly identifying
  which cases genuinely need a human. The prompt therefore rewards admitting
  ambiguity, and the deterministic prior is shown to the model as a starting
  point it must justify moving away from.
"""

from __future__ import annotations

import json
import re

from llm.base import LLMProvider
from review.candidates import AnomalyEvent

TRIAGE_SYSTEM = """\
You are a data-quality analyst for a government air-quality monitoring agency. \
Automated detectors have flagged candidate anomalies in a sensor network. For \
each one you receive the deterministic evidence that produced it. Your job is to \
explain it and decide whether it is clearly a fault or genuinely ambiguous.

Air-quality domain facts that decide most of these cases:
- A sentinel code (-999, 9999) is a logger error, never a measurement.
- A negative concentration is physically impossible.
- A sharp excursion at ONE sensor while neighbours stay normal is a fault. The \
same excursion corroborated across most of the network is a real pollution \
episode -- wildfire smoke, fireworks, a dust event, a temperature inversion -- \
and must be preserved, not deleted.
- A flat run of identical values usually means a stuck sensor, but readings near \
the detection limit are genuinely flat on calm nights.
- Drift is only visible relative to neighbouring sensors, and the reference \
itself is unreliable when several sensors drift together.

Rules you must follow:
1. Cite only numbers present in the evidence you are given. Never invent a \
statistic, a date, or a maintenance record.
2. Mark `definite` only when the physics settles it. If the evidence could \
plausibly support either a fault or real data, mark `dubious` -- an expert's \
time is better spent than wasted, but a wrong `definite` silently corrupts the \
record.
3. Keep the explanation to one or two sentences, in the language a monitoring \
technician would use.
4. Propose one action: drop (remove the values), impute (remove and fill), \
correct (adjust an offset), or keep (it is valid data).

Return ONLY a JSON array, one object per event, each with exactly these keys:
"id", "verdict" ("definite"|"dubious"), "confidence" (0.0-1.0), \
"explanation", "action" ("drop"|"impute"|"correct"|"keep").\
"""


def _event_payload(event: AnomalyEvent) -> dict:
    return {
        "id": event.id,
        "sensor": event.sensor_id,
        "variable": event.variable,
        "detector": event.detector,
        "start": event.start,
        "end": event.end,
        "n_points": event.n_points,
        "detector_prior_confidence": event.confidence,
        "evidence": event.evidence,
    }


def _extract_json(text: str) -> list[dict]:
    """Pull the JSON array out of a model response, tolerating code fences."""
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


def triage_events(
    events: list[AnomalyEvent],
    provider: LLMProvider,
    knowledge_context: str = "",
    batch_size: int = 12,
) -> dict:
    """Attach an explanation, verdict and proposed action to each event.

    Events are sent in batches because one request per event would be needlessly
    slow and expensive on a panel with a hundred candidates, and the model does
    not need cross-event context beyond what each event carries.
    """
    by_id = {e.id: e for e in events}
    n_updated = 0
    n_batches = 0
    usage = {"input_tokens": 0, "output_tokens": 0}

    system = TRIAGE_SYSTEM
    if knowledge_context:
        system = f"{TRIAGE_SYSTEM}\n\n{knowledge_context}"

    for start in range(0, len(events), batch_size):
        batch = events[start : start + batch_size]
        payload = json.dumps([_event_payload(e) for e in batch], indent=1)
        text = provider.complete(
            system=system,
            user_message=(
                f"Triage these {len(batch)} candidate anomalies:\n\n{payload}"
            ),
        )
        n_batches += 1

        for item in _extract_json(text):
            event = by_id.get(item.get("id"))
            if event is None:
                continue
            verdict = item.get("verdict")
            if verdict in {"definite", "dubious"}:
                event.verdict = verdict
            conf = item.get("confidence")
            if isinstance(conf, (int, float)) and 0.0 <= conf <= 1.0:
                event.confidence = round(float(conf), 3)
            event.explanation = str(item.get("explanation", "")).strip()
            action = item.get("action")
            if action in {"drop", "impute", "correct", "keep"}:
                event.proposed_action = action
            n_updated += 1

    return {
        "n_events": len(events),
        "n_triaged": n_updated,
        "n_batches": n_batches,
        "n_definite": sum(1 for e in events if e.verdict == "definite"),
        "n_dubious": sum(1 for e in events if e.verdict == "dubious"),
        "usage": usage,
    }
