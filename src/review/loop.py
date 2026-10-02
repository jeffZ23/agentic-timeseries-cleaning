"""One pass of the product over a dataset.

The web application and the experiments both call `scan`, so what an experiment
measures is exactly what an analyst would get:

  1. policy     calibration and rule parameters change what gets flagged
  2. detect     the deterministic checks
  3. recall     readings someone already judged are settled without asking
  4. rules      learned rules settle (high) or nudge (medium) matching readings
  5. propagate  every past verdict informs similar readings, in any dataset
"""

from __future__ import annotations

import tools as T
from review.points import extract_adjustments, extract_points, propagate_labels
from tools.learned_checks import apply_learned_checks

# The detection stages, in the order they must run. Named for a reader who is
# not a programmer: these strings appear verbatim in the interface.
STAGES = [
    ("standardize_timeline", "Put readings on a regular hourly timeline"),
    ("validate_ranges", "Check readings against physically possible limits"),
    ("detect_flatlines", "Find sensors stuck repeating the same value"),
    ("detect_outliers", "Find sudden spikes that neighbours do not share"),
    ("correct_drift", "Check each gauge against its neighbours for drift"),
]

# What the detectors use when memory has nothing to say.
DEFAULT_PARAMS = {
    "spike": {"n_sigma": 5.0, "window": 25},
    "flatline": {"min_run": 6},
    "drift": {"min_offset": 2.0},
}


def recall_points(points, memory) -> int:
    """Settle readings the ledger already answers."""
    settled = 0
    for p in points:
        r = memory.recall(p.id)
        if r.verdict is None or r.conflict:
            continue
        p.label = "anomaly" if r.verdict == "confirmed" else "normal"
        p.label_reason = r.reason
        p.labeled_by = r.reviewer
        p.labeled_at = r.decided_at
        # An answer extended across a stretch settles the reading, but must not
        # act as an independent anchor for propagation, or one click would
        # outvote many.
        p.label_source = "stretch" if r.source == "stretch" else "ledger"
        settled += 1
    return settled


def scan(
    session,
    memory=None,
    knowledge=None,
    on_stage=None,
    stage_log: list | None = None,
    prior_weight: float = 1.0,
    checks: list | None = None,
) -> dict:
    """Detect with what memory has learned, then settle and score the findings.

    `stage_log`, if given, is appended to as each stage finishes, so an
    interface polling it can show progress.
    """
    if memory is not None:
        session.policy = memory.build_policy(
            DEFAULT_PARAMS, rules=knowledge.items if knowledge else None
        )

    stage_log = stage_log if stage_log is not None else []
    for name, human in STAGES:
        if on_stage:
            on_stage(human)
        summary = getattr(T, name)(session)
        stage_log.append({
            "stage": name,
            "label": human,
            "summary": {k: v for k, v in summary.items() if k not in ("step", "tool")},
        })

    if checks:
        label = "Run the extra checks designed from past missed faults"
        if on_stage:
            on_stage(label)
        summary = apply_learned_checks(session, checks)
        stage_log.append({"stage": "learned_checks", "label": label, "summary": summary})

    points = extract_points(session)
    adjustments = extract_adjustments(session)
    settled = recall_points(points, memory) if memory is not None else 0
    rules = knowledge.apply(points) if knowledge is not None else {}
    propagation = propagate_labels(
        points,
        prior_weight=prior_weight,
        examples=memory.labeled_examples() if memory is not None else None,
    )
    return {
        "points": points,
        "adjustments": adjustments,
        "stage_log": stage_log,
        "settled_from_ledger": settled,
        "rules": rules,
        "propagation": propagation,
        "policy_notes": list(getattr(session.policy, "notes", []) or []),
    }
