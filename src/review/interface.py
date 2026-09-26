"""How a decision gets made about an anomaly: by a person, or by an oracle.

Both implement the same `Reviewer` protocol, which is the point. Experiments
need thousands of adjudications across dozens of datasets; a human cannot supply
those, and a study that depends on one is not repeatable. The oracle answers
from the benchmark's ground-truth defect log, so the whole loop can be measured
at scale, while the CLI reviewer runs the identical protocol with a real expert.

The oracle also takes an `accuracy` parameter. Real domain experts are not
infallible, and a system that only works with a perfect human is not a useful
result -- degrading the oracle is how we test whether the loop survives
imperfect, or even occasionally wrong, expert input.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass

import numpy as np
import pandas as pd

from review.candidates import AnomalyEvent

# Which injected defect families each detector is trying to catch. Used only by
# the oracle, which is allowed to see ground truth; nothing else may import this.
# A detector is defined by what it *observes*, not by which injector produced
# the corruption, so the mapping is deliberately many-to-many. Assuming a 1:1
# correspondence makes the oracle reject correct detections: `impossible_value`
# is only injected on pollutants, yet the range validator legitimately catches
# out-of-range temperature produced by a unit switch. The oracle would find no
# overlap, call the detection wrong, and distillation would then learn a rule
# suppressing a detector that was doing its job.
DETECTOR_TO_DEFECTS = {
    # A sentinel is a specific reserved value, so this one really is exact.
    "sentinel": {"sentinel_code"},
    # Range validation catches anything that pushes a reading outside physical
    # bounds, whatever produced it.
    "impossible": {
        "impossible_value",
        "unit_switch",
        "spike",
        "noise_burst",
        "drift_linear",
        "drift_step",
    },
    # A degraded-precision burst presents as a cluster of spike-like excursions.
    "spike": {"spike", "noise_burst"},
    # And conversely a dense cluster of spikes reads as inflated variance.
    "noise_burst": {"noise_burst", "spike"},
    # PM2.5 > PM10 is produced by any value fault on either channel.
    "inconsistent": {
        "spike",
        "noise_burst",
        "drift_linear",
        "drift_step",
        "impossible_value",
        "unit_switch",
    },
    "flatline": {"flatline"},
    # A unit switch reads as a large sustained offset against peers.
    "drift": {"drift_linear", "drift_step", "unit_switch"},
}


@dataclass
class Decision:
    verdict: str        # "confirmed" | "rejected"
    reason: str
    reviewer: str


class Reviewer:
    """Base protocol: adjudicate one anomaly event."""

    name = "reviewer"

    def review(self, event: AnomalyEvent, index: int, total: int) -> Decision | None:
        """Return a decision, or None to stop the session early."""
        raise NotImplementedError


class CLIReviewer(Reviewer):
    """Interactive terminal review, one event at a time."""

    def __init__(self, expert_name: str = "expert") -> None:
        self.name = expert_name

    def review(self, event: AnomalyEvent, index: int, total: int) -> Decision | None:
        print("\n" + "=" * 72)
        print(f"[{index}/{total}]  {event.summary_line()}")
        print(f"  detector   : {event.detector}")
        print(f"  confidence : {event.confidence}  ({event.verdict})")
        if event.explanation:
            print(f"\n  agent's reasoning:\n    {_wrap(event.explanation, 66)}")
        if event.proposed_action:
            print(f"\n  proposed action: {event.proposed_action}")
        print("\n  evidence:")
        for k, v in event.evidence.items():
            print(f"    {k:<28} {v}")

        print(
            "\n  [c] confirm anomaly   [r] reject (it is real data)"
            "\n  [s] skip              [q] finish session"
        )
        while True:
            choice = input("  > ").strip().lower()
            if choice in {"c", "r", "s", "q"}:
                break
            print("  please enter c, r, s or q")

        if choice == "q":
            return None
        if choice == "s":
            return Decision("skipped", "", self.name)

        reason = input(
            "  why? (domain knowledge here becomes a reusable rule)\n  > "
        ).strip()
        verdict = "confirmed" if choice == "c" else "rejected"
        return Decision(verdict, reason, self.name)


class OracleReviewer(Reviewer):
    """Simulated expert answering from the ground-truth defect log.

    An event is `confirmed` when the cells it covers genuinely overlap an
    injected defect of a matching family, and `rejected` otherwise. The reason
    string imitates how a domain expert would justify the call, so the
    distillation step has realistic material to learn from.
    """

    def __init__(
        self,
        defect_log_path: str,
        accuracy: float = 1.0,
        seed: int = 0,
        overlap_threshold: float = 0.25,
    ) -> None:
        self.name = f"oracle(acc={accuracy:g})"
        self.accuracy = accuracy
        self.overlap_threshold = overlap_threshold
        self._rng = np.random.default_rng(seed)

        log = pd.read_csv(defect_log_path, parse_dates=["timestamp"], dtype={"sensor_id": str})
        log["timestamp"] = log["timestamp"].dt.round("h")
        # (sensor, variable) -> {defect_type -> set of hourly timestamps}
        self._truth: dict[tuple[str, str], dict[str, set]] = {}
        for (sensor, variable, dtype), block in log.groupby(
            ["sensor_id", "variable", "defect_type"]
        ):
            key = (sensor, variable)
            self._truth.setdefault(key, {})[dtype] = set(
                block["timestamp"].to_numpy()
            )

    def _true_overlap(self, event: AnomalyEvent) -> float:
        """Fraction of the event's span that really was corrupted."""
        families = DETECTOR_TO_DEFECTS.get(event.detector, set())
        per_series = self._truth.get((event.sensor_id, event.variable), {})
        truth_ts: set = set()
        for family in families:
            truth_ts |= per_series.get(family, set())
        if not truth_ts:
            return 0.0

        # Iterate the event's real sub-ranges. Using the outer start->end span
        # would be catastrophically wrong for a recurring event: 40 spikes
        # scattered over a year would be scored against ~8,700 hours, yielding a
        # ~0.5% overlap and a confident rejection of entirely genuine faults.
        runs = event.runs or [[event.start, event.end]]
        total = hit = 0
        for run_start, run_end in runs:
            span = pd.date_range(run_start, run_end, freq="h")
            if len(span) == 0:
                continue
            total += len(span)
            hit += sum(1 for ts in span.to_numpy() if ts in truth_ts)
        return hit / total if total else 0.0

    # A wide span containing this many genuinely corrupted hours is a real
    # instrument problem, even if the detector over-reached on its extent.
    ABSOLUTE_OVERLAP_POINTS = 50

    def review(self, event: AnomalyEvent, index: int, total: int) -> Decision:
        overlap = self._true_overlap(event)
        n_overlap = overlap * max(1, event.n_points)

        # Judge by proportion *or* absolute extent. Proportion alone
        # systematically rejects correct wide findings: a drift correction spans
        # every hour after the change point, so a genuine 676-hour unit switch
        # inside a 7,125-hour span scores only 9% and would be dismissed -- even
        # though an expert looking at that window would plainly confirm a fault.
        correct = (
            overlap >= self.overlap_threshold
            or n_overlap >= self.ABSOLUTE_OVERLAP_POINTS
        )

        # An imperfect expert occasionally gets it wrong.
        if self._rng.random() > self.accuracy:
            correct = not correct

        if correct:
            reason = (
                f"Consistent with a genuine {event.detector} fault: "
                f"{overlap:.0%} of the flagged span shows instrument failure."
            )
            return Decision("confirmed", reason, self.name)

        frac = event.evidence.get("network_elevated_fraction")
        if event.detector == "spike" and frac is not None and frac >= 0.5:
            reason = (
                f"Not a fault -- {frac:.0%} of the network was elevated at the "
                "same time, which indicates a real regional pollution episode."
            )
        elif event.detector == "flatline":
            reason = (
                "Not a fault -- readings near the detection limit are genuinely "
                "flat during calm overnight conditions."
            )
        elif event.detector == "drift":
            reason = (
                "Not drift -- this sensor tracks its neighbours within normal "
                "siting differences; no recalibration was performed."
            )
        else:
            reason = "Reviewed against station records; this is valid measurement data."
        return Decision("rejected", reason, self.name)


class FileReviewer(Reviewer):
    """Replay decisions an expert exported from the web review page.

    Event ids are content-derived, so re-scanning the same panel reproduces the
    same events and the decisions match up without needing to persist any
    intermediate state.
    """

    def __init__(self, decisions: dict[str, dict], reviewer_name: str = "expert(web)") -> None:
        self.name = reviewer_name
        self._decisions = decisions

    def review(self, event: AnomalyEvent, index: int, total: int) -> Decision | None:
        entry = self._decisions.get(event.id)
        if entry is None:
            return Decision("skipped", "", self.name)
        return Decision(
            entry.get("verdict", "skipped"),
            entry.get("reason", ""),
            entry.get("reviewer", self.name),
        )


def run_review_session(
    events: list[AnomalyEvent],
    reviewer: Reviewer,
    session_id: str,
) -> dict:
    """Walk the queue, recording each decision onto its event."""
    now = _dt.datetime.now().isoformat(timespec="seconds")
    confirmed = rejected = skipped = 0

    for i, event in enumerate(events, start=1):
        decision = reviewer.review(event, i, len(events))
        if decision is None:
            break
        if decision.verdict == "skipped":
            skipped += 1
            continue
        event.human_verdict = decision.verdict
        event.human_reason = decision.reason
        event.reviewed_by = decision.reviewer
        event.reviewed_at = now
        confirmed += decision.verdict == "confirmed"
        rejected += decision.verdict == "rejected"

    return {
        "session_id": session_id,
        "reviewer": reviewer.name,
        "n_presented": len(events),
        "n_confirmed": confirmed,
        "n_rejected": rejected,
        "n_skipped": skipped,
        "reviewed_at": now,
    }


def _wrap(text: str, width: int) -> str:
    import textwrap

    return "\n    ".join(textwrap.wrap(text, width))
