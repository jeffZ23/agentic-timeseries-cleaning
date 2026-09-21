"""Anomaly events: the unit a human actually reviews.

The cleaning tools mark individual *cells* (`flag_spike`, `flag_flatline`, ...).
That granularity is right for repair and useless for review: nobody adjudicates
900 separate spike cells. This module groups contiguous flagged cells within a
series into a single `AnomalyEvent`, which collapses those 900 cells into a few
dozen decisions a domain expert can actually make.

Each event carries the deterministic *evidence* that produced it -- how far
outside the local baseline it sits, whether the rest of the network agrees, how
long it lasted. Triage later adds a natural-language explanation and a verdict;
review adds the expert's judgement. The event is therefore the audit record:
every value the system changes traces back to one, which is what makes the
pipeline defensible in a regulatory setting.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from domain import VALID_RANGES
from tools.session import ORIGINAL_VALUE, CleaningSession

# Flags that represent a *detection* worth reviewing. `flag_imputed` is excluded
# deliberately: imputation is a repair applied to cells other detectors already
# condemned, not an independent finding.
REVIEWABLE_FLAGS = {
    "flag_sentinel": "sentinel",
    "flag_impossible": "impossible",
    "flag_spike": "spike",
    "flag_flatline": "flatline",
    "flag_noise_burst": "noise_burst",
    "flag_inconsistent": "inconsistent",
    "flag_drift_corrected": "drift",
}

# Deterministic prior on how certain a detector is, before any LLM reasoning or
# expert input. These are not tuning knobs -- they encode how much the physics
# alone settles the question.
#
#   sentinel/impossible: definitionally faults. A logger code of -999 is not a
#       measurement, and a negative mass concentration cannot occur. Sending
#       these to a human wastes the scarcest resource in the loop.
#   flatline/spike/drift: genuinely ambiguous. A flat run may be a stuck sensor
#       or a calm night; a spike may be a fault or a real plume; drift may be
#       miscalibration or a contaminated reference. These need judgement.
DETECTOR_PRIORS = {
    "sentinel": 0.99,
    "impossible": 0.95,
    "flatline": 0.70,
    # A physical identity (PM2.5 is part of PM10) is violated; only the blame
    # assignment between the two channels carries uncertainty.
    "inconsistent": 0.85,
    "noise_burst": 0.65,
    "spike": 0.60,
    "drift": 0.50,
}

# Events at or above this confidence are auto-classified `definite` and skip the
# review queue unless the expert asks to audit them.
DEFINITE_THRESHOLD = 0.90


@dataclass
class AnomalyEvent:
    """One contiguous run of flagged points in one series."""

    id: str
    sensor_id: str
    variable: str
    detector: str
    start: str
    end: str
    n_points: int
    # The actual contiguous [start, end] sub-ranges this event covers. A simple
    # event has one; a collapsed recurring event has many, scattered across the
    # record. Without this, anything downstream that reasons about "the event's
    # period" would treat a year-spanning set of 40 scattered points as 8,700
    # continuous hours -- wrong by two orders of magnitude.
    runs: list = field(default_factory=list)
    evidence: dict = field(default_factory=dict)

    # -- filled by triage (LLM) --
    verdict: str | None = None          # "definite" | "dubious"
    confidence: float | None = None
    explanation: str = ""
    proposed_action: str = ""           # drop | impute | correct | keep

    # -- filled by review (human or oracle) --
    human_verdict: str | None = None    # "confirmed" | "rejected"
    human_reason: str = ""
    reviewed_by: str = ""
    reviewed_at: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def is_settled(self) -> bool:
        """True once a human (or oracle) has ruled on this event."""
        return self.human_verdict is not None

    def summary_line(self) -> str:
        span = f"{self.start} -> {self.end}" if self.n_points > 1 else self.start
        return (
            f"{self.sensor_id}/{self.variable} [{self.detector}] "
            f"{span} ({self.n_points} pts)"
        )


def _event_id(sensor: str, variable: str, detector: str, start: str, end: str) -> str:
    """Stable id, so the same event keeps its identity across reruns.

    Deliberately derived from content rather than position: re-running the scan
    after a code change must not renumber events, or previously recorded expert
    decisions would no longer match anything.
    """
    raw = f"{sensor}|{variable}|{detector}|{start}|{end}"
    return hashlib.sha1(raw.encode()).hexdigest()[:12]


def _runs(mask: np.ndarray):
    """Yield (start, end) half-open ranges of consecutive True values."""
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return
    breaks = np.where(np.diff(idx) > 1)[0]
    starts = np.r_[idx[0], idx[breaks + 1]]
    ends = np.r_[idx[breaks], idx[-1]] + 1
    yield from zip(starts.tolist(), ends.tolist())


def _network_elevation(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Per variable and timestamp: fraction of sensors in their own top tercile.

    High values mean most of the network is elevated at once -- the signature of
    a real regional event rather than one instrument misbehaving. This is the
    single most useful piece of evidence for separating a fault from an episode,
    and it is unavailable to any univariate method.
    """
    col = ORIGINAL_VALUE if ORIGINAL_VALUE in df.columns else "value"
    out: dict[str, pd.Series] = {}
    for variable, block in df.groupby("variable"):
        wide = block.pivot_table(
            index="timestamp", columns="sensor_id", values=col, aggfunc="median"
        )
        if wide.empty:
            continue
        out[variable] = wide.gt(wide.quantile(0.66), axis=1).mean(axis=1)
    return out


def _gather_evidence(
    values: np.ndarray,
    window_slice: slice,
    timestamps: np.ndarray,
    detector: str,
    elevation: pd.Series | None,
    variable: str | None = None,
) -> dict:
    """Quantitative context for one event, computed from the original values.

    Everything here is deterministic and reproducible; the LLM narrates these
    numbers rather than inventing its own.

    Readings outside the variable's physical range are excluded first. A wide
    event -- a drift span covering thousands of hours -- overlaps cells that
    other detectors already condemned as sentinels or impossible values, and
    leaving those in produces nonsense (a robust z in the thousands, a minimum
    of -9999) that would mislead both the expert and the LLM narrating it.
    """
    values = values.astype(float, copy=True)
    if variable is not None and variable in VALID_RANGES:
        low, high = VALID_RANGES[variable]
        values[(values < low) | (values > high)] = np.nan

    block = values[window_slice]
    finite = block[np.isfinite(block)]

    # Local baseline from the surrounding data, excluding the event itself, so a
    # long event cannot define its own "normal".
    lo = max(0, window_slice.start - 72)
    hi = min(len(values), window_slice.stop + 72)
    context = np.r_[values[lo : window_slice.start], values[window_slice.stop : hi]]
    context = context[np.isfinite(context)]

    ev: dict = {
        "n_points": int(window_slice.stop - window_slice.start),
        "duration_hours": int(window_slice.stop - window_slice.start),
    }
    if finite.size:
        ev.update(
            observed_min=round(float(finite.min()), 3),
            observed_max=round(float(finite.max()), 3),
            observed_mean=round(float(finite.mean()), 3),
        )
    if context.size >= 8:
        med = float(np.median(context))
        mad = float(np.median(np.abs(context - med))) * 1.4826
        ev["local_median"] = round(med, 3)
        if mad > 1e-9 and finite.size:
            ev["robust_z"] = round(float(np.max(np.abs(finite - med)) / mad), 2)

    # Network corroboration is what distinguishes a real regional episode from a
    # single-sensor fault, so it is the deciding evidence for spikes.
    if elevation is not None and detector in {"spike", "flatline", "drift"}:
        try:
            frac = elevation.reindex(pd.DatetimeIndex(timestamps[window_slice]))
            if frac.notna().any():
                ev["network_elevated_fraction"] = round(float(frac.mean(skipna=True)), 3)
        except Exception:
            pass

    return ev


def _prior_confidence(detector: str, evidence: dict) -> float:
    """Start from the detector prior, then let evidence move it.

    Only adjustments justified by physics are applied; this is not a fitted
    model, and it is intentionally simple enough to explain to a regulator.
    """
    conf = DETECTOR_PRIORS.get(detector, 0.5)

    # A network that agrees the air is dirty is evidence *against* a fault.
    frac = evidence.get("network_elevated_fraction")
    if frac is not None and detector == "spike":
        if frac >= 0.5:
            conf -= 0.25          # widely corroborated: likely a real episode
        elif frac <= 0.2:
            conf += 0.15          # isolated to this sensor: likely a fault

    # An extreme excursion from the local baseline is hard to explain physically.
    z = evidence.get("robust_z")
    if z is not None and detector in {"spike", "flatline"}:
        if z >= 15:
            conf += 0.20
        elif z <= 4:
            conf -= 0.10

    # Very long "spikes" are suspicious as faults: instrument glitches are brief.
    if detector == "spike" and evidence.get("n_points", 1) >= 12:
        conf -= 0.15

    return float(min(0.99, max(0.05, conf)))


def extract_events(session: CleaningSession) -> list[AnomalyEvent]:
    """Group flagged cells into reviewable events with evidence attached.

    Runs after the cleaning tools have flagged the panel. Purely deterministic --
    no LLM involved -- so the candidate set is identical on every rerun.
    """
    df = session.frame
    present = [c for c in REVIEWABLE_FLAGS if c in df.columns]
    if not present:
        return []

    elevation = _network_elevation(df)
    values_col = ORIGINAL_VALUE if ORIGINAL_VALUE in df.columns else "value"

    events: list[AnomalyEvent] = []
    for (sensor, variable), pos in session.groups():
        block = df.iloc[pos]
        values = block[values_col].to_numpy(dtype=float)
        timestamps = block["timestamp"].to_numpy()
        elev = elevation.get(variable)

        for flag_col in present:
            detector = REVIEWABLE_FLAGS[flag_col]
            mask = block[flag_col].to_numpy(dtype=bool)
            for start, end in _runs(mask):
                sl = slice(start, end)
                start_ts = str(pd.Timestamp(timestamps[start]))
                end_ts = str(pd.Timestamp(timestamps[end - 1]))
                evidence = _gather_evidence(
                    values, sl, timestamps, detector, elev, variable
                )
                conf = _prior_confidence(detector, evidence)
                events.append(
                    AnomalyEvent(
                        id=_event_id(sensor, variable, detector, start_ts, end_ts),
                        sensor_id=sensor,
                        variable=variable,
                        detector=detector,
                        start=start_ts,
                        end=end_ts,
                        n_points=end - start,
                        runs=[[start_ts, end_ts]],
                        evidence=evidence,
                        confidence=round(conf, 3),
                        verdict="definite" if conf >= DEFINITE_THRESHOLD else "dubious",
                    )
                )

    events = _collapse_scattered(events)
    events.sort(key=lambda e: (e.confidence or 0.0, -e.n_points))
    return events


# Above this many separate runs of one detector in one series, the individual
# occurrences stop being independent findings.
SCATTER_THRESHOLD = 5


def _collapse_scattered(events: list[AnomalyEvent]) -> list[AnomalyEvent]:
    """Merge repeated same-detector findings in one series into one event.

    A sensor that emits 1,893 negative readings scattered across a year presents
    the expert with *one* question -- "is this sensor's zero calibration broken?"
    -- not 1,893. Left un-collapsed, high-volume deterministic detectors bury the
    genuinely ambiguous cases the expert's time is worth spending on.

    Isolated occurrences (fewer than `SCATTER_THRESHOLD` runs) stay separate,
    because there the individual timing is the interesting part.
    """
    buckets: dict[tuple[str, str, str], list[AnomalyEvent]] = {}
    for e in events:
        buckets.setdefault((e.sensor_id, e.variable, e.detector), []).append(e)

    out: list[AnomalyEvent] = []
    for (sensor, variable, detector), group in buckets.items():
        if len(group) < SCATTER_THRESHOLD:
            out.extend(group)
            continue

        group.sort(key=lambda e: e.start)
        total_points = sum(e.n_points for e in group)
        start, end = group[0].start, group[-1].end

        # Merge evidence: keep the extremes, average the rates, and record how
        # often it recurred -- recurrence is itself the diagnostic signal.
        z_vals = [e.evidence.get("robust_z") for e in group]
        z_vals = [z for z in z_vals if z is not None]
        fracs = [e.evidence.get("network_elevated_fraction") for e in group]
        fracs = [f for f in fracs if f is not None]
        mins = [e.evidence.get("observed_min") for e in group]
        maxs = [e.evidence.get("observed_max") for e in group]
        mins = [v for v in mins if v is not None]
        maxs = [v for v in maxs if v is not None]

        evidence = {
            "n_points": total_points,
            "n_occurrences": len(group),
            "recurring": True,
            "span": f"{start} -> {end}",
        }
        if mins:
            evidence["observed_min"] = round(min(mins), 3)
        if maxs:
            evidence["observed_max"] = round(max(maxs), 3)
        if z_vals:
            evidence["robust_z_max"] = round(max(z_vals), 2)
        if fracs:
            evidence["network_elevated_fraction"] = round(sum(fracs) / len(fracs), 3)

        conf = _prior_confidence(detector, evidence)
        # Recurrence across a whole record is strong evidence of a systematic
        # instrument problem rather than a series of coincidences.
        if len(group) >= 20:
            conf = min(0.99, conf + 0.10)

        out.append(
            AnomalyEvent(
                id=_event_id(sensor, variable, detector, start, end),
                sensor_id=sensor,
                variable=variable,
                detector=detector,
                start=start,
                end=end,
                n_points=total_points,
                runs=[r for e in group for r in (e.runs or [[e.start, e.end]])],
                evidence=evidence,
                confidence=round(conf, 3),
                verdict="definite" if conf >= DEFINITE_THRESHOLD else "dubious",
            )
        )
    return out


def select_review_queue(
    events: list[AnomalyEvent], budget: int = 25
) -> list[AnomalyEvent]:
    """Choose which events are worth an expert's attention, within a budget.

    Expert time is the scarcest resource in the loop, so the queue is not simply
    "everything dubious". Events are ranked by how much resolving them would
    teach us -- uncertainty near the decision boundary, weighted by how many
    points ride on the answer -- and then spread across detectors so one noisy
    family cannot monopolise the session.
    """
    dubious = [e for e in events if e.verdict == "dubious" and not e.is_settled]
    if not dubious:
        return []

    def value(e: AnomalyEvent) -> float:
        # Peak informativeness at maximum uncertainty (confidence 0.5).
        uncertainty = 1.0 - abs((e.confidence or 0.5) - 0.5) * 2.0
        impact = np.log1p(e.n_points)
        return uncertainty * (1.0 + impact)

    by_detector: dict[str, list[AnomalyEvent]] = {}
    for e in sorted(dubious, key=value, reverse=True):
        by_detector.setdefault(e.detector, []).append(e)

    # Round-robin across detectors so the queue stays diverse.
    queue: list[AnomalyEvent] = []
    while len(queue) < budget and any(by_detector.values()):
        for detector in list(by_detector):
            if not by_detector[detector]:
                del by_detector[detector]
                continue
            queue.append(by_detector[detector].pop(0))
            if len(queue) >= budget:
                break
    return queue


def summarize_events(events: list[AnomalyEvent]) -> dict:
    """Aggregate counts for the agent's context and the run report."""
    by_detector: dict[str, int] = {}
    by_verdict: dict[str, int] = {}
    for e in events:
        by_detector[e.detector] = by_detector.get(e.detector, 0) + 1
        by_verdict[e.verdict or "unclassified"] = (
            by_verdict.get(e.verdict or "unclassified", 0) + 1
        )
    return {
        "n_events": len(events),
        "n_flagged_points": sum(e.n_points for e in events),
        "by_detector": by_detector,
        "by_verdict": by_verdict,
    }
