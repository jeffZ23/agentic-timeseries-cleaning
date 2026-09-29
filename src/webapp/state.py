"""In-process state for the review application.

One analyst, one machine, one dataset at a time: the app holds its working
state in memory and persists the things that must outlive a session -- point
labels, the decision ledger, learned rules -- to disk immediately on each
action. Nothing important lives only in RAM, so closing the browser mid-review
loses nothing but the scroll position.
"""

from __future__ import annotations

import datetime as _dt
import threading
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

import tools as T
from review.knowledge import KnowledgeBase
from review.memory import MemoryStore
from review.points import (
    AnomalyPoint,
    SeriesAdjustment,
    extract_adjustments,
    extract_points,
    propagate_labels,
    select_active_batch,
    summarize_points,
)
from tools.session import ORIGINAL_VALUE, CleaningSession

# The detection stages, in the order they must run. Named for a reader who is
# not a programmer: these strings appear verbatim in the interface.
STAGES = [
    ("standardize_timeline", "Put readings on a regular hourly timeline"),
    ("validate_ranges", "Check readings against physically possible limits"),
    ("detect_flatlines", "Find sensors stuck repeating the same value"),
    ("detect_outliers", "Find sudden spikes that neighbours do not share"),
    ("correct_drift", "Check each gauge against its neighbours for drift"),
]


@dataclass
class AppState:
    """Everything the interface needs, guarded by a lock."""

    data_dir: Path = Path("data_hydro")
    knowledge_dir: Path = Path("knowledge_hydro")

    session: CleaningSession | None = None
    raw: pd.DataFrame | None = None
    points: list[AnomalyPoint] = field(default_factory=list)
    adjustments: list[SeriesAdjustment] = field(default_factory=list)
    queue: list[AnomalyPoint] = field(default_factory=list)

    stage_log: list[dict] = field(default_factory=list)
    status: str = "idle"          # idle | running | ready | error
    message: str = ""
    error: str = ""

    reviewer: str = "analyst"
    session_id: str = field(
        default_factory=lambda: _dt.datetime.now().strftime("%Y%m%dT%H%M%S")
    )

    memory: MemoryStore | None = None
    knowledge: KnowledgeBase | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)

    # -- lifecycle -----------------------------------------------------------

    def open_memory(self) -> None:
        self.knowledge_dir.mkdir(parents=True, exist_ok=True)
        if self.memory is None:
            self.memory = MemoryStore(self.knowledge_dir / "memory.sqlite")
        self.knowledge = KnowledgeBase(self.knowledge_dir).load()

    def run_pipeline(self) -> None:
        """Run detection end to end, recording progress for the interface.

        Detection only. Nothing is repaired until an analyst has ruled on the
        findings, because imputing before review would fabricate values over
        readings they may well restore.
        """
        try:
            self.status = "running"
            self.stage_log = []
            self.error = ""
            self.open_memory()

            dirty = self.data_dir / "dirty.csv"
            if not dirty.exists():
                raise FileNotFoundError(f"no dataset at {dirty}")

            self.message = "Loading readings"
            self.session = CleaningSession.from_csv(str(dirty))
            self.raw = self.session.frame.copy()

            # Memory shapes detection itself: thresholds already adjusted by
            # past expert verdicts are applied before anything is flagged.
            defaults = {
                "spike": {"n_sigma": 5.0, "window": 25},
                "flatline": {"min_run": 6},
                "drift": {"min_offset": 2.0},
            }
            policy = self.memory.build_policy(defaults, rules=self.knowledge.items)
            self.session.policy = policy

            for name, human in STAGES:
                self.message = human
                fn = getattr(T, name)
                summary = fn(self.session)
                self.stage_log.append(
                    {
                        "stage": name,
                        "label": human,
                        "summary": {
                            k: v for k, v in summary.items() if k not in ("step", "tool")
                        },
                    }
                )

            self.message = "Collecting findings"
            self.points = extract_points(self.session)
            self.adjustments = extract_adjustments(self.session)

            # Anything already decided is settled without asking again.
            self.message = "Recalling previous decisions"
            self._apply_memory()

            self.queue = select_active_batch(self.points, budget=30)
            self.status = "ready"
            self.message = "Ready for review"
        except Exception as exc:  # surfaced in the interface, not swallowed
            self.status = "error"
            self.error = f"{type(exc).__name__}: {exc}"
            self.message = "Run failed"

    def _apply_memory(self) -> int:
        """Settle points the ledger already answers, and apply known rules."""
        settled = 0
        if self.memory is None:
            return 0
        for p in self.points:
            r = self.memory.recall(p.id)
            if r.verdict is None or r.conflict:
                continue
            p.label = "anomaly" if r.verdict == "confirmed" else "normal"
            p.label_reason = r.reason
            p.labeled_by = r.reviewer
            p.labeled_at = r.decided_at
            # Keep the distinction: an answer extended across a stretch settles
            # the reading, but must not later act as an independent anchor for
            # label propagation, or one click would outvote many.
            p.label_source = "stretch" if r.source == "stretch" else "ledger"
            settled += 1
        return settled

    # -- stretches ------------------------------------------------------------

    def stretch_of(self, point: AnomalyPoint) -> list[AnomalyPoint]:
        """Every point in the same contiguous flagged run as `point`, itself included."""
        return sorted(
            (p for p in self.points
             if p.sensor_id == point.sensor_id and p.variable == point.variable
             and p.detector == point.detector and p.run_index == point.run_index),
            key=lambda p: p.timestamp,
        )

    def stretch_info(self, point: AnomalyPoint) -> dict:
        """What the interface needs to state the stretch in words and draw it."""
        run = self.stretch_of(point)
        values = sorted({round(p.value, 4) for p in run if p.value is not None})
        return {
            "run_start": run[0].timestamp if run else point.timestamp,
            "run_end": run[-1].timestamp if run else point.timestamp,
            "run_length": len(run),
            "run_distinct_values": values[:3],
            "run_n_decided": sum(1 for p in run if p.id != point.id and p.is_labeled),
        }

    # -- review actions ------------------------------------------------------

    def label_point(self, point_id: str, label: str, reason: str, scope: str = "point") -> dict:
        """Record one point label, optionally extend it to its stretch, and re-score.

        The analyst always judges one reading. With `scope="stretch"` they have
        additionally chosen -- seeing the whole run plotted and counted -- to
        apply the same answer to every reading in that contiguous flagged run.
        Without it, the other ten readings of an 11-hour stuck stretch stayed
        undecided and, crowded out of the balanced queue, were never asked
        about: only the one answered reading would ever have been repaired.

        Readings in the stretch that someone already decided keep their answer.
        """
        target = next((p for p in self.points if p.id == point_id), None)
        if target is None:
            return {"ok": False, "error": "unknown point"}

        now = _dt.datetime.now().isoformat(timespec="seconds")
        target.label = label
        target.label_reason = reason
        target.labeled_by = self.reviewer
        target.labeled_at = now
        target.label_source = "human"

        if self.memory is not None:
            self.memory.record_point(target, self.session_id, source="human")

        applied = 0
        if scope == "stretch":
            note = f"[applied from answer at {target.timestamp[:16]}] {reason}".strip()
            for mate in self.stretch_of(target):
                if mate.id == target.id or mate.is_labeled:
                    continue
                mate.label = label
                mate.label_reason = note
                mate.labeled_by = self.reviewer
                mate.labeled_at = now
                mate.label_source = "stretch"
                if self.memory is not None:
                    self.memory.record_point(mate, self.session_id, source="stretch")
                applied += 1

        # Each label immediately re-scores similar unlabelled points, so the
        # next question the analyst is asked is better than the last.
        prop = propagate_labels(self.points)
        self.queue = [p for p in self.queue if not p.is_labeled]
        if len(self.queue) < 8:
            seen = {p.id for p in self.queue}
            for p in select_active_batch(self.points, budget=30):
                if p.id not in seen:
                    self.queue.append(p)

        return {
            "ok": True,
            "applied_to_stretch": applied,
            "propagated": prop.get("n_updated", 0),
            "labeled": sum(1 for p in self.points if p.is_human_labeled),
            "remaining": len(self.queue),
        }

    def label_adjustment(self, adj_id: str, label: str, reason: str) -> dict:
        target = next((a for a in self.adjustments if a.id == adj_id), None)
        if target is None:
            return {"ok": False, "error": "unknown adjustment"}
        target.label = label
        target.label_reason = reason
        target.labeled_by = self.reviewer
        target.labeled_at = _dt.datetime.now().isoformat(timespec="seconds")
        target.label_source = "human"
        if self.memory is not None:
            self.memory.record_adjustment(target, self.session_id, source="human")
        return {"ok": True}

    def summary(self) -> dict:
        return summarize_points(self.points) if self.points else {}


STATE = AppState()
