"""In-process state for the review application.

One analyst, one machine, one dataset at a time: the app holds its working
state in memory and persists the things that must outlive a session -- point
labels, the decision ledger, learned rules -- to disk immediately on each
action. Nothing important lives only in RAM, so closing the browser mid-review
loses nothing but the scroll position.
"""

from __future__ import annotations

import datetime as _dt
import json
import threading
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from review.knowledge import KnowledgeBase
from review.memory import MemoryStore
from review.points import (
    AnomalyPoint,
    SeriesAdjustment,
    example_points,
    propagate_labels,
    select_active_batch,
    summarize_points,
)
from review.scoring import DECIDE_AT, score
from review.technician import TechnicianReviewer
from tools.session import ORIGINAL_VALUE, CleaningSession

from review.loop import STAGES, scan  # noqa: E402  (shared with the experiments)

# Who answered, when an answer comes from the technician's record (demo) --
# the same name the experiments record, so the ledger reads the same either way.
RECORD = "technician"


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

    # Which version is running. Both learn from every answer -- thresholds
    # tune themselves and similar past answers re-score new flags. With a
    # model set, Claude also writes the answers up as explicit rules.
    # Readings asked per batch. The queue refills from the next most useful
    # readings as it runs low, so this sets the size of a sitting, not a limit.
    batch_size: int = 30
    # Extra checks designed from past missed faults (tools/learned_checks.py).
    checks: list = field(default_factory=list)

    llm_model: str | None = None
    provider: object | None = None
    distilled_ids: set = field(default_factory=set)
    writing_rules: bool = False
    # Answers given before a re-run, kept for rule-writing: the new pass
    # recalls them from the ledger, which rule-writing does not read.
    pending_rules: list = field(default_factory=list)

    # Demo, for datasets that ship the technician's answer key (truth.csv):
    # the record can answer the questions, and every run and batch is scored
    # against it. Never on test data, so test answers cannot reach memory.
    answer_key: TechnicianReviewer | None = None
    truth: pd.DataFrame | None = None
    split: str = ""
    key_path: Path | None = None
    unanswerable: set = field(default_factory=set)
    progress: list = field(default_factory=list)

    # After each labeled batch the timeline updates itself: rules from the
    # answers and reasons, then a re-scan with what was learned.
    answers_since_update: int = 0
    last_update: dict | None = None
    # The flags as the last pass left them: what an update is compared with, since
    # answers re-score similar readings before the update itself runs.
    baseline: dict = field(default_factory=dict)
    # Ask later about readings much like ones already answered.
    avoid_repeats: bool = True
    # Walk forward: questions come from one period at a time, oldest first,
    # moving on after each batch. "" = the whole timeline, "M" or "Q" = by
    # month or quarter.
    walk: str = ""
    period: str | None = None

    # -- lifecycle -----------------------------------------------------------

    def open_memory(self) -> None:
        self.knowledge_dir.mkdir(parents=True, exist_ok=True)
        if self.memory is None:
            self.memory = MemoryStore(self.knowledge_dir / "memory.sqlite")
        self.knowledge = KnowledgeBase(self.knowledge_dir).load()

    def run_pipeline(self, event: str = "Ran the checks", on_done=None, advance: bool = False) -> None:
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
            self._load_answer_key()

            # Memory shapes detection itself -- thresholds adjusted by past
            # verdicts, parameters pinned by rules -- then settles and re-scores
            # the findings. The same pass the experiments measure (review/loop.py).
            result = scan(
                self.session, self.memory, self.knowledge,
                on_stage=lambda human: setattr(self, "message", human),
                stage_log=self.stage_log,
                checks=self.checks,
            )
            self.pending_rules = self.answers_for_rules()
            self.points = result["points"]
            self.adjustments = result["adjustments"]

            self.period = self._next_period(after=self.period if advance else None,
                                            current=self.period)
            self.queue = self._next_questions()
            self._checkpoint(event)
            self.answers_since_update = 0
            if on_done:
                on_done()
            self.baseline = self._snapshot()
            self.status = "ready"
            self.message = "Ready for review"
        except Exception as exc:  # surfaced in the interface, not swallowed
            self.status = "error"
            self.error = f"{type(exc).__name__}: {exc}"
            self.message = "Run failed"

    # -- demo: answers from the technician's record --------------------------

    def _load_answer_key(self) -> None:
        """Load the dataset's answer key, if it has one (once per dataset)."""
        path = self.data_dir / "truth.csv"
        if path == self.key_path:
            return
        meta = self.data_dir / "metadata.json"
        self.split = json.loads(meta.read_text()).get("split", "") if meta.exists() else ""
        self.key_path, self.answer_key, self.truth = path, None, None
        self.unanswerable, self.progress = set(), []
        if not path.exists():
            return
        self.message = "Loading the technician's answer key"
        cols = ["timestamp", "sensor_id", "variable", "label", "action", "code", "corrected", "raw"]
        self.truth = pd.read_csv(path, usecols=cols, parse_dates=["timestamp"],
                                 dtype={c: "category" for c in ("sensor_id", "variable", "label", "action")})
        self.answer_key = TechnicianReviewer(self.truth, name=RECORD)

    def demo_info(self) -> dict:
        return {"answer_key": self.answer_key is not None, "split": self.split,
                "autofill": self.answer_key is not None and not self.split.startswith("test")}

    def _checkpoint(self, event: str) -> None:
        """Score the current decisions against the record, for the progress table."""
        if self.truth is None:
            return
        s = score(self.points, self.truth)
        self.progress.append({
            "event": event,
            "answers": self.memory.stats()["n_decisions"] if self.memory is not None else 0,
            **{k: s[k] for k in ("precision", "recall", "f1", "tp", "fp", "needs_review")},
        })

    def autofill(self) -> dict:
        """Answer the current batch from the technician's record (demo).

        The simulated analyst of the experiments (review/technician.py): for
        each reading asked, the technician's verdict and what they did with
        it. Readings the record cannot settle are skipped and not asked again.
        Answers are recorded as the record's, never as the analyst's.
        """
        info = self.demo_info()
        if not info["answer_key"]:
            return {"ok": False, "error": "This dataset has no answer key."}
        if not info["autofill"]:
            return {"ok": False, "error": "Off on test data, so its answers never reach memory."}
        now = _dt.datetime.now().isoformat(timespec="seconds")
        answers, skipped = [], 0
        for p in [p for p in self.queue[: self.batch_size] if not p.is_labeled]:
            verdict = self.answer_key.answer(p)
            if verdict is None:
                self.unanswerable.add(p.id)
                skipped += 1
                continue
            self.answers_since_update += 1
            p.label, p.label_reason = verdict
            p.labeled_by, p.labeled_at, p.label_source = RECORD, now, "human"
            if self.memory is not None:
                self.memory.record_point(p, self.session_id, source="oracle")
            answers.append({"id": p.id, "timestamp": p.timestamp[:16], "sensor_id": p.sensor_id,
                            "variable": p.variable, "detector": p.detector,
                            "label": p.label, "reason": p.label_reason})
        self.queue = [p for p in self.queue if p.id not in self.unanswerable]
        after = self._after_answer()
        after["update_due"] = self.answers_since_update > 0   # the whole batch is in
        return {"ok": True, "answered": len(answers), "skipped": skipped,
                "n_errors": sum(a["label"] == "anomaly" for a in answers),
                "answers": answers, **after}

    def answer_counts(self) -> dict:
        """Who settled the readings decided so far."""
        c = {"you": 0, "record": 0, "stretch": 0, "memory": 0}
        for p in self.points:
            if p.label is None:
                continue
            if p.label_source == "human":
                c["record" if p.labeled_by == RECORD else "you"] += 1
            elif p.label_source == "stretch":
                c["stretch"] += 1
            else:                                   # earlier answers, or a rule
                c["memory"] += 1
        return c

    def set_batch_size(self, n) -> dict:
        """Change how many readings a batch asks about, and rebuild the queue."""
        try:
            n = int(n)
        except (TypeError, ValueError):
            return {"ok": False, "error": "batch size must be a number"}
        self.batch_size = max(5, min(200, n))
        if self.points:
            self.queue = self._next_questions()
        return {"ok": True, "batch_size": self.batch_size, "n_queue": len(self.queue)}

    def set_walk(self, walk: str) -> dict:
        """Review the whole timeline at once, or walk forward period by period."""
        if walk not in ("", "M", "Q"):
            return {"ok": False, "error": "walk must be '', 'M' or 'Q'"}
        self.walk = walk
        self.period = self._next_period()
        if self.points:
            self.queue = self._next_questions()
        return {"ok": True, "walk": self.walk, "period": self.period, "n_queue": len(self.queue)}

    # -- which questions come next -------------------------------------------

    def _period_of(self, p: AnomalyPoint) -> str:
        if self.walk == "M":
            return p.timestamp[:7]
        return f"{p.timestamp[:4]}Q{(int(p.timestamp[5:7]) - 1) // 3 + 1}"

    def _next_period(self, after: str | None = None, current: str | None = None) -> str | None:
        """The oldest period with open flags: after `after` when a batch has just
        finished there, otherwise from `current` on."""
        if not self.walk:
            return None
        periods = sorted({self._period_of(p) for p in self.points
                          if not p.is_labeled and p.verdict == "dubious"})
        if after is not None:
            return next((q for q in periods if q > after), None)
        return next((q for q in periods if current is None or q >= current), None)

    def _next_questions(self) -> list[AnomalyPoint]:
        pool = self.points
        if self.walk:
            pool = [p for p in pool if self._period_of(p) == self.period]
        answered = None
        if self.avoid_repeats:
            answered = (example_points(self.memory.labeled_examples())
                        if self.memory is not None else [])
        return [p for p in select_active_batch(pool, budget=self.batch_size, answered=answered)
                if p.id not in self.unanswerable]

    # -- updating the timeline after a batch ------------------------------------

    def update_timeline(self) -> None:
        """Apply a finished batch to the rest of the timeline, and say what changed.

        Rules from the answers and reasons (with a model), then a re-scan with
        the retuned checks, recalled answers and similar-answer votes. Runs in
        the background; answers are refused until it finishes.
        """
        self.status = "running"
        n = self.answers_since_update
        before = self.baseline or self._snapshot()
        answered = {p.id: p.timestamp for p in self.points if p.label_source in ("human", "stretch")
                    and before.get(p.id, (None,))[0] is None}
        rules: dict = {}
        if self.provider is not None and self.answers_for_rules():
            self.message = "Claude is writing rules from your answers"
            try:
                rules = self.write_rules()
            except Exception as exc:     # the answers stay queued for the next batch
                rules = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        self.message = "Updating the timeline"
        self.run_pipeline(event=f"Updated after {n} answers" if n else "Updated", advance=n > 0,
                          on_done=lambda: setattr(self, "last_update",
                                                  self._what_changed(before, n, rules, answered)))

    def _snapshot(self) -> dict:
        return {p.id: (p.label, p.verdict, p.confidence, p.detector, p.timestamp, p.label_source)
                for p in self.points}

    def _what_changed(self, before: dict, n: int, rules: dict, answered: dict | None = None) -> dict:
        """Compare the flags before and after an update, for the summary.

        The readings just answered are not changes the update made for anyone,
        so `answered` (id to timestamp) leaves them out.
        """
        answered = answered or {}
        def outcome(label, verdict):
            if label == "anomaly" or (label is None and verdict == "definite"):
                return "error"
            if label == "normal" or (label is None and verdict == "likely_false"):
                return "fine"
            return None

        times = [b[4] for b in before.values() if b[5] == "human"] + list(answered.values())
        latest = max(times) if times else ""
        statements = {i.id: i.statement for i in self.knowledge.items} if self.knowledge else {}
        now = {p.id: p for p in self.points}
        errors, fine, to_error, to_fine, rescored, by_rule = [], [], [], [], 0, {}
        for pid, p in now.items():
            old = before.get(pid)
            if old is None or pid in answered or outcome(old[0], old[1]) is not None:
                continue
            result = outcome(p.label, p.verdict)
            rule = p.labeled_by.removeprefix("knowledge:") if p.label_source == "rule" else p.evidence.get("rule")
            if result is not None:
                (errors if result == "error" else fine).append(p)
                if rule:
                    by_rule[rule] = by_rule.get(rule, 0) + 1
            elif ((p.confidence or 0) >= DECIDE_AT) != ((old[2] or 0) >= DECIDE_AT):
                # Still open, but the product now treats it the other way.
                (to_error if (p.confidence or 0) >= DECIDE_AT else to_fine).append(p)
                if rule:
                    by_rule[rule] = by_rule.get(rule, 0) + 1
            elif abs((p.confidence or 0) - (old[2] or 0)) >= 0.05:
                rescored += 1
        gone = [b for pid, b in before.items()
                if pid not in now and pid not in answered and outcome(b[0], b[1]) is None]
        by_check: dict[str, int] = {}
        for b in gone:
            by_check[b[3]] = by_check.get(b[3], 0) + 1

        def example(p) -> dict:
            rule = p.labeled_by.removeprefix("knowledge:") if p.label_source == "rule" else p.evidence.get("rule")
            return {"id": p.id, "timestamp": p.timestamp[:16], "sensor_id": p.sensor_id,
                    "variable": p.variable, "detector": p.detector, "value": p.value,
                    "outcome": "error" if p.id in error_ids else "fine",
                    "settled": p.id in settled_ids,
                    "cause": f"Rule: {statements.get(rule, rule)}" if rule else "Similar past answers"}

        def spread(items, k=4):
            items = sorted(items, key=lambda p: p.timestamp)
            step = max(1, len(items) // k)
            return items[::step][:k]

        moved = errors + fine + to_error + to_fine
        error_ids = {p.id for p in errors + to_error}
        settled_ids = {p.id for p in errors + fine}
        written = [r for r in (rules.get("rules") or [])] if rules.get("ok") else []
        return {
            "n_answers": n,
            "settled_error": len(errors), "settled_fine": len(fine),
            "leans_error": len(to_error), "leans_fine": len(to_fine),
            "no_longer_flagged": len(gone), "no_longer_flagged_by_check": by_check,
            "new_flags": sum(1 for pid in now if pid not in before),
            "rescored": rescored,
            "later": sum(1 for p in moved if p.timestamp > latest) + sum(1 for b in gone if b[4] > latest),
            "examples": [example(p) for p in spread(errors) + spread(fine) + spread(to_error) + spread(to_fine)],
            "rules_written": [{"id": r["id"], "statement": r["statement"], "action": r["action"],
                               "n_settled": by_rule.get(r["id"], 0)} for r in written],
            "rules_used": [{"id": k, "statement": statements.get(k, k), "n_settled": v}
                           for k, v in sorted(by_rule.items(), key=lambda kv: -kv[1])
                           if k not in {r["id"] for r in written}][:5],
            "rules_error": rules.get("error") if not rules.get("ok") and rules else None,
            "rules_refused": len(rules.get("rejected") or []),
        }

    def set_rule_disabled(self, rule_id: str, disabled: bool = True) -> dict:
        self.open_memory()
        if not self.knowledge.set_disabled(rule_id, disabled):
            return {"ok": False, "error": "unknown rule"}
        return {"ok": True, "update_due": bool(self.points)}

    # -- versions ---------------------------------------------------------------

    def answers_for_rules(self) -> list[AnomalyPoint]:
        """Answers not yet written up as rules, including those from before a re-run."""
        if self.provider is None:
            return []
        fresh = {p.id: p for p in self.pending_rules if p.id not in self.distilled_ids}
        fresh.update({p.id: p for p in self.points
                      if p.label_source == "human" and p.id not in self.distilled_ids})
        return list(fresh.values())

    def version(self) -> dict:
        names = {"claude-sonnet-5-5": "Claude Sonnet 5.5", "claude-opus-5-5": "Claude Opus 5.5"}
        if not self.llm_model:
            return {"llm": False, "model": None,
                    "label": "Learns from your answers (no LLM)"}
        name = names.get(self.llm_model, self.llm_model)
        return {"llm": True, "model": self.llm_model, "name": name,
                "label": f"Learns from your answers + {name} writes rules"}

    def write_rules(self) -> dict:
        """Have the model turn this session's new answers into rules.

        The model call runs without the lock -- it takes tens of seconds and
        the analyst may keep reviewing meanwhile. Only answers given since the
        last write are sent, so nothing is learned twice.
        """
        from review.distill import distill_points

        if self.provider is None:
            return {"ok": False, "error": "This version does not use an LLM."}
        if self.writing_rules:
            return {"ok": False, "error": "Already writing rules."}
        with self.lock:
            fresh = self.answers_for_rules()
            if not fresh:
                return {"ok": False, "error": "No new answers since rules were last written."}
            history = self.memory.history_digest(fresh, exclude_session=self.session_id)
            self.writing_rules = True
        try:
            out = distill_points(fresh, self.provider, self.knowledge, self.session_id,
                                 history=history)
        finally:
            self.writing_rules = False
        with self.lock:
            self.distilled_ids.update(p.id for p in fresh)
            self.knowledge.load()
            # New rules re-score what is still open, so the next question
            # already reflects them.
            self.knowledge.apply(self.points)
            self.queue = [p for p in self.queue if not p.is_labeled]
        return {"ok": True, "n_answers": len(fresh), "n_rules": out["n_items"],
                "rules": out["items"], "rejected": out["rejected"]}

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
        self.answers_since_update += 1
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

        return {"ok": True, "applied_to_stretch": applied, **self._after_answer()}

    def label_range(self, point_id: str, start: str, end: str, reason: str,
                    view_start: str = "", view_end: str = "") -> dict:
        """Answer a stretch in two parts: marked readings are errors, the rest fine.

        For a stretch that is only partly wrong -- a sensor fouling partway
        through, a storm with one glitch on top -- the analyst marks the faulty
        hours on the chart. That is two judgements ("these are errors", "these
        are fine"), so it counts as two votes, not one per reading: one reading
        on each side is recorded as a direct answer (the reading they were
        asked about stands for its own side) and the rest as covered by those
        answers, exactly like a stretch answer. Readings someone already
        decided keep their answer, and readings outside the chart the analyst
        saw (`view_start` to `view_end`) stay undecided. Times are
        "YYYY-MM-DD HH:MM".
        """
        target = next((p for p in self.points if p.id == point_id), None)
        if target is None:
            return {"ok": False, "error": "unknown point"}
        run = self.stretch_of(target)
        if len(run) < 2:
            return {"ok": False, "error": "this reading is not part of a stretch"}

        def marked(p) -> bool:
            return start <= p.timestamp[:16] <= end

        def seen(p) -> bool:
            ts = p.timestamp[:16]
            return (not view_start or ts >= view_start) and (not view_end or ts <= view_end)

        open_ = [p for p in run if seen(p) and (p is target or not p.is_labeled)]
        bad = [p for p in open_ if marked(p)]
        fine = [p for p in open_ if not marked(p)]
        if not bad:
            return {"ok": False, "error": "no readings of this stretch are inside the marked range"}

        def representative(side):
            if not side:
                return None
            return target if target in side else side[len(side) // 2]

        direct = {id(representative(bad)), id(representative(fine))}
        now = _dt.datetime.now().isoformat(timespec="seconds")
        note = f"[marked {start[5:]} to {end[5:]} as errors] {reason}".strip()
        for p in open_:
            is_direct = id(p) in direct
            p.label = "anomaly" if marked(p) else "normal"
            p.label_reason = reason if is_direct else note
            p.labeled_by = self.reviewer
            p.labeled_at = now
            p.label_source = "human" if is_direct else "stretch"
            self.answers_since_update += 1 if is_direct else 0
            if self.memory is not None:
                self.memory.record_point(p, self.session_id,
                                         source="human" if is_direct else "stretch")
        return {"ok": True, "n_errors": len(bad), "n_fine": len(fine), **self._after_answer()}

    def _after_answer(self) -> dict:
        """Re-score similar readings and refill the queue after any answer.

        Each answer immediately re-scores similar unlabelled readings, so the
        next question the analyst is asked is better than the last.
        """
        prop = propagate_labels(
            self.points,
            examples=self.memory.labeled_examples() if self.memory is not None else None,
        )
        self.queue = [p for p in self.queue if not p.is_labeled]
        if len(self.queue) < max(3, self.batch_size // 4):
            seen = {p.id for p in self.queue}
            for p in self._next_questions():
                if p.id not in seen:
                    self.queue.append(p)
        return {
            "propagated": prop.get("n_updated", 0),
            "labeled": sum(1 for p in self.points if p.is_human_labeled),
            "remaining": len(self.queue),
            # A batch is done: enough answers, or nothing left to ask here.
            "update_due": self.answers_since_update >= self.batch_size
                          or (self.answers_since_update > 0 and not self.queue),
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
