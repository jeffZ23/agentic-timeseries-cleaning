"""Three-tier memory that feeds expert judgement back into detection.

The knowledge base of distilled rules is one kind of memory, but on its own it
only acts *after* detection, as a filter over what the detectors already
flagged. Expert judgement should also change what gets flagged in the first
place, and how it gets repaired. That needs two more tiers, both deterministic:

  episodic     every decision a person made, verbatim, in an append-only
               ledger. Exact recall: the same anomaly is never asked twice.
               This is also the audit record -- who decided what, and when --
               with no model in the path.

  calibration  per (detector, sensor, variable): how often experts confirmed
               vs rejected that detector's findings there. Derived from the
               ledger. If analysts keep rejecting spike flags on one sensor,
               the spike detector becomes stricter *on that sensor*, before it
               flags anything. This is how "similar mistakes won't happen".

  semantic     the distilled rules (review/knowledge.py). Generalise to new
               events matching a pattern; may also carry detector parameter
               overrides or a known correction.

The three tiers produce one `DetectorPolicy`, which the detection tools consult
per series. The agent never sees the policy and does not need to: memory shapes
the tools' behaviour underneath the orchestration layer, so a run with memory
and a run without it call the same tools with the same arguments.

Storage is SQLite. Several analysts at an agency will write to this at once,
conflicts between reviewers must be queryable, and a single-file database is
still something an auditor can open. Every adjustment the policy makes is
recorded as a human-readable note so the run report can say exactly why a
threshold moved.
"""

from __future__ import annotations

import datetime as _dt
import json
import sqlite3
import threading
from dataclasses import dataclass, field
from pathlib import Path

from review.candidates import AnomalyEvent

DEFAULT_DB = Path("knowledge/memory.sqlite")

# Sources of a decision. Only primary judgements (a person, or the oracle
# standing in for one) feed calibration; anything the system decided for itself
# by recalling memory is excluded, or it would learn from its own echoes.
PRIMARY_SOURCES = ("human", "oracle")

# An answer an analyst chose to extend to the rest of a stretch ("apply to all
# 11 readings"). It is a real decision about each of those readings -- they are
# repaired, and never asked about again -- but it is ONE judgement, so it must
# not count as eleven independent votes when calibrating a detector.
STRETCH_SOURCE = "stretch"
RECALL_SOURCES = PRIMARY_SOURCES + (STRETCH_SOURCE,)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id    TEXT    NOT NULL,
    session_id  TEXT    NOT NULL,
    reviewer    TEXT    NOT NULL,
    verdict     TEXT    NOT NULL,
    reason      TEXT,
    detector    TEXT    NOT NULL,
    sensor_id   TEXT    NOT NULL,
    variable    TEXT    NOT NULL,
    start_ts    TEXT,
    end_ts      TEXT,
    n_points    INTEGER,
    confidence  REAL,
    source      TEXT    NOT NULL,
    created_at  TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_decisions_event  ON decisions(event_id);
CREATE INDEX IF NOT EXISTS ix_decisions_series ON decisions(detector, sensor_id, variable);
"""


@dataclass
class Recall:
    """Result of looking an event up in the ledger."""

    verdict: str | None          # "confirmed" | "rejected" | None
    reviewer: str = ""
    reason: str = ""
    decided_at: str = ""
    n_decisions: int = 0
    conflict: bool = False       # reviewers disagreed; do not auto-apply
    source: str = ""             # human | oracle | stretch


# Bounds on how far calibration may move a threshold. Memory may make a detector
# more or less strict, never disable it and never make it absurd; anything
# outside these bounds is a job for a rule an expert wrote deliberately.
_PARAM_BOUNDS = {
    ("spike", "n_sigma"): (3.5, 10.0),
    ("flatline", "min_run"): (4, 48),
    ("drift", "min_offset"): (1.0, 12.0),
    ("noise_burst", "ratio"): (2.0, 6.0),
}

# Evidence stored with each point decision: the similarity features plus the
# context a rule may condition on.
_STORED_EVIDENCE = (
    "robust_z_local", "robust_z_series", "network_residual_z", "pct_in_series",
    "run_length", "peers_informative", "value", "month", "hour",
)

# Evidence needed before calibration acts on a series. Below this a rejection
# rate is noise; above it, a pattern.
MIN_EVIDENCE = 5


def _adjust(detector: str, base: dict, counts: dict) -> dict:
    """One bounded parameter step in the direction the verdicts justify.

    Calibration only ever TIGHTENS. The ledger contains only readings the
    detector flagged, and the review queue shows the most extreme of those
    first; a run of confirmations therefore proves the threshold is not too
    loose at the extremes -- it says nothing about the marginal readings
    nobody was shown. (Live check: loosening spike n_sigma 5.0 -> 4.25 after
    14/15 confirmations added 340 flags, all false.) A rejection, by
    contrast, is direct evidence that flags at the current threshold are
    wrong. Loosening is available only through an explicit expert rule with
    `detector_params`, written for a stated reason.
    """
    n = counts["confirmed"] + counts["rejected"]
    if n == 0:
        return {}
    reject_rate = counts["rejected"] / n
    if reject_rate < 0.5:
        return {}
    adj: dict = {}
    if detector == "spike" and "n_sigma" in base:
        adj["n_sigma"] = base["n_sigma"] * 1.5
    elif detector == "flatline" and "min_run" in base:
        adj["min_run"] = int(base["min_run"] * 2)
    elif detector == "drift" and "min_offset" in base:
        adj["min_offset"] = base["min_offset"] * 2.0
    elif detector == "noise_burst" and "ratio" in base:
        adj["ratio"] = base["ratio"] * 1.5
    for param, value in list(adj.items()):
        lo, hi = _PARAM_BOUNDS.get((detector, param), (value, value))
        adj[param] = type(base[param])(min(hi, max(lo, value)))
    return adj


def _describe_level(key: tuple[str, str, str]) -> str:
    _, sensor, variable = key
    if sensor != "*" and variable != "*":
        return f"on {sensor}/{variable}"
    if variable == "*" and sensor != "*":
        return f"on {sensor} (all variables)"
    if sensor == "*" and variable != "*":
        return f"on {variable} (all sensors)"
    return "network-wide"


@dataclass
class DetectorPolicy:
    """Per-series parameter overrides, with the reason for each one."""

    overrides: dict[tuple[str, str, str], dict] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    # The same changes as structured records, for an interface to explain.
    changes: list[dict] = field(default_factory=list)

    def _matching_keys(self, detector: str, sensor_id: str, variable: str):
        # Broadest first, so the most specific override is applied last and wins.
        return (
            (detector, "*", "*"),
            (detector, "*", variable),
            (detector, sensor_id, "*"),
            (detector, sensor_id, variable),
        )

    def params(self, detector: str, sensor_id: str, variable: str, defaults: dict) -> dict:
        """Effective parameters for one series: defaults updated by any override."""
        out = dict(defaults)
        for key in self._matching_keys(detector, sensor_id, variable):
            out.update(self.overrides.get(key, {}))
        return out

    def has_override(self, detector: str, sensor_id: str, variable: str) -> bool:
        return any(k in self.overrides for k in self._matching_keys(detector, sensor_id, variable))

    def summary(self) -> dict:
        return {"n_series_adjusted": len(self.overrides), "notes": list(self.notes)}


class _LockedConnection:
    """A SQLite connection shared safely across threads.

    The web application runs detection on a worker thread while HTTP handlers
    answer on others, so one connection is genuinely shared. SQLite's
    same-thread guard exists to catch *unsynchronised* sharing; opting out of it
    without serialising access would be the real bug, so every statement here
    goes through one lock.
    """

    def __init__(self, path) -> None:
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._lock = threading.RLock()

    def execute(self, *a, **kw):
        # Rows are materialised inside the lock: a cursor read after release
        # would touch the connection from an unsynchronised thread.
        with self._lock:
            return self._conn.execute(*a, **kw).fetchall()

    def executescript(self, *a, **kw):
        with self._lock:
            return self._conn.executescript(*a, **kw)

    def commit(self):
        with self._lock:
            return self._conn.commit()

    def close(self):
        with self._lock:
            return self._conn.close()


class MemoryStore:
    """The episodic ledger and everything derived from it."""

    def __init__(self, db_path: Path | str = DEFAULT_DB) -> None:
        self.path = Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = _LockedConnection(self.path)
        self._conn.executescript(_SCHEMA)
        # Ledgers written before point features were stored lack the column.
        cols = {r[1] for r in self._conn.execute("PRAGMA table_info(decisions)")}
        if "features" not in cols:
            self._conn.execute("ALTER TABLE decisions ADD COLUMN features TEXT")
            self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    # -- episodic: record and recall ------------------------------------------

    def record(self, event: AnomalyEvent, session_id: str, source: str) -> None:
        """Append one decision. Never updates -- the ledger is history."""
        if event.human_verdict not in ("confirmed", "rejected"):
            return
        self._conn.execute(
            """INSERT INTO decisions
               (event_id, session_id, reviewer, verdict, reason, detector,
                sensor_id, variable, start_ts, end_ts, n_points, confidence,
                source, created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                event.id, session_id, event.reviewed_by, event.human_verdict,
                event.human_reason, event.detector, event.sensor_id,
                event.variable, event.start, event.end, event.n_points,
                event.confidence, source,
                _dt.datetime.now().isoformat(timespec="seconds"),
            ),
        )
        self._conn.commit()

    def record_point(self, point, session_id: str, source: str) -> None:
        """Append one point-level label.

        Points and segments share one ledger deliberately: an auditor asking
        "what has anyone ever decided about this gauge?" should get a single
        answer, not two partial ones. `n_points = 1` marks a point decision.
        """
        if point.label not in ("anomaly", "normal"):
            return
        # The evidence travels with the verdict, so a later dataset can ask
        # "what did people decide about readings that looked like this?" --
        # the ids of new readings never match old ones, but their evidence can.
        features = json.dumps({k: point.evidence.get(k) for k in _STORED_EVIDENCE})
        self._conn.execute(
            """INSERT INTO decisions
               (event_id, session_id, reviewer, verdict, reason, detector,
                sensor_id, variable, start_ts, end_ts, n_points, confidence,
                source, created_at, features)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (point.id, session_id, point.labeled_by or "unknown",
             "confirmed" if point.label == "anomaly" else "rejected",
             point.label_reason, point.detector, point.sensor_id, point.variable,
             point.timestamp, point.timestamp, 1, point.confidence, source,
             _dt.datetime.now().isoformat(timespec="seconds"), features),
        )
        self._conn.commit()

    def labeled_examples(self) -> list[dict]:
        """Every primary point decision that carries its evidence.

        One verdict per reading: if people disagreed about a reading it is left
        out, for the same reason recall refuses to auto-apply a conflict.
        """
        rows = self._conn.execute(
            """SELECT event_id, verdict, detector, sensor_id, variable, start_ts,
                      reviewer, features
               FROM decisions
               WHERE n_points = 1 AND features IS NOT NULL AND source IN (?, ?)""",
            PRIMARY_SOURCES,
        )
        by_id: dict[str, dict] = {}
        conflicted: set[str] = set()
        for event_id, verdict, detector, sensor, variable, ts, reviewer, features in rows:
            prior = by_id.get(event_id)
            if prior and prior["verdict"] != verdict:
                conflicted.add(event_id)
            by_id[event_id] = {
                "id": event_id, "verdict": verdict, "detector": detector,
                "sensor_id": sensor, "variable": variable, "timestamp": ts,
                "reviewer": reviewer, "evidence": json.loads(features),
            }
        return [v for k, v in by_id.items() if k not in conflicted]

    def record_adjustment(self, adj, session_id: str, source: str) -> None:
        """Append one segment-level calibration decision."""
        if adj.label not in ("adjust", "leave"):
            return
        self._conn.execute(
            """INSERT INTO decisions
               (event_id, session_id, reviewer, verdict, reason, detector,
                sensor_id, variable, start_ts, end_ts, n_points, confidence,
                source, created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (adj.id, session_id, adj.labeled_by or "unknown",
             "confirmed" if adj.label == "adjust" else "rejected",
             adj.label_reason, adj.detector, adj.sensor_id, adj.variable,
             adj.start, adj.end, adj.n_points, adj.confidence, source,
             _dt.datetime.now().isoformat(timespec="seconds")),
        )
        self._conn.commit()

    def recall(self, event_id: str) -> Recall:
        """What was previously decided about exactly this event, if anything.

        Only primary decisions count. If reviewers disagreed the recall is
        marked as a conflict and the caller must not auto-apply it: a
        disagreement between two analysts is precisely the case that needs a
        third opinion, not a coin flip on insertion order.
        """
        rows = self._conn.execute(
            """SELECT verdict, reviewer, reason, created_at, source FROM decisions
               WHERE event_id = ? AND source IN (?, ?, ?)
               ORDER BY created_at DESC""",
            (event_id, *RECALL_SOURCES),
        )
        if not rows:
            return Recall(verdict=None)
        verdicts = {r[0] for r in rows}
        latest = rows[0]
        return Recall(
            verdict=latest[0] if len(verdicts) == 1 else None,
            reviewer=latest[1],
            reason=latest[2] or "",
            decided_at=latest[3],
            n_decisions=len(rows),
            conflict=len(verdicts) > 1,
            source=latest[4],
        )

    def apply_recall(self, events: list[AnomalyEvent]) -> dict:
        """Settle events the ledger already answers. Runs before any model."""
        settled = conflicts = 0
        for e in events:
            if e.is_settled:
                continue
            r = self.recall(e.id)
            if r.conflict:
                conflicts += 1
                e.explanation = (
                    f"[previous reviewers disagreed on this exact event; "
                    f"latest: {r.reviewer}] " + (e.explanation or "")
                )
                continue
            if r.verdict is None:
                continue
            e.human_verdict = r.verdict
            e.human_reason = f"[recalled] {r.reason}"
            e.reviewed_by = f"ledger:{r.reviewer}"
            e.reviewed_at = r.decided_at
            settled += 1
        return {"n_recalled": settled, "n_conflicts": conflicts}

    # -- calibration: derived from the ledger ----------------------------------

    def calibration(self) -> dict[tuple[str, str, str], dict]:
        """Confirmed/rejected counts per (detector, sensor, variable)."""
        rows = self._conn.execute(
            """SELECT detector, sensor_id, variable, verdict, COUNT(*)
               FROM decisions WHERE source IN (?, ?)
               GROUP BY detector, sensor_id, variable, verdict""",
            PRIMARY_SOURCES,
        )
        out: dict[tuple[str, str, str], dict] = {}
        for detector, sensor, variable, verdict, n in rows:
            key = (detector, sensor, variable)
            out.setdefault(key, {"confirmed": 0, "rejected": 0})[verdict] = n
        return out

    def history_digest(
        self, events: list[AnomalyEvent], exclude_session: str = "", max_reasons: int = 3
    ) -> list[dict]:
        """What earlier sessions decided about the series touched by `events`.

        Distillation otherwise sees only one session's slice of evidence and
        cannot notice that a pattern has recurred across months. This returns,
        per (detector, sensor, variable) present in `events`, the prior
        confirmed/rejected counts, how many sessions and reviewers they span,
        and a few distinct reasons -- compact enough to ride in the same prompt.
        Only primary decisions count, and the current session is excluded so
        evidence is never counted twice.
        """
        keys = sorted({(e.detector, e.sensor_id, e.variable) for e in events})
        out: list[dict] = []
        for detector, sensor, variable in keys:
            rows = self._conn.execute(
                """SELECT verdict, reviewer, session_id, reason FROM decisions
                   WHERE detector = ? AND sensor_id = ? AND variable = ?
                     AND source IN (?, ?) AND session_id != ?
                   ORDER BY created_at DESC""",
                (detector, sensor, variable, *PRIMARY_SOURCES, exclude_session),
            )
            if not rows:
                continue
            reasons: list[str] = []
            for _, _, _, reason in rows:
                r = (reason or "").strip()
                if r and r not in reasons:
                    reasons.append(r)
                if len(reasons) >= max_reasons:
                    break
            out.append({
                "detector": detector,
                "sensor": sensor,
                "variable": variable,
                "confirmed": sum(r[0] == "confirmed" for r in rows),
                "rejected": sum(r[0] == "rejected" for r in rows),
                "n_sessions": len({r[2] for r in rows}),
                "reviewers": sorted({r[1] for r in rows}),
                "example_reasons": reasons,
            })
        return out

    @staticmethod
    def _guard_distilled(item, key, params: dict, policy: "DetectorPolicy", defaults: dict) -> dict:
        """Parameters a model-written rule may set, given what calibration already did.

        Two failures seen on the Logan River record. A rule scoped to pH values
        of 8.2-8.4 pinned the stuck-sensor run length for the whole pH series,
        far beyond its evidence; and because it pinned 8 hours after
        calibration had already raised the threshold to 12, a rule learned
        from false alarms made detection *looser* and added 382 flags, 375 of
        them false.

          * parameters act on a whole series, so the rule's scope must be a
            whole series (detector, sensor, variable) -- nothing narrower
          * a rule learned from false alarms may only make detection stricter,
            one learned from confirmed faults only more sensitive, and an
            advisory one not at all (every parameter here is higher = stricter)
        """
        if set(item.scope) - {"detector", "sensor_id", "variable"}:
            policy.notes.append(f"rule '{item.id}': parameters ignored, scope narrower than a series")
            return {}
        if item.action not in ("suppress", "confirm"):
            return {}
        current = policy.params(key[0], key[1], key[2], defaults.get(key[0], {}))
        pick = max if item.action == "suppress" else min
        return {k: (pick(v, current[k]) if k in current else v) for k, v in params.items()}

    def _calibration_levels(self) -> dict[tuple[str, str, str], dict]:
        """Confirmed/rejected counts at every level that has enough evidence.

        Returns policy keys -- with "*" wildcards for the broader levels --
        mapped to {"confirmed", "rejected"}. Levels below their evidence or
        diversity bar are omitted, so callers need not re-check the gates.
        """
        rows = self._conn.execute(
            """SELECT detector, sensor_id, variable, verdict, COUNT(*)
               FROM decisions WHERE source IN (?, ?)
               GROUP BY detector, sensor_id, variable, verdict""",
            PRIMARY_SOURCES,
        )

        agg: dict[tuple[str, str, str], dict] = {}
        for detector, sensor, variable, verdict, n in rows:
            for key in (
                (detector, sensor, variable),
                (detector, sensor, "*"),
                (detector, "*", variable),
                (detector, "*", "*"),
            ):
                a = agg.setdefault(
                    key, {"confirmed": 0, "rejected": 0, "sensors": set(), "variables": set()}
                )
                a[verdict] = a.get(verdict, 0) + n
                a["sensors"].add(sensor)
                a["variables"].add(variable)

        out: dict[tuple[str, str, str], dict] = {}
        for key, a in agg.items():
            n = a["confirmed"] + a["rejected"]
            _, sensor, variable = key
            if sensor != "*" and variable != "*":
                ok = n >= MIN_EVIDENCE
            elif variable == "*" and sensor != "*":
                ok = n >= 2 * MIN_EVIDENCE and len(a["variables"]) >= 2
            elif sensor == "*" and variable != "*":
                ok = n >= 2 * MIN_EVIDENCE and len(a["sensors"]) >= 2
            else:
                ok = n >= 2 * MIN_EVIDENCE and len(a["sensors"]) >= 3
            if ok:
                out[key] = {"confirmed": a["confirmed"], "rejected": a["rejected"]}
        return out

    def stats(self) -> dict:
        # "Decisions" counts judgements actually made. Answers extended to a
        # stretch are reported separately, or one click on an 11-hour stuck run
        # would read as eleven decisions.
        n, = self._conn.execute(
            "SELECT COUNT(*) FROM decisions WHERE source IN (?, ?)", PRIMARY_SOURCES
        )[0]
        covered, = self._conn.execute("SELECT COUNT(*) FROM decisions")[0]
        reviewers, = self._conn.execute(
            "SELECT COUNT(DISTINCT reviewer) FROM decisions WHERE source IN (?, ?)",
            PRIMARY_SOURCES,
        )[0]
        sessions, = self._conn.execute(
            "SELECT COUNT(DISTINCT session_id) FROM decisions"
        )[0]
        return {
            "n_decisions": n,
            "n_readings_covered": covered,
            "n_reviewers": reviewers,
            "n_sessions": sessions,
        }

    # -- policy: what detection should do differently --------------------------

    def build_policy(self, defaults: dict[str, dict], rules=None) -> DetectorPolicy:
        """Turn calibration and rules into per-series detector parameters.

        Calibration tightens thresholds where analysts have rejected flags, by
        a bounded amount, at four levels of generality:

            (detector, sensor, variable)   >= MIN_EVIDENCE decisions
            (detector, sensor, *)          >= 2x, spanning >= 2 variables
            (detector, *, variable)        >= 2x, spanning >= 2 sensors
            (detector, *, *)               >= 2x, spanning >= 3 sensors

        Broader levels demand more evidence *and* more diversity, so five
        decisions on one series can never masquerade as a network-wide
        pattern. The most specific level that qualifies wins for a series.
        Rules may pin parameters explicitly via `detector_params`; a rule an
        expert wrote wins over a statistic.

        Args:
            defaults: {detector: {param: value}} the tools would otherwise use.
            rules: iterable of KnowledgeItem (optional).
        """
        policy = DetectorPolicy()

        for key, counts in self._calibration_levels().items():
            detector = key[0]
            if detector not in defaults:
                continue
            adj = _adjust(detector, defaults[detector], counts)
            if not adj:
                continue
            policy.overrides[key] = adj
            base = defaults[detector]
            what = ", ".join(f"{k} {base[k]} -> {v}" for k, v in adj.items())
            where = _describe_level(key)
            n = counts["confirmed"] + counts["rejected"]
            for k, v in adj.items():
                policy.changes.append({
                    "source": "calibration", "detector": detector, "sensor_id": key[1],
                    "variable": key[2], "param": k, "before": base[k], "after": v,
                    "rejected": counts["rejected"], "n": n,
                })
            policy.notes.append(
                f"{detector} {where}: {what} "
                f"(analysts rejected {counts['rejected']} of {n} findings)"
            )

        for item in rules or []:
            params = getattr(item, "detector_params", None)
            scope = getattr(item, "scope", {}) or {}
            if not params or not scope.get("detector"):
                continue
            key = (scope["detector"], scope.get("sensor_id", "*"), scope.get("variable", "*"))
            if getattr(item, "origin", "") == "distilled":
                params = self._guard_distilled(item, key, params, policy, defaults)
                if not params:
                    continue
            before = policy.params(key[0], key[1], key[2], defaults.get(key[0], {}))
            policy.overrides.setdefault(key, {}).update(params)
            policy.notes.append(
                f"rule '{item.id}' pins {params} for {key[0]} on {key[1]}/{key[2]}"
            )
            for k, v in params.items():
                policy.changes.append({
                    "source": "rule", "rule": item.statement, "detector": key[0],
                    "sensor_id": key[1], "variable": key[2], "param": k,
                    "before": before.get(k), "after": v,
                })

        return policy
