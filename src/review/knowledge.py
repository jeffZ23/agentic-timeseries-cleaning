"""The knowledge base: what the system has learned from domain experts.

This is the part that makes the loop worth closing. A fixed pipeline processes
every dataset with the same assumptions forever. Here, each review session
converts an expert's reasoning into durable, reusable knowledge, so the next run
starts smarter and stops asking questions that have already been settled.

Two kinds of knowledge, deliberately separated:

  rules        general patterns that generalise beyond one sensor, e.g.
               "network-wide PM2.5 elevation in early July is fireworks"
  sensor notes facts about one instrument, e.g. "BKG001 reads low after its
               October recalibration"

Two ways knowledge is applied, also deliberately separated:

  deterministic  a rule whose scope matches an event auto-resolves it, with no
                 model in the path. This is what makes the system auditable: an
                 agency can point at the exact rule, the expert who justified
                 it, and the session it came from.
  advisory       knowledge that needs judgement is rendered into the triage
                 prompt as context, influencing the LLM's explanation and
                 confidence without silently overriding anything.

Storage is one markdown file per item with YAML frontmatter: human-readable,
diffable, and reviewable in a pull request. A binary or opaque store would
undercut the entire auditability argument.
"""

from __future__ import annotations

import datetime as _dt
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from review.candidates import AnomalyEvent

DEFAULT_KNOWLEDGE_DIR = Path("knowledge")


@dataclass
class KnowledgeItem:
    """One learned fact, with the provenance that justifies trusting it."""

    id: str
    kind: str                      # "rule" | "sensor_note"
    statement: str                 # one-line human-readable claim
    action: str = "advisory"       # "suppress" | "confirm" | "advisory"
    confidence: str = "medium"     # "high" | "medium" | "low"
    scope: dict = field(default_factory=dict)
    rationale: str = ""
    source_session: str = ""
    author: str = ""
    created: str = ""
    n_supporting: int = 1
    # Distinct reviewers who have upheld this item. Promotion to `high` -- the
    # only level allowed to act without a human -- requires agreement across
    # people, not one analyst repeating themselves.
    reviewers: list = field(default_factory=list)
    # Optional explicit detector parameters this rule pins for its scope, e.g.
    # {"n_sigma": 7.0}. Consumed by memory.DetectorPolicy so a rule can change
    # what gets *flagged*, not only what gets filtered afterwards.
    detector_params: dict = field(default_factory=dict)

    def matches(self, event: AnomalyEvent) -> bool:
        """Does this item apply to the given event?

        Matching is intentionally simple and explicit -- equality on a few named
        fields plus an optional month window. An expert (or auditor) must be able
        to read a rule and predict exactly which events it will touch; anything
        cleverer would trade away the property that makes this usable in a
        regulated setting.
        """
        s = self.scope
        if not s:
            return False
        if "sensor_id" in s and s["sensor_id"] != event.sensor_id:
            return False
        if "variable" in s and s["variable"] != event.variable:
            return False
        if "detector" in s and s["detector"] != event.detector:
            return False
        if "months" in s:
            try:
                month = int(event.start[5:7])
            except (ValueError, IndexError):
                return False
            if month not in list(s["months"]):
                return False
        if "min_points" in s and event.n_points < int(s["min_points"]):
            return False
        if "network_elevated_min" in s:
            frac = event.evidence.get("network_elevated_fraction")
            if frac is None or frac < float(s["network_elevated_min"]):
                return False
        return True

    def to_markdown(self) -> str:
        front = {
            "id": self.id,
            "kind": self.kind,
            "action": self.action,
            "confidence": self.confidence,
            "scope": self.scope,
            "source_session": self.source_session,
            "author": self.author,
            "created": self.created,
            "n_supporting": self.n_supporting,
            "reviewers": list(self.reviewers),
        }
        if self.detector_params:
            front["detector_params"] = self.detector_params
        fm = yaml.safe_dump(front, sort_keys=False).strip()
        return f"---\n{fm}\n---\n\n{self.statement}\n\n{self.rationale}\n"


_FRONTMATTER = re.compile(r"^---\n(.*?)\n---\n?(.*)$", re.S)


def _slug(text: str, maxlen: int = 48) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return s[:maxlen] or "item"


def _identity(kind: str, action: str, scope: dict) -> str:
    """A rule's id is what it *does*, not how it is worded.

    Two sessions that learn "flatline flags are real faults" will phrase it
    differently every time, so an id derived from the statement would never
    merge and `n_supporting` could never reach the promotion threshold. Keying
    on (kind, action, scope) makes independent agreement accumulate.
    """
    parts = [kind, action] + [f"{k}={_scope_val(v)}" for k, v in sorted(scope.items())]
    return _slug("-".join(parts), maxlen=96)


def _scope_val(v) -> str:
    if isinstance(v, float) and v == int(v):
        v = int(v)                       # 0.0 and 0 are the same scope
    if isinstance(v, (list, tuple)):
        return "+".join(str(x) for x in v)
    return str(v)


class KnowledgeBase:
    """Loads, applies, and persists expert knowledge."""

    def __init__(self, directory: Path | str = DEFAULT_KNOWLEDGE_DIR) -> None:
        self.dir = Path(directory)
        self.items: list[KnowledgeItem] = []

    # -- persistence ---------------------------------------------------------

    def load(self) -> "KnowledgeBase":
        self.items = []
        if not self.dir.exists():
            return self
        for path in sorted(self.dir.rglob("*.md")):
            if path.name.lower() == "readme.md":
                continue
            match = _FRONTMATTER.match(path.read_text())
            if not match:
                continue
            meta = yaml.safe_load(match.group(1)) or {}
            body = match.group(2).strip().split("\n\n", 1)
            self.items.append(
                KnowledgeItem(
                    id=meta.get("id", path.stem),
                    kind=meta.get("kind", "rule"),
                    statement=body[0].strip() if body else "",
                    action=meta.get("action", "advisory"),
                    confidence=meta.get("confidence", "medium"),
                    scope=meta.get("scope") or {},
                    rationale=body[1].strip() if len(body) > 1 else "",
                    source_session=meta.get("source_session", ""),
                    author=meta.get("author", ""),
                    created=meta.get("created", ""),
                    n_supporting=int(meta.get("n_supporting", 1)),
                    reviewers=list(meta.get("reviewers") or ([meta["author"]] if meta.get("author") else [])),
                    detector_params=dict(meta.get("detector_params") or {}),
                )
            )
        return self

    def add(self, item: KnowledgeItem) -> Path:
        """Persist one item, merging with an existing rule of the same id.

        Repeated confirmation is meaningful: a rule an expert has upheld five
        times deserves more weight than a one-off remark, so `n_supporting`
        accumulates rather than resetting.
        """
        sub = "rules" if item.kind == "rule" else "sensors"
        out_dir = self.dir / sub
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{item.id}.md"

        # Merge with prior support for the same item.
        if item.author and item.author not in item.reviewers:
            item.reviewers.append(item.author)
        if path.exists():
            existing = next((i for i in self.load().items if i.id == item.id), None)
            if existing:
                item.n_supporting = existing.n_supporting + item.n_supporting
                if existing.statement and existing.statement != item.statement:
                    also = item.rationale.strip()
                    item.rationale = existing.rationale.rstrip()
                    if also:
                        item.rationale += f"\n\nAlso ({item.source_session}): {also}"
                    item.statement = existing.statement
                for r in existing.reviewers:
                    if r and r not in item.reviewers:
                        item.reviewers.append(r)
                if existing.detector_params and not item.detector_params:
                    item.detector_params = existing.detector_params

        item.confidence = self.earned_confidence(item)
        path.write_text(item.to_markdown())
        return path

    # Promotion thresholds. `high` is the only level that may act on data
    # without a person in the loop, so it must be earned by repeated,
    # independent agreement -- never by a model declaring itself sure.
    HIGH_MIN_SUPPORT = 3
    HIGH_MIN_REVIEWERS = 2

    @classmethod
    def earned_confidence(cls, item: "KnowledgeItem") -> str:
        """Confidence as a function of evidence, ignoring any declared value.

        A single session's judgement can only ever be `medium`, no matter how
        emphatic the expert or the model was. A wrong `high` rule silently
        suppresses a whole class of anomaly for every analyst on every future
        dataset; a redundant question costs thirty seconds.
        """
        distinct = len({r for r in item.reviewers if r})
        if item.n_supporting >= cls.HIGH_MIN_SUPPORT and distinct >= cls.HIGH_MIN_REVIEWERS:
            return "high"
        if item.n_supporting >= 1:
            return "medium"
        return "low"

    # -- application ---------------------------------------------------------

    def apply(self, events: list[AnomalyEvent]) -> dict:
        """Resolve events that settled knowledge already answers.

        Runs *before* the expert sees the queue, so their time goes to genuinely
        open questions. Only `high`-confidence rules are allowed to auto-resolve;
        weaker knowledge stays advisory, because silently acting on a shaky rule
        is exactly how an automated pipeline drifts away from reality.
        """
        applied: list[dict] = []
        now = _dt.datetime.now().isoformat(timespec="seconds")

        for event in events:
            if event.is_settled:
                continue
            for item in self.items:
                if item.action == "advisory" or item.confidence != "high":
                    continue
                if not item.matches(event):
                    continue
                event.human_verdict = (
                    "rejected" if item.action == "suppress" else "confirmed"
                )
                event.human_reason = f"[auto] {item.statement}"
                event.reviewed_by = f"knowledge:{item.id}"
                event.reviewed_at = now
                applied.append({"event_id": event.id, "rule_id": item.id})
                break

        return {"n_auto_resolved": len(applied), "applied": applied}

    def advisory_context(self, max_items: int = 20) -> str:
        """Render knowledge as prompt context for the triage model."""
        if not self.items:
            return ""
        lines = []
        for item in self.items[:max_items]:
            scope = ", ".join(f"{k}={v}" for k, v in item.scope.items()) or "general"
            lines.append(
                f"- ({item.confidence} confidence, upheld {item.n_supporting}x) "
                f"{item.statement}  [scope: {scope}]"
            )
        return (
            "Domain knowledge previously established by human experts at this "
            "agency. Treat it as authoritative context, but say so explicitly if "
            "the current evidence contradicts it:\n" + "\n".join(lines)
        )

    def summary(self) -> dict:
        return {
            "n_items": len(self.items),
            "by_kind": {
                k: sum(1 for i in self.items if i.kind == k)
                for k in {i.kind for i in self.items}
            },
            "by_confidence": {
                c: sum(1 for i in self.items if i.confidence == c)
                for c in {i.confidence for i in self.items}
            },
        }


def make_item(
    *,
    kind: str,
    statement: str,
    scope: dict,
    action: str,
    rationale: str,
    author: str,
    session_id: str,
    confidence: str = "medium",
    detector_params: dict | None = None,
) -> KnowledgeItem:
    """Construct a knowledge item with provenance filled in."""
    return KnowledgeItem(
        id=_identity(kind, action, scope),
        kind=kind,
        statement=statement,
        action=action,
        confidence=confidence,
        scope=scope,
        rationale=rationale,
        source_session=session_id,
        author=author,
        created=_dt.date.today().isoformat(),
        n_supporting=1,
        reviewers=[author] if author else [],
        detector_params=dict(detector_params or {}),
    )
