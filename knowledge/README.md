# Knowledge base

Durable domain knowledge learned from expert review sessions. Each `.md` file is
one fact, written by the distillation step after a human adjudicated anomalies,
and re-read at the start of every later run.

This directory is the reason the loop is worth closing. Without it, every review
session starts from zero and the expert answers the same question forever.

## Layout

```
knowledge/
  rules/     general patterns that recur across sensors or seasons
  sensors/   facts about one specific instrument
```

## Format

Markdown with YAML frontmatter — human-readable, diffable, and reviewable in a
pull request. That is deliberate: in a regulatory setting an auditor must be able
to open the file that caused a reading to be suppressed and see who justified it.

```markdown
---
id: july-network-wide-pm25-elevation-is-fireworks
kind: rule
action: suppress
confidence: high
scope:
  variable: pm25
  detector: spike
  months: [7]
  network_elevated_min: 0.5
source_session: 20260907T134946
author: expert
created: 2026-09-07
n_supporting: 3
---

Network-wide PM2.5 elevation in early July is fireworks, not sensor fault.

Confirmed by the reviewing technician across three sensors; the elevation is
corroborated by more than half the network and coincides with a known annual
event, so it is real signal and must be preserved.
```

## Fields

| Field | Meaning |
|---|---|
| `kind` | `rule` (general) or `sensor_note` (one instrument) |
| `action` | `suppress` auto-dismisses matches, `confirm` auto-accepts, `advisory` only informs the model |
| `confidence` | only `high` items are allowed to auto-resolve anything |
| `scope` | which events this applies to — never empty |
| `n_supporting` | how many times an expert has upheld it; rises to `high` confidence at 3 |

## Scope keys

`sensor_id`, `variable`, `detector`, `months` (list of integers), `min_points`,
`network_elevated_min`. A rule with an empty scope is rejected at distillation
time, because it would apply to every event in the archive.

## Safety

Two guards keep the system from teaching itself something wrong:

1. **Only `high`-confidence items auto-resolve events.** Everything else is
   advisory context for the triage model, which can weigh it against the
   evidence in front of it and disagree.
2. **Every item carries provenance** — the session and the expert behind it — so
   any suppressed anomaly traces back to a named human decision.

A rule that turns out to be wrong is corrected by deleting or editing its file;
the next run picks up the change. Because it is all plain text under version
control, that correction is itself auditable.
