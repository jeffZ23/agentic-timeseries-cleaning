# Knowledge base

Durable domain knowledge learned from expert review sessions. Each `.md` file is
one fact, written by the distillation step after a human adjudicated anomalies,
and re-read at the start of every later run.

This directory is the reason the loop is worth closing. Without it, every review
session starts from zero and the expert answers the same question forever.

## Layout

```
knowledge/
  memory.sqlite   the decision ledger: one row per reviewer verdict, append-only
  rules/          general patterns that recur across sensors or seasons
  sensors/        facts about one specific instrument
```

The ledger is the evidence; the markdown files are conclusions distilled from
it. Calibration (detector thresholds) is not stored at all -- it is recomputed
from the ledger at the start of every run, at four levels: one series (>= 5
decisions), one sensor across variables, one variable across sensors, and
network-wide (each >= 10 decisions spanning several sensors/variables). The
most specific level with enough evidence wins. Calibration only ever
*tightens* (a majority of rejections): the ledger holds only what was flagged,
so confirmations cannot speak for the marginal readings nobody saw. Loosening
a detector requires a rule with an explicit `detector_params` pin.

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
reviewers: [expert, technician]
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
| `n_supporting` | how many sessions have upheld it |
| `reviewers` | the distinct people behind those sessions |

Confidence is **earned, never declared**: an item reaches `high` only after
`n_supporting >= 3` from at least **two distinct reviewers**. A model or a
single analyst asserting `high` is downgraded to `medium` on write. Items are
identified by what they do -- `(kind, action, scope)` -- so the same lesson
phrased differently in two sessions merges into one file with `n_supporting: 2`.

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
