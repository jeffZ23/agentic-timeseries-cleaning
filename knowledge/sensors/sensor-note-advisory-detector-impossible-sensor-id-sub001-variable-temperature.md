---
id: sensor-note-advisory-detector-impossible-sensor-id-sub001-variable-temperature
kind: sensor_note
action: advisory
confidence: medium
scope:
  sensor_id: SUB001
  variable: temperature
  detector: impossible
source_session: 20260920T222424
author: jeffreyzhang
created: '2026-09-20'
n_supporting: 1
reviewers:
- jeffreyzhang
---

SUB001 temperature 'impossible' flags were rejected as false alarms attributed to a known noisy unit.

Single-session rejection citing 'known noisy unit'; a one-off rejection with no corroborating history is recorded as advisory only, not an auto-suppress rule.
