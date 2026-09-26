---
id: sensor-note-advisory-detector-inconsistent-months-5-sensor-id-urb002-variable-pm25
kind: sensor_note
action: advisory
confidence: medium
scope:
  sensor_id: URB002
  variable: pm25
  detector: inconsistent
  months:
  - 5
source_session: 20260921T120208
author: jeffreyzhang
created: '2026-09-21'
n_supporting: 1
reviewers:
- jeffreyzhang
---

A May 2024 pm25 inconsistency on URB002 was confirmed as a fault, distinct from URB002's prior pm10 drift history.

Single confirmed event with weak signal (robust_z_max 3.52); the agent noted prior URB002 fault history concerns pm10 drift, not pm25, so this stays advisory rather than a general rule.
