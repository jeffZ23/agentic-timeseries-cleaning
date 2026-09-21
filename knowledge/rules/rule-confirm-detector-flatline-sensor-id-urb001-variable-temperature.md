---
id: rule-confirm-detector-flatline-sensor-id-urb001-variable-temperature
kind: rule
action: confirm
confidence: medium
scope:
  sensor_id: URB001
  variable: temperature
  detector: flatline
source_session: 20260920T222424
author: jeffreyzhang
created: '2026-09-20'
n_supporting: 1
reviewers:
- jeffreyzhang
---

Short overnight temperature flatline flags on URB001 have been confirmed as real stuck-sensor faults across multiple sessions.

Confirmed this session (6h flat run, no neighbour elevation) and confirmed in a prior session by jeffreyzhang; two independent sessions agree, satisfying the repeated-confirmation requirement for a tightly scoped confirm.
