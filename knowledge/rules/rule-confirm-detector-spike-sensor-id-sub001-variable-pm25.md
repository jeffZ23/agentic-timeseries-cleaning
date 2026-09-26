---
id: rule-confirm-detector-spike-sensor-id-sub001-variable-pm25
kind: rule
action: confirm
confidence: medium
scope:
  sensor_id: SUB001
  variable: pm25
  detector: spike
source_session: 20260921T120208
author: jeffreyzhang
created: '2026-09-21'
n_supporting: 1
reviewers:
- jeffreyzhang
---

Recurring pm25 spike flags on SUB001 are real faults and should be auto-accepted.

The expert confirmed the recurring SUB001 pm25 spikes (38 occurrences, robust_z up to 72) as faults this session, and a prior session (jeffreyzhang) also confirmed SUB001 pm25 spikes with zero rejections; two independent sessions agree in the same direction.
