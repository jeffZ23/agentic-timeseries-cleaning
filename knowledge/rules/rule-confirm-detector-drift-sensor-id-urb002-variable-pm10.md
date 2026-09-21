---
id: rule-confirm-detector-drift-sensor-id-urb002-variable-pm10
kind: rule
action: confirm
confidence: medium
scope:
  sensor_id: URB002
  variable: pm10
  detector: drift
source_session: 20260920T222424
author: jeffreyzhang
created: '2026-09-20'
n_supporting: 1
reviewers:
- jeffreyzhang
---

Long-duration pm10 drift flags on URB002 have been confirmed as genuine faults across multiple review sessions.

Confirmed this session (z=35.4 over ~1317h) and confirmed in a prior session by jeffreyzhang; two independent sessions agree in the same direction, meeting the repeated-confirmation bar for a scoped confirm rule.
