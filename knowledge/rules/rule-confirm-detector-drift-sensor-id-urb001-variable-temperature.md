---
id: rule-confirm-detector-drift-sensor-id-urb001-variable-temperature
kind: rule
action: confirm
confidence: medium
scope:
  sensor_id: URB001
  variable: temperature
  detector: drift
source_session: 20260921T120208
author: jeffreyzhang
created: '2026-09-21'
n_supporting: 1
reviewers:
- jeffreyzhang
---

Drift flags on URB001 temperature are real offsets and should be auto-accepted.

The expert confirmed two separate URB001 temperature drift flags this session (a full-cycle span and a distinct winter-only span), overriding the agent's seasonal-warming and plausible-range doubts in both; the pattern recurred across two distinct events with an unambiguous verdict.
