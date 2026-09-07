---
id: recurring-pm2-5-pm10-spike-clusters-on-a-single-
kind: rule
action: advisory
confidence: medium
scope:
  detector: spike
  variable: pm25
  min_points: 40
  network_elevated_min: 0.34
source_session: 20260907T135125
author: oracle(acc=1)
created: '2026-09-07'
n_supporting: 1
---

Recurring PM2.5/PM10 spike clusters on a single sensor are genuine instrument faults even when a substantial fraction of the network is elevated, when the majority of the flagged span shows instrument failure.

Across six confirmed spike cases (SUB001/URB002/BKG002/BKG001 pm25 and SUB002/BKG002 pm10), the agent repeatedly assumed ~34-48% network elevation meant real episodes, but the expert confirmed genuine spike faults each time citing 47-85% of the flagged span showing instrument failure. This overturns the agent's default reasoning, so it is recorded as advisory rather than auto-action because network corroboration alone is not decisive and confirmation depended on span-level failure fraction not visible to the detector.
