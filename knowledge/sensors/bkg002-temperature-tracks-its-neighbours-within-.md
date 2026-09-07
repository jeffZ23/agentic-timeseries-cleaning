---
id: bkg002-temperature-tracks-its-neighbours-within-
kind: sensor_note
action: suppress
confidence: high
scope:
  sensor_id: BKG002
  variable: temperature
  detector: drift
source_session: 20260907T135125
author: oracle(acc=1)
created: '2026-09-07'
n_supporting: 1
---

BKG002 temperature tracks its neighbours within normal siting differences and its long/offset temperature runs are not drift faults.

The expert rejected two separate BKG002 temperature drift flags (a 7125h warm run at z=11.5 and a 575h cold run at z=1.27), both with the identical reason that the sensor tracks neighbours within normal siting differences and no recalibration was performed. Two occurrences with unambiguous, consistent reasoning justify suppression scoped to this sensor/variable/detector.
