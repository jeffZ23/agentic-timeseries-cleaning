---
id: single-point-sentinel-flags-on-urb001-o3-where-t
kind: sensor_note
action: advisory
confidence: medium
scope:
  sensor_id: URB001
  variable: o3
  detector: sentinel
source_session: 20260907T135125
author: oracle(acc=1)
created: '2026-09-07'
n_supporting: 1
---

Single-point sentinel flags on URB001 o3 where the local median is a plausible ozone level (~36) have nonetheless been genuine sentinel faults.

Two URB001 o3 sentinel flags (2024-08-04 and 2024-08-08) were both confirmed as genuine faults despite the agent doubting them because the local median looked like a normal reading. Two occurrences on the same sensor, but each is a single point and the confirmation logic is opaque, so advisory rather than confirm.
