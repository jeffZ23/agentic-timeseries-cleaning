---
id: sensor-note-advisory-detector-flatline-sensor-id-bkg001-variable-pm10
kind: sensor_note
action: advisory
confidence: medium
scope:
  sensor_id: BKG001
  variable: pm10
  detector: flatline
source_session: 20260920T220019
author: jeffreyzhang
created: '2026-09-20'
n_supporting: 1
reviewers:
- jeffreyzhang
---

On 2024-07-04, BKG001's 23-hour flatline of 17.312 pm10 was judged real data, not a stuck sensor.

The expert rejected this single flatline flag as a false alarm (readings were real), but a single incident on one day is not enough to establish a general suppression rule, so this is recorded as an advisory sensor_note.
