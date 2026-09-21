---
id: sensor-note-advisory-detector-spike-sensor-id-bkg002-variable-pm25
kind: sensor_note
action: advisory
confidence: medium
scope:
  sensor_id: BKG002
  variable: pm25
  detector: spike
source_session: 20260920T222424
author: jeffreyzhang
created: '2026-09-20'
n_supporting: 1
reviewers:
- jeffreyzhang
detector_params:
  n_sigma: 8
---

BKG002 is a known noisy unit whose recurring pm25 spike flags were rejected as false alarms rather than real pollution.

Expert rejected the pm25 spikes citing 'known noisy unit,' but this appeared only once this session for this scope and BKG002's no2/pm10 spikes were separately confirmed, so the verdict is not uniformly directional enough to auto-suppress; recorded as advisory pending further sessions.
