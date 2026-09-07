---
id: impossible-value-flags-on-temperature-that-recur
kind: rule
action: advisory
confidence: medium
scope:
  detector: impossible
  variable: temperature
  min_points: 20
source_session: 20260907T135125
author: oracle(acc=1)
created: '2026-09-07'
n_supporting: 1
---

Impossible-value flags on temperature that recur across the year without recorded raw values are typically valid measurements when checked against station records, not logger errors.

The expert rejected all four temperature 'impossible' flags (SUB002, URB001, URB002, BKG001), each with the same reasoning that station-record review showed valid data. Four consistent, unambiguous rejections support a durable pattern; kept as advisory rather than suppress because 'impossible' bound violations warrant a human/station-record check rather than blind auto-dismissal.
