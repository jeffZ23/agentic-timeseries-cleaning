# Tests

`src/verify.py` covers the **data generator** (15 assertions on signal physics
and defect coverage) and is the suite that exists today.

This directory is for the missing half: **unit tests of the 8 cleaning tools**.
The tools implement their statistics directly on numpy/pandas (Hampel filter,
MAD scaling, CUSUM change-point, diurnal climatology) rather than calling
scipy/statsmodels, so their correctness is not inherited from a tested library.

End-to-end runs currently show only that the tools execute and produce plausible
aggregate counts — not that any individual decision is right.

Tests to write, in priority order:

1. `test_outliers.py` — a fixture with exactly one transient spike and one
   genuine multi-day episode corroborated across sensors: assert the spike is
   flagged and the episode is spared. This is the project's headline claim and
   is currently unverified.
2. `test_drift.py` — a known step offset and a known linear ramp against stable
   peers: assert both are detected and the correction lands within tolerance.
   Add a case where several sensors drift together (contaminated reference).
3. `test_temporal.py` — jittered, duplicated, out-of-order and DST-affected rows:
   assert the output is a complete regular grid with the right row count.
4. `test_validation.py` — sentinel codes and out-of-range values become NaN;
   in-range values are untouched.
5. `test_imputation.py` — short gaps interpolate, long gaps use climatology,
   very long gaps stay NaN.
6. `test_session.py` — flags accumulate, originals are preserved, provenance
   records every call.

Build fixtures where the correct answer is known by construction, so a failure
means a real bug rather than a threshold disagreement.

Run with: `pytest tests/`
