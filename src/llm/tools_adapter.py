"""Expose the 8 cleaning tools as provider-neutral `ToolSpec`s.

This is the single source of truth for the tool schemas the model sees. Each
spec closes over a `CleaningSession`; calling `.run(**kwargs)` invokes the
deterministic tool (which auto-logs to the session's provenance trace) and
returns its summary dict. Providers serialize that dict however they need.

Keeping the schemas here (rather than deriving them per-provider) means every
model sees exactly the same tool contract, which is what makes cross-model
comparison a fair ablation.
"""

from __future__ import annotations

import tools as T
from llm.base import ToolSpec
from tools.session import CleaningSession

# Reusable schema fragments.
_BOOL_DROP = {
    "type": "boolean",
    "description": "Replace offending values with NaN for later imputation.",
    "default": True,
}


def build_tool_specs(session: CleaningSession) -> list[ToolSpec]:
    """Build the tool specs bound to one cleaning session."""

    return [
        ToolSpec(
            name="profile_data",
            description=(
                "Profile the panel: per-series statistics, missingness, and "
                "network-level structural problems (duplicate keys, off-grid "
                "timestamps, out-of-order rows). Call this first. Purely "
                "diagnostic; changes nothing."
            ),
            parameters={"type": "object", "properties": {}, "required": []},
            run=lambda: T.profile_data(session),
        ),
        ToolSpec(
            name="standardize_timeline",
            description=(
                "Fix table shape before value cleaning: snap timestamps to a "
                "regular grid, collapse duplicate rows by median, sort, and "
                "reindex so gaps become explicit NaNs. Handles jitter, "
                "out-of-order records, duplicates, and DST artifacts."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "freq": {
                        "type": "string",
                        "description": "Target sampling frequency as a pandas offset alias (e.g. 'h').",
                        "default": "h",
                    }
                },
                "required": [],
            },
            run=lambda freq="h": T.standardize_timeline(session, freq=freq),
        ),
        ToolSpec(
            name="validate_ranges",
            description=(
                "Flag and (optionally) NaN out sentinel error codes (-999, 9999) "
                "and physically impossible values (negative concentrations, "
                "out-of-range readings), using per-variable physical priors. "
                "Cheap and high-precision; run early."
            ),
            parameters={
                "type": "object",
                "properties": {"drop_to_nan": _BOOL_DROP},
                "required": [],
            },
            run=lambda drop_to_nan=True: T.validate_ranges(
                session, drop_to_nan=drop_to_nan
            ),
        ),
        ToolSpec(
            name="detect_flatlines",
            description=(
                "Flag runs where a sensor repeats an identical value -- a stuck "
                "sensor. The values are individually plausible; only the exact "
                "repetition reveals the fault."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "min_run": {
                        "type": "integer",
                        "description": "Minimum consecutive identical samples to call a flatline.",
                        "default": 6,
                    },
                    "drop_to_nan": _BOOL_DROP,
                },
                "required": [],
            },
            run=lambda min_run=6, drop_to_nan=True: T.detect_flatlines(
                session, min_run=min_run, drop_to_nan=drop_to_nan
            ),
        ),
        ToolSpec(
            name="detect_noise_bursts",
            description=(
                "Flag sustained spans where one sensor's hour-to-hour scatter is "
                "several times its own normal noise floor -- degraded precision. "
                "Each reading is in range and near the local median, so no "
                "threshold sees it; only the variance does. Spans where the whole "
                "network gets noisier together (weather) are spared. Default "
                "repair smooths the span rather than deleting it, because the "
                "signal is still there under the noise. Run BEFORE "
                "detect_outliers, otherwise the spike filter shreds the burst "
                "into hundreds of point removals."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "ratio": {
                        "type": "number",
                        "description": "Local robust sigma / series noise floor needed to count as a burst.",
                        "default": 3.0,
                    },
                    "min_run": {
                        "type": "integer",
                        "description": "Minimum consecutive hours above ratio.",
                        "default": 24,
                    },
                    "repair": {
                        "type": "string",
                        "enum": ["smooth", "nan", "flag"],
                        "description": "smooth = rolling median over the burst; nan = remove for imputation; flag = mark only.",
                        "default": "smooth",
                    },
                },
                "required": [],
            },
            run=lambda ratio=3.0, min_run=24, repair="smooth": T.detect_noise_bursts(
                session, ratio=ratio, min_run=min_run, repair=repair
            ),
        ),
        ToolSpec(
            name="detect_outliers",
            description=(
                "Flag transient spikes with a robust Hampel filter, while "
                "PRESERVING genuine multi-day pollution episodes via an episode "
                "guard: a sustained run of high values corroborated by other "
                "sensors in the network is kept, not removed."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "window": {
                        "type": "integer",
                        "description": "Rolling window (samples) for the robust median/MAD baseline.",
                        "default": 25,
                    },
                    "n_sigma": {
                        "type": "number",
                        "description": "Robust z threshold for a candidate outlier.",
                        "default": 5.0,
                    },
                    "episode_min_run": {
                        "type": "integer",
                        "description": "Run length above which a candidate may be a real event.",
                        "default": 3,
                    },
                    "episode_corroboration": {
                        "type": "number",
                        "description": "Fraction of other sensors that must also be elevated for a run to be spared.",
                        "default": 0.5,
                    },
                    "drop_to_nan": _BOOL_DROP,
                },
                "required": [],
            },
            run=lambda window=25, n_sigma=5.0, episode_min_run=3, episode_corroboration=0.5, drop_to_nan=True: T.detect_outliers(
                session,
                window=window,
                n_sigma=n_sigma,
                episode_min_run=episode_min_run,
                episode_corroboration=episode_corroboration,
                drop_to_nan=drop_to_nan,
            ),
        ),
        ToolSpec(
            name="check_consistency",
            description=(
                "Flag hours where two variables on the SAME instrument violate a "
                "physical identity -- currently PM2.5 <= PM10 (fine particles are "
                "a subset of total particles). Neither reading is out of range or "
                "unusual on its own; the fault is only visible across channels. "
                "The channel that disagrees more with the other sensors at that "
                "hour is blamed and removed; the other is left alone. Run after "
                "the single-series detectors so isolated spikes are not "
                "double-counted."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "rel_tol": {
                        "type": "number",
                        "description": "Relative slack on the inequality (instrument noise).",
                        "default": 0.05,
                    },
                    "abs_tol": {
                        "type": "number",
                        "description": "Absolute slack in the variable's units.",
                        "default": 1.0,
                    },
                    "min_run": {
                        "type": "integer",
                        "description": "Consecutive violating hours required; 1 catches everything.",
                        "default": 1,
                    },
                    "drop_to_nan": _BOOL_DROP,
                },
                "required": [],
            },
            run=lambda rel_tol=0.05, abs_tol=1.0, min_run=1, drop_to_nan=True: T.check_consistency(
                session, rel_tol=rel_tol, abs_tol=abs_tol, min_run=min_run, drop_to_nan=drop_to_nan
            ),
        ),
        ToolSpec(
            name="correct_drift",
            description=(
                "Detect and remove per-sensor calibration drift (slow baseline "
                "drift, abrupt recalibration steps, unit switches) by comparing "
                "each sensor to a robust reference built from its network peers. "
                "Conservative by design -- only corrects drift it is confident about."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "min_offset": {
                        "type": "number",
                        "description": "Minimum absolute correction (in the variable's units) worth applying.",
                        "default": 2.0,
                    }
                },
                "required": [],
            },
            run=lambda min_offset=2.0: T.correct_drift(session, min_offset=min_offset),
        ),
        ToolSpec(
            name="impute_gaps",
            description=(
                "Fill missing values with a gap-length-aware strategy: short gaps "
                "by time interpolation, longer gaps by diurnal climatology, very "
                "long gaps left as NaN."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "short_gap_max": {
                        "type": "integer",
                        "description": "Gaps up to this many samples are interpolated.",
                        "default": 6,
                    },
                    "long_gap_max": {
                        "type": "integer",
                        "description": "Gaps up to this many samples use climatology; longer are left missing.",
                        "default": 168,
                    },
                },
                "required": [],
            },
            run=lambda short_gap_max=6, long_gap_max=168: T.impute_gaps(
                session, short_gap_max=short_gap_max, long_gap_max=long_gap_max
            ),
        ),
        ToolSpec(
            name="visualize",
            description=(
                "Render a before/after plot of one series, annotating what each "
                "cleaning step did. Returns the saved figure path and per-flag counts."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "sensor_id": {
                        "type": "string",
                        "description": "Which sensor (e.g. 'URB001').",
                    },
                    "variable": {
                        "type": "string",
                        "description": "Which variable (e.g. 'pm25').",
                    },
                },
                "required": ["sensor_id", "variable"],
            },
            run=lambda sensor_id, variable: T.visualize(
                session, sensor_id=sensor_id, variable=variable
            ),
        ),
    ]
