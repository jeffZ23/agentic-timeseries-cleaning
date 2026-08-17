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
