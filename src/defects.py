"""Defect injection with ground-truth logging.

Every function here corrupts the clean panel in a way that occurs in real
low-cost sensor networks, and records exactly what it did. The resulting
defect log is what makes the benchmark scoreable: for each corrupted cell we
retain the true value, so downstream evaluation can measure both *detection*
(did the agent flag this cell?) and *repair* (how close did it get to truth?).

Defect taxonomy implemented here:

  Value-level
    missing_random      isolated dropped readings (MCAR)
    missing_outage      contiguous multi-hour/day sensor offline blocks
    spike               transient physically-implausible excursions
    impossible_value    negative concentrations
    sentinel_code       logger error codes (-999, 9999) left in as numbers
    drift_linear        slow baseline drift between calibrations
    drift_step          abrupt offset after a recalibration event
    flatline            stuck sensor repeating one value
    noise_burst         degraded precision over a window
    unit_switch         a window reported in the wrong unit (degC -> degF)

  Row-level / temporal
    duplicate_row       exact and near-duplicate repeated records
    timestamp_jitter    irregular sampling (seconds-to-minutes offsets)
    out_of_order        records written out of chronological sequence
    dst_artifact        repeated / missing hour at daylight-saving boundaries
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from domain import POLLUTANTS, SENTINEL_CODES, VALID_RANGES, VARIABLES



@dataclass
class DefectConfig:
    """Rates and counts for each defect family.

    Defaults are tuned to be visibly messy but not degenerate: roughly 12-15%
    of cells end up affected, which is realistic for an uncurated low-cost
    sensor archive.
    """

    seed: int = 421

    # Value-level rates (fraction of all cells, unless noted)
    missing_random_rate: float = 0.025
    n_outages: int = 14              # per network, spread across sensors
    outage_min_hours: int = 6
    outage_max_hours: int = 96
    spike_rate: float = 0.004
    impossible_rate: float = 0.0015
    sentinel_rate: float = 0.002
    n_drift_linear: int = 5          # (sensor, variable) pairs that drift
    # Fraction of a series a linear drift covers. Drift is the widest defect
    # family by far, so its extent -- not just how many series drift -- governs
    # the overall corruption rate.
    drift_linear_span: tuple = (0.25, 0.60)
    n_drift_step: int = 4
    # Where a recalibration step falls. A step corrupts everything after it, so
    # a late change point yields a smaller affected span.
    drift_step_position: tuple = (0.20, 0.80)
    # Cap on how much of a series a step may corrupt; None means to the end.
    drift_step_max_span: float | None = None
    n_flatlines: int = 8
    flatline_min_hours: int = 4
    flatline_max_hours: int = 48
    n_noise_bursts: int = 5
    n_unit_switches: int = 2

    # Row-level
    duplicate_rate: float = 0.004
    jitter_rate: float = 0.06
    out_of_order_rate: float = 0.01
    inject_dst_artifacts: bool = True


def golden_config(seed: int = 421) -> DefectConfig:
    """A curated evaluation set: ~5% of cells carry a value-level anomaly.

    The default profile corrupts ~16% of cells, which is deliberately punishing
    and useful for stress-testing detectors. It is not, however, what a real
    monitoring archive looks like, and an unrealistically dirty panel flatters
    the cleaning step: when a sixth of the data is visibly broken, almost any
    method posts a large improvement.

    This profile targets ~5%, in the range reported for operational low-cost
    networks. Every one of the fourteen defect families is still present -- the
    point is a realistic *rate*, not a narrower taxonomy -- so the same
    detection and repair metrics apply and results remain comparable.

    Drift extents are reduced rather than drift being removed: drift is the
    widest family, and left at its default span two drifting sensors alone would
    exceed the whole anomaly budget.
    """
    return DefectConfig(
        seed=seed,
        missing_random_rate=0.0135,
        n_outages=8,
        outage_min_hours=6,
        outage_max_hours=48,
        spike_rate=0.0028,
        impossible_rate=0.0011,
        sentinel_rate=0.0015,
        n_drift_linear=3,
        drift_linear_span=(0.08, 0.18),
        n_drift_step=3,
        drift_step_position=(0.30, 0.70),
        drift_step_max_span=0.16,
        n_flatlines=7,
        flatline_min_hours=4,
        flatline_max_hours=24,
        n_noise_bursts=4,
        n_unit_switches=2,
        duplicate_rate=0.002,
        jitter_rate=0.02,
        out_of_order_rate=0.004,
    )


# Named corruption profiles. `default` is the heavy stress-test panel; `golden`
# is the realistic ~5% evaluation set.
PROFILES = {
    "default": DefectConfig,
    "golden": golden_config,
}

# Families that corrupt a *value* (as opposed to a row's timestamp or
# multiplicity). These are what the anomaly rate is measured against.
VALUE_LEVEL_TYPES = frozenset(
    {
        "missing_random",
        "missing_outage",
        "spike",
        "impossible_value",
        "sentinel_code",
        "drift_linear",
        "drift_step",
        "flatline",
        "noise_burst",
        "unit_switch",
    }
)


class DefectLogger:
    """Accumulates ground-truth records of every injected corruption."""

    def __init__(self) -> None:
        self._rows: list[dict] = []

    def log(
        self,
        *,
        timestamp,
        sensor_id: str,
        variable: str,
        defect_type: str,
        true_value: float | None,
        observed_value: float | None,
        detail: str = "",
    ) -> None:
        self._rows.append(
            {
                "timestamp": timestamp,
                "sensor_id": sensor_id,
                "variable": variable,
                "defect_type": defect_type,
                "true_value": true_value,
                "observed_value": observed_value,
                "detail": detail,
            }
        )

    def log_many(self, frame: pd.DataFrame, defect_type: str, detail: str = "") -> None:
        """Log a whole block at once from a frame carrying true/observed cols."""
        for row in frame.itertuples(index=False):
            self.log(
                timestamp=row.timestamp,
                sensor_id=row.sensor_id,
                variable=row.variable,
                defect_type=defect_type,
                true_value=getattr(row, "true_value"),
                observed_value=getattr(row, "observed_value"),
                detail=detail,
            )

    def to_frame(self) -> pd.DataFrame:
        if not self._rows:
            return pd.DataFrame(
                columns=[
                    "timestamp",
                    "sensor_id",
                    "variable",
                    "defect_type",
                    "true_value",
                    "observed_value",
                    "detail",
                ]
            )
        return pd.DataFrame(self._rows).sort_values(
            ["sensor_id", "variable", "timestamp"]
        ).reset_index(drop=True)


def _group_positions(df: pd.DataFrame) -> dict[tuple[str, str], np.ndarray]:
    """Map (sensor_id, variable) -> positional row indices, time-ordered."""
    groups: dict[tuple[str, str], np.ndarray] = {}
    for key, idx in df.groupby(["sensor_id", "variable"], sort=False).indices.items():
        groups[key] = np.sort(idx)
    return groups


TRUTH_COLUMN = "_true_value"


def _apply(
    df: pd.DataFrame,
    positions: np.ndarray,
    new_values: np.ndarray | float,
    logger: DefectLogger,
    defect_type: str,
    detail: str = "",
) -> None:
    """Overwrite values at `positions`, logging the pristine ground truth.

    Two invariants keep the benchmark scoreable:

      1. `true_value` is always read from the untouched clean panel
         (`TRUTH_COLUMN`), never from the running dirty state. Otherwise a
         defect stacked on an earlier one would record a corrupted value as
         "truth" and quietly poison the evaluation.
      2. Cells that are already missing are skipped, so each cell carries at
         most one value-level defect. A sensor that is offline produces no
         reading at all -- it cannot also emit a spike.
    """
    positions = np.asarray(positions)
    if len(positions) == 0:
        return

    observed = (
        np.full(len(positions), float(new_values))
        if np.isscalar(new_values)
        else np.asarray(new_values, dtype=float)
    )

    # Invariant 2: drop cells that a previous injector already emptied.
    already_missing = df["value"].to_numpy()[positions]
    keep = ~np.isnan(already_missing)
    positions, observed = positions[keep], observed[keep]
    if len(positions) == 0:
        return

    block = df.iloc[positions]
    true_values = block[TRUTH_COLUMN].to_numpy(copy=True)  # invariant 1

    df.iloc[positions, df.columns.get_loc("value")] = observed
    for ts, sid, var, tv, ov in zip(
        block["timestamp"], block["sensor_id"], block["variable"], true_values, observed
    ):
        logger.log(
            timestamp=ts,
            sensor_id=sid,
            variable=var,
            defect_type=defect_type,
            true_value=tv,
            observed_value=ov,
            detail=detail,
        )


# --------------------------------------------------------------------------
# Value-level defects
# --------------------------------------------------------------------------


def inject_missing_random(df, groups, cfg, rng, logger) -> None:
    n = len(df)
    k = int(n * cfg.missing_random_rate)
    positions = rng.choice(n, size=k, replace=False)
    _apply(df, positions, np.nan, logger, "missing_random", "isolated MCAR dropout")


def inject_outages(df, groups, cfg, rng, logger) -> None:
    """Whole-sensor offline blocks: every variable goes dark simultaneously."""
    keys = list(groups.keys())
    sensors = sorted({sid for sid, _ in keys})
    for _ in range(cfg.n_outages):
        sensor = rng.choice(sensors)
        duration = int(rng.integers(cfg.outage_min_hours, cfg.outage_max_hours))
        # All variables for this sensor share the same outage window.
        any_key = next(k for k in keys if k[0] == sensor)
        length = len(groups[any_key])
        if length <= duration:
            continue
        start = int(rng.integers(0, length - duration))
        for variable in VARIABLES:
            key = (sensor, variable)
            if key not in groups:
                continue
            positions = groups[key][start : start + duration]
            _apply(
                df,
                positions,
                np.nan,
                logger,
                "missing_outage",
                f"sensor offline {duration}h",
            )


def inject_spikes(df, groups, cfg, rng, logger) -> None:
    """Transient excursions far outside the local distribution."""
    for key, positions in groups.items():
        _, variable = key
        k = int(len(positions) * cfg.spike_rate)
        if k == 0:
            continue
        chosen = rng.choice(positions, size=k, replace=False)
        current = df.iloc[chosen]["value"].to_numpy()
        low, high = VALID_RANGES[variable]
        # Multiplicative blow-up, occasionally beyond the physical ceiling.
        factor = rng.uniform(4.0, 20.0, size=len(chosen))
        spiked = np.where(
            np.isnan(current), high * 0.9, np.abs(current) * factor + high * 0.05
        )
        _apply(df, chosen, spiked, logger, "spike", "transient sensor excursion")


def inject_impossible(df, groups, cfg, rng, logger) -> None:
    """Negative concentrations -- common in low-cost sensors near zero."""
    pollutant_keys = [k for k in groups if k[1] in POLLUTANTS]
    for key in pollutant_keys:
        positions = groups[key]
        k = int(len(positions) * cfg.impossible_rate)
        if k == 0:
            continue
        chosen = rng.choice(positions, size=k, replace=False)
        negatives = -np.abs(rng.normal(4.0, 3.0, size=len(chosen)))
        _apply(
            df, chosen, negatives, logger, "impossible_value", "negative concentration"
        )


def inject_sentinels(df, groups, cfg, rng, logger) -> None:
    """Logger error codes that were never converted to NaN."""
    for key, positions in groups.items():
        k = int(len(positions) * cfg.sentinel_rate)
        if k == 0:
            continue
        chosen = rng.choice(positions, size=k, replace=False)
        codes = rng.choice(SENTINEL_CODES, size=len(chosen))
        _apply(
            df, chosen, codes, logger, "sentinel_code", "unconverted logger error code"
        )


def inject_drift_linear(df, groups, cfg, rng, logger) -> None:
    """Slow multiplicative/additive baseline drift over weeks to months."""
    keys = [k for k in groups if k[1] in POLLUTANTS]
    chosen_keys = rng.choice(len(keys), size=min(cfg.n_drift_linear, len(keys)), replace=False)
    for ki in chosen_keys:
        key = keys[ki]
        positions = groups[key]
        length = len(positions)
        lo_f, hi_f = cfg.drift_linear_span
        span = int(rng.integers(max(2, int(length * lo_f)), max(3, int(length * hi_f))))
        start = int(rng.integers(0, max(1, length - span)))
        window = positions[start : start + span]
        current = df.iloc[window]["value"].to_numpy()
        magnitude = rng.uniform(0.35, 1.1) * np.nanmean(np.abs(current))
        ramp = np.linspace(0.0, magnitude, len(window)) * rng.choice([1.0, -1.0])
        _apply(
            df,
            window,
            current + ramp,
            logger,
            "drift_linear",
            f"baseline drift {magnitude:+.1f} over {len(window)}h",
        )


def inject_drift_step(df, groups, cfg, rng, logger) -> None:
    """Abrupt offset introduced by a recalibration or firmware change."""
    keys = [k for k in groups if k[1] in POLLUTANTS]
    chosen_keys = rng.choice(len(keys), size=min(cfg.n_drift_step, len(keys)), replace=False)
    for ki in chosen_keys:
        key = keys[ki]
        positions = groups[key]
        length = len(positions)
        lo_f, hi_f = cfg.drift_step_position
        change_point = int(rng.integers(int(length * lo_f), int(length * hi_f)))
        end = length
        if cfg.drift_step_max_span is not None:
            end = min(length, change_point + int(length * cfg.drift_step_max_span))
        window = positions[change_point:end]
        current = df.iloc[window]["value"].to_numpy()
        offset = rng.uniform(0.2, 0.6) * np.nanmean(np.abs(current)) * rng.choice([1.0, -1.0])
        _apply(
            df,
            window,
            current + offset,
            logger,
            "drift_step",
            f"recalibration step {offset:+.1f}",
        )


def inject_flatlines(df, groups, cfg, rng, logger) -> None:
    """Stuck sensor repeating its last reading -- looks valid, is not."""
    keys = list(groups.keys())
    for _ in range(cfg.n_flatlines):
        key = keys[rng.integers(0, len(keys))]
        positions = groups[key]
        duration = int(rng.integers(cfg.flatline_min_hours, cfg.flatline_max_hours))
        if len(positions) <= duration:
            continue
        start = int(rng.integers(0, len(positions) - duration))
        window = positions[start : start + duration]
        stuck_value = df.iloc[window[0]]["value"]
        if np.isnan(stuck_value):
            continue
        _apply(
            df,
            window,
            float(stuck_value),
            logger,
            "flatline",
            f"stuck at {stuck_value:.2f} for {duration}h",
        )


def inject_noise_bursts(df, groups, cfg, rng, logger) -> None:
    """A window where the sensor's precision degrades badly."""
    keys = list(groups.keys())
    for _ in range(cfg.n_noise_bursts):
        key = keys[rng.integers(0, len(keys))]
        positions = groups[key]
        duration = int(rng.integers(48, 24 * 10))
        if len(positions) <= duration:
            continue
        start = int(rng.integers(0, len(positions) - duration))
        window = positions[start : start + duration]
        current = df.iloc[window]["value"].to_numpy()
        # Precision loss inflates the instrument's own high-frequency noise,
        # not the signal's range: scale by the native hour-to-hour jitter
        # (robust, from first differences), not by the window's std -- the
        # latter includes the diurnal swing and produces physically impossible
        # values that range validation removes before any variance method
        # could see a burst.
        native = 1.4826 * np.nanmedian(np.abs(np.diff(current))) / np.sqrt(2.0)
        if not np.isfinite(native) or native <= 0:
            native = 0.05 * max(np.nanstd(current), 1e-6)
        sigma = native * rng.uniform(4.0, 8.0)
        _apply(
            df,
            window,
            current + rng.normal(0.0, sigma, size=len(window)),
            logger,
            "noise_burst",
            f"precision degraded {duration}h",
        )


def inject_unit_switch(df, groups, cfg, rng, logger) -> None:
    """A window logged in the wrong unit (celsius reported as fahrenheit)."""
    temp_keys = [k for k in groups if k[1] == "temperature"]
    if not temp_keys:
        return
    chosen = rng.choice(
        len(temp_keys), size=min(cfg.n_unit_switches, len(temp_keys)), replace=False
    )
    for ki in chosen:
        positions = groups[temp_keys[ki]]
        duration = int(rng.integers(24 * 7, 24 * 30))
        if len(positions) <= duration:
            continue
        start = int(rng.integers(0, len(positions) - duration))
        window = positions[start : start + duration]
        current = df.iloc[window]["value"].to_numpy()
        _apply(
            df,
            window,
            current * 9.0 / 5.0 + 32.0,
            logger,
            "unit_switch",
            "degC values logged as degF",
        )


# --------------------------------------------------------------------------
# Row-level / temporal defects
# --------------------------------------------------------------------------


def inject_row_defects(
    df: pd.DataFrame, cfg: DefectConfig, rng: np.random.Generator, logger: DefectLogger
) -> pd.DataFrame:
    """Duplicates, timestamp jitter, ordering and DST artifacts.

    These change the *shape* of the table rather than individual values, so
    they are applied last and logged with true_value == observed_value (the
    reading itself is fine; its timestamp or multiplicity is not).
    """
    df = df.copy()

    # --- Duplicates: exact repeats plus near-duplicates with jittered value ---
    k = int(len(df) * cfg.duplicate_rate)
    dup_positions = rng.choice(len(df), size=k, replace=False)
    duplicates = df.iloc[dup_positions].copy()
    # Half are exact copies, half differ slightly (the harder case).
    near = rng.random(len(duplicates)) < 0.5
    jitter = rng.normal(0.0, 0.02, size=len(duplicates)) * duplicates["value"].to_numpy()
    duplicates.loc[near, "value"] = (
        duplicates.loc[near, "value"].to_numpy() + jitter[near]
    )
    for row, is_near in zip(duplicates.itertuples(index=False), near):
        logger.log(
            timestamp=row.timestamp,
            sensor_id=row.sensor_id,
            variable=row.variable,
            defect_type="duplicate_row",
            true_value=row.value,
            observed_value=row.value,
            detail="near-duplicate" if is_near else "exact duplicate",
        )
    df = pd.concat([df, duplicates], ignore_index=True)

    # --- DST artifacts: repeated fall-back hour, missing spring-forward hour ---
    if cfg.inject_dst_artifacts:
        df = _inject_dst(df, logger)

    # --- Timestamp jitter: irregular sampling instead of clean hourly grid ---
    k = int(len(df) * cfg.jitter_rate)
    jitter_positions = rng.choice(len(df), size=k, replace=False)
    offsets = rng.integers(-900, 900, size=k)  # +/- 15 minutes, in seconds
    original = df.iloc[jitter_positions]["timestamp"].to_numpy()
    shifted = original + offsets.astype("timedelta64[s]")
    df.iloc[jitter_positions, df.columns.get_loc("timestamp")] = shifted
    for orig, new, sid, var in zip(
        original,
        shifted,
        df.iloc[jitter_positions]["sensor_id"],
        df.iloc[jitter_positions]["variable"],
    ):
        logger.log(
            timestamp=new,
            sensor_id=sid,
            variable=var,
            defect_type="timestamp_jitter",
            true_value=None,
            observed_value=None,
            detail=f"true grid time {pd.Timestamp(orig).isoformat()}",
        )

    # --- Out-of-order: shuffle a fraction of rows out of sequence ---
    df = df.sort_values(["sensor_id", "variable", "timestamp"]).reset_index(drop=True)
    k = int(len(df) * cfg.out_of_order_rate)
    swap_positions = rng.choice(len(df) - 1, size=k, replace=False)
    order = np.arange(len(df))
    for pos in swap_positions:
        shift = int(rng.integers(1, 12))
        target = min(len(df) - 1, pos + shift)
        order[pos], order[target] = order[target], order[pos]
    df = df.iloc[order].reset_index(drop=True)
    for row in df.iloc[swap_positions].itertuples(index=False):
        logger.log(
            timestamp=row.timestamp,
            sensor_id=row.sensor_id,
            variable=row.variable,
            defect_type="out_of_order",
            true_value=None,
            observed_value=None,
            detail="record written out of chronological sequence",
        )

    return df


def _inject_dst(df: pd.DataFrame, logger: DefectLogger) -> pd.DataFrame:
    """Duplicate the fall-back hour and delete the spring-forward hour.

    Naive local-time logging produces exactly this: on the spring transition
    02:00 never occurs, and on the autumn transition 01:00 occurs twice with
    different data. Timezone-unaware pipelines silently mis-align both.
    """
    spring_forward = pd.Timestamp("2024-03-10 02:00")
    fall_back = pd.Timestamp("2024-11-03 01:00")

    # Repeated hour: duplicate every record at the fall-back hour.
    repeated = df[df["timestamp"] == fall_back].copy()
    for row in repeated.itertuples(index=False):
        logger.log(
            timestamp=row.timestamp,
            sensor_id=row.sensor_id,
            variable=row.variable,
            defect_type="dst_artifact",
            true_value=row.value,
            observed_value=row.value,
            detail="ambiguous repeated hour at DST fall-back",
        )

    # Missing hour: drop every record at the spring-forward hour.
    dropped = df[df["timestamp"] == spring_forward]
    for row in dropped.itertuples(index=False):
        logger.log(
            timestamp=row.timestamp,
            sensor_id=row.sensor_id,
            variable=row.variable,
            defect_type="dst_artifact",
            true_value=row.value,
            observed_value=None,
            detail="nonexistent hour at DST spring-forward",
        )

    df = df[df["timestamp"] != spring_forward]
    return pd.concat([df, repeated], ignore_index=True)


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------

VALUE_INJECTORS = (
    inject_missing_random,
    inject_outages,
    inject_spikes,
    inject_impossible,
    inject_sentinels,
    inject_drift_linear,
    inject_drift_step,
    inject_flatlines,
    inject_noise_bursts,
    inject_unit_switch,
)


def inject_all(
    clean: pd.DataFrame, cfg: DefectConfig | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Corrupt the clean panel; return (dirty_frame, defect_log)."""
    cfg = cfg or DefectConfig()
    rng = np.random.default_rng(cfg.seed)
    logger = DefectLogger()

    dirty = clean.copy()
    # Carry the pristine values alongside so every injector can log real truth
    # even when defects stack. Dropped before the frame is returned.
    dirty[TRUTH_COLUMN] = clean["value"].to_numpy(copy=True)
    groups = _group_positions(dirty)

    for injector in VALUE_INJECTORS:
        injector(dirty, groups, cfg, rng, logger)

    dirty = inject_row_defects(dirty, cfg, rng, logger)
    dirty = dirty.drop(columns=[TRUTH_COLUMN])
    return dirty, logger.to_frame()
