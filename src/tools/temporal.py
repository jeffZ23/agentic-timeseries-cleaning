"""standardize_timeline -- fix the shape of the table before cleaning values.

Handles the row/temporal defect families: timestamp jitter, out-of-order
records, duplicate rows, and DST artifacts. Everything here is deterministic
and must run before value-level tools, because outlier/drift/imputation logic
all assume a regular, deduplicated, sorted grid.

Method: snap each timestamp to the nearest grid point at the target frequency,
collapse the resulting duplicate keys with a robust aggregate (median), then
reindex every series onto the complete grid so gaps become explicit NaNs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tools.session import CleaningSession, timed


@timed
def standardize_timeline(session: CleaningSession, freq: str = "h") -> dict:
    """Snap to a regular grid, deduplicate, sort, and expose gaps as NaN.

    Args:
        freq: target sampling frequency (pandas offset alias, e.g. 'h').

    The order of operations matters: snapping first turns jittered timestamps
    and the DST fall-back double-hour into exact-key duplicates, which the
    aggregation step then resolves in one pass. Reindexing onto the full grid
    makes every missing hour (including the DST spring-forward gap and sensor
    outages) an explicit NaN row, which is what the imputation tool expects.
    """
    df = session.frame.copy()
    n_before = len(df)

    # 1. Snap timestamps to the grid. Records off-grid by more than half a step
    #    are the jittered/DST ones; rounding repairs them.
    snapped = df["timestamp"].dt.round(freq)
    n_snapped = int((snapped != df["timestamp"]).sum())
    df["timestamp"] = snapped

    # 2. Collapse duplicate (timestamp, sensor, variable) keys with the median,
    #    which is robust to a near-duplicate carrying a jittered value.
    key = ["timestamp", "sensor_id", "variable"]
    dup_keys = int(df.duplicated(subset=key).sum())
    meta = (
        df.drop(columns=["value"])
        .drop_duplicates(subset=key)
        .set_index(key)
    )
    values = df.groupby(key, sort=False)["value"].median()
    df = values.to_frame().join(meta).reset_index()

    # 3. Reindex each series onto the complete grid so gaps are explicit.
    full_index = pd.date_range(df["timestamp"].min(), df["timestamp"].max(), freq=freq)
    rebuilt = []
    added_rows = 0
    static_cols = [c for c in df.columns if c not in {"timestamp", "value"}]
    for (sensor, variable), block in df.groupby(["sensor_id", "variable"], sort=False):
        block = block.set_index("timestamp").sort_index()
        reindexed = block.reindex(full_index)
        added_rows += int(reindexed["value"].isna().sum() - block["value"].isna().sum())
        # Restore the static identity columns dropped by reindex.
        reindexed["sensor_id"] = sensor
        reindexed["variable"] = variable
        for col in static_cols:
            if col in ("sensor_id", "variable"):
                continue
            reindexed[col] = block[col].iloc[0] if len(block) else np.nan
        reindexed = reindexed.reset_index(names="timestamp")
        rebuilt.append(reindexed)

    session.frame = (
        pd.concat(rebuilt, ignore_index=True)
        .sort_values(["sensor_id", "variable", "timestamp"])
        .reset_index(drop=True)
    )

    return {
        "freq": freq,
        "rows_before": n_before,
        "rows_after": int(len(session.frame)),
        "timestamps_snapped": n_snapped,
        "duplicate_keys_collapsed": dup_keys,
        "gap_rows_materialized": int(added_rows),
        "grid_length": int(len(full_index)),
    }
