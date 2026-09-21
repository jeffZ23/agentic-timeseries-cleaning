"""Cross-variable physical consistency on one instrument.

A reading can be in range, smooth in time, and in step with the neighbours
and still be wrong: PM2.5 is a *subset* of PM10 by definition, so a monitor
reporting more fine particles than total particles is reporting a fault in
one of its two channels. No single-series method can see this -- the context
is another variable on the same instrument at the same hour.

Which channel is at fault is decided the way `correct_drift` decides: by
asking the network. The channel whose reading is further from what the other
sensors report at that hour (in robust-z units of its own residual) is the one
flagged; the other is left alone.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from domain import CONSISTENCY_RULES
from tools.outliers import _MAD_TO_SIGMA, _runs
from tools.session import CleaningSession, timed


def _network_deviation(df: pd.DataFrame, variable: str) -> pd.Series:
    """|value - median of other sensors| / robust sigma, indexed like df."""
    sub = df[df["variable"] == variable]
    wide = sub.pivot_table(index="timestamp", columns="sensor_id", values="value")
    n = wide.notna().sum(axis=1)
    # Leave-one-out median: (sum - self)/... is not a median, so recompute per
    # column against the others. Small sensor counts make this cheap.
    dev = pd.DataFrame(index=wide.index, columns=wide.columns, dtype=float)
    for col in wide.columns:
        others = wide.drop(columns=col).median(axis=1)
        dev[col] = (wide[col] - others).where(n >= 3)
    z = pd.DataFrame(index=wide.index, columns=wide.columns, dtype=float)
    for col in wide.columns:
        d = dev[col]
        mad = np.nanmedian(np.abs(d - np.nanmedian(d)))
        sigma = _MAD_TO_SIGMA * mad if mad > 0 else np.nan
        z[col] = d.abs() / sigma
    long = z.stack(future_stack=True).rename("z").reset_index()
    return sub.merge(long, on=["timestamp", "sensor_id"], how="left").set_index(sub.index)["z"]


@timed
def check_consistency(
    session: CleaningSession,
    rel_tol: float = 0.05,
    abs_tol: float = 1.0,
    min_run: int = 1,
    drop_to_nan: bool = True,
) -> dict:
    """Flag hours where two variables on one sensor violate a physical relation.

    Rules come from `domain.CONSISTENCY_RULES`, e.g. pm25 <= pm10. A violation
    needs `lower > upper * (1 + rel_tol) + abs_tol`, so instrument noise
    around equality is not a fault.

    Args:
        rel_tol, abs_tol: slack on the inequality.
        min_run: consecutive violating hours required. 1 catches everything;
            raise it to ignore isolated inversions already handled as spikes.
        drop_to_nan: remove the culprit channel's reading for imputation.
    """
    df = session.frame
    session.preserve_original()
    flag = session.ensure_flag("inconsistent")
    values = df["value"].to_numpy(dtype=float)

    n_viol = n_flagged = 0
    per_rule: dict[str, dict] = {}
    culprit_counts: dict[str, int] = {}

    for lower, upper in CONSISTENCY_RULES:
        rule = f"{lower} <= {upper}"
        zl = _network_deviation(df, lower)
        zu = _network_deviation(df, upper)
        n_rule = 0
        for sensor in df["sensor_id"].unique():
            lo = df[(df["sensor_id"] == sensor) & (df["variable"] == lower)]
            up = df[(df["sensor_id"] == sensor) & (df["variable"] == upper)]
            if lo.empty or up.empty:
                continue
            pair = lo[["timestamp", "value"]].merge(
                up[["timestamp", "value"]], on="timestamp", suffixes=("_lo", "_up")
            )
            pair["idx_lo"] = lo.reset_index().set_index("timestamp").loc[pair["timestamp"], "index"].to_numpy()
            pair["idx_up"] = up.reset_index().set_index("timestamp").loc[pair["timestamp"], "index"].to_numpy()
            bad = (pair["value_lo"] > pair["value_up"] * (1 + rel_tol) + abs_tol).to_numpy()
            bad &= np.isfinite(pair["value_lo"].to_numpy()) & np.isfinite(pair["value_up"].to_numpy())
            for start, end in _runs(bad):
                if end - start < min_run:
                    continue
                n_rule += end - start
                rows = pair.iloc[start:end]
                # Blame the channel that disagrees more with the network.
                z_lo = np.nanmedian(zl.loc[rows["idx_lo"]].to_numpy(dtype=float))
                z_up = np.nanmedian(zu.loc[rows["idx_up"]].to_numpy(dtype=float))
                if np.isnan(z_lo) and np.isnan(z_up):
                    culprit_idx, culprit = rows["idx_lo"].to_numpy(), lower
                elif np.nan_to_num(z_up, nan=-1) > np.nan_to_num(z_lo, nan=-1):
                    culprit_idx, culprit = rows["idx_up"].to_numpy(), upper
                else:
                    culprit_idx, culprit = rows["idx_lo"].to_numpy(), lower
                df.loc[culprit_idx, flag] = True
                culprit_counts[culprit] = culprit_counts.get(culprit, 0) + len(culprit_idx)
                n_flagged += len(culprit_idx)
                if drop_to_nan:
                    values[df.index.get_indexer(culprit_idx)] = np.nan
        per_rule[rule] = {"violating_hours": n_rule}
        n_viol += n_rule

    if drop_to_nan:
        df["value"] = values

    return {
        "rules": list(per_rule),
        "violating_hours": n_viol,
        "inconsistent_points": n_flagged,
        "blamed_channel": culprit_counts,
        "converted_to_nan": bool(drop_to_nan),
    }
