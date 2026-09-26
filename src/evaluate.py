"""Evaluation harness: score cleaned panels against ground truth.

Produces the paper's headline results table by comparing several cleaning
methods against the clean signal:

  dirty     no cleaning (snapped to grid) -- the floor
  naive     a deliberately domain-blind pipeline: global z-score outlier
            removal + linear interpolation, no episode guard, no cross-sensor
            reasoning. This is the strawman an agent must beat.
  expert    the fixed expert pipeline over the tool library (src/pipeline.py)
  agent     the LLM agent's output (src/agent.py), if present

Two metric families:
  * overall repair quality: RMSE / MAE vs truth, plus coverage
  * episode preservation: RMSE restricted to genuine high-pollution periods --
    the cells a naive outlier filter destroys and a domain-aware method keeps.
    This is the quantitative form of the project's central argument.

Usage:
    python src/evaluate.py --data data
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from domain import POLLUTANTS

KEY = ["timestamp", "sensor_id", "variable"]


# --------------------------------------------------------------------------
# Cleaning methods for the baseline row(s)
# --------------------------------------------------------------------------


def snap_to_grid(dirty: pd.DataFrame) -> pd.DataFrame:
    """Minimal structural fix shared by every method: round to the hourly grid
    and collapse duplicate keys by median. No value cleaning."""
    df = dirty.copy()
    df["timestamp"] = df["timestamp"].dt.round("h")
    return df.groupby(KEY, as_index=False)["value"].median()


def naive_clean(dirty: pd.DataFrame) -> pd.DataFrame:
    """Domain-blind baseline: global per-series z-score removal + linear fill.

    Deliberately naive -- this is what a competent but domain-unaware pipeline
    (or a univariate agent) would do. It removes any point more than 3 SD from
    the series mean, which destroys real pollution episodes, and interpolates
    across every gap regardless of length. No cross-sensor logic.
    """
    df = snap_to_grid(dirty)
    out = []
    for (sensor, variable), block in df.groupby(["sensor_id", "variable"], sort=False):
        block = block.sort_values("timestamp").copy()
        v = block["value"].to_numpy(dtype=float)
        finite = v[np.isfinite(v)]
        if finite.size:
            mu, sd = np.nanmean(finite), np.nanstd(finite)
            if sd > 0:
                v[np.abs(v - mu) > 3 * sd] = np.nan  # global z-score cut
        block["value"] = pd.Series(v, index=block.index).interpolate(
            limit_direction="both"
        )
        out.append(block)
    return pd.concat(out, ignore_index=True)


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------


def score(cleaned: pd.DataFrame, truth: pd.DataFrame) -> dict:
    """RMSE/MAE/coverage of cleaned vs true values on the shared grid."""
    merged = truth.merge(cleaned[KEY + ["value"]], on=KEY, how="left",
                         suffixes=("_true", "_clean"))
    both = merged.dropna(subset=["value_true", "value_clean"])
    err = both["value_clean"].to_numpy() - both["value_true"].to_numpy()
    return {
        "rmse": round(float(np.sqrt(np.mean(err**2))), 3),
        "mae": round(float(np.mean(np.abs(err))), 3),
        "coverage": round(len(both) / len(truth), 4),
    }


def episode_error(cleaned: pd.DataFrame, truth: pd.DataFrame, q: float = 0.98) -> dict:
    """RMSE restricted to genuine high-pollution cells (real signal to preserve).

    Episode cells are defined per pollutant as true values above the qth
    quantile of that variable's clean distribution -- the real peaks. A method
    that deletes episodes as outliers shows large error here; a domain-aware
    method stays low. Returned per pollutant and pooled.
    """
    tp = truth[truth["variable"].isin(POLLUTANTS)]
    merged = tp.merge(cleaned[KEY + ["value"]], on=KEY, how="left",
                     suffixes=("_true", "_clean"))
    per_var = {}
    pooled_err = []
    for variable, block in merged.groupby("variable"):
        thresh = block["value_true"].quantile(q)
        peaks = block[block["value_true"] >= thresh].dropna(
            subset=["value_true", "value_clean"]
        )
        if peaks.empty:
            continue
        e = peaks["value_clean"].to_numpy() - peaks["value_true"].to_numpy()
        per_var[variable] = round(float(np.sqrt(np.mean(e**2))), 3)
        pooled_err.append(e)
    pooled = np.concatenate(pooled_err) if pooled_err else np.array([0.0])
    return {"episode_rmse_pooled": round(float(np.sqrt(np.mean(pooled**2))), 3),
            "by_pollutant": per_var}


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data")
    args = parser.parse_args()
    data = Path(args.data)

    truth = pd.read_csv(data / "clean.csv", parse_dates=["timestamp"], dtype={"sensor_id": str})
    dirty = pd.read_csv(data / "dirty.csv", parse_dates=["timestamp"], dtype={"sensor_id": str})

    methods: dict[str, pd.DataFrame] = {
        "dirty (no cleaning)": snap_to_grid(dirty),
        "naive (z-score + interp)": naive_clean(dirty),
    }
    if (data / "cleaned_pipeline.csv").exists():
        methods["expert pipeline"] = pd.read_csv(
            data / "cleaned_pipeline.csv", parse_dates=["timestamp"]
        )

    # Discover every agent run rather than hard-coding one filename. `agent.py`
    # tags its output with provider and model (cleaned_agent_<tag>.csv), so a
    # model ablation shows up here automatically -- one row per model. A fixed
    # filename would silently score a stale run from a different model, which is
    # the kind of error that produces a plausible but wrong results table.
    for path in sorted(data.glob("cleaned_agent*.csv")):
        tag = path.stem.replace("cleaned_agent", "").lstrip("_")
        label = f"LLM agent ({tag})" if tag else "LLM agent"
        methods[label] = pd.read_csv(path, parse_dates=["timestamp"], dtype={"sensor_id": str})

    # Human-in-the-loop runs, one row per reviewer type.
    for path in sorted(data.glob("cleaned_hitl*.csv")):
        tag = path.stem.replace("cleaned_hitl", "").lstrip("_")
        methods[f"HITL ({tag})" if tag else "HITL"] = pd.read_csv(
            path, parse_dates=["timestamp"]
        )

    rows = []
    for label, cleaned in methods.items():
        s = score(cleaned, truth)
        ep = episode_error(cleaned, truth)
        rows.append((label, s["rmse"], s["mae"], s["coverage"], ep["episode_rmse_pooled"]))

    width = max(26, max(len(r[0]) for r in rows) + 2)
    print(f"\n{'method':<{width}}{'RMSE':>9}{'MAE':>9}{'coverage':>10}{'episode RMSE':>14}")
    print("-" * (width + 42))
    for label, rmse, mae, cov, ep in rows:
        print(f"{label:<{width}}{rmse:>9}{mae:>9}{cov:>10}{ep:>14}")

    print("\nEpisode RMSE = error on genuine high-pollution peaks (top 2% of true")
    print("values). A domain-blind method that deletes episodes as outliers spikes")
    print("here; a domain-aware method stays low. This is the core contribution,")
    print("quantified.")
    if not any(k.startswith("LLM agent") for k in methods):
        print("\n(Run `python src/agent.py` with an API key to add an agent row.)")


if __name__ == "__main__":
    main()
