"""Deterministic cleaning pipeline over the tool library.

This runs the tools in a fixed, sensible order. It serves two purposes:

  1. a smoke test that every tool executes and composes correctly, and
  2. the *expert-pipeline baseline* for the paper -- a strong hand-ordered
     pipeline that the agent must match or beat. (A separate, deliberately
     naive baseline lives in `eval/`.)

It reports simple before/after quality against the clean ground truth so we can
see the tools are actually helping, not just running.

Usage:
    python src/pipeline.py --data data
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tools import (
    CleaningSession,
    check_consistency,
    correct_drift,
    detect_flatlines,
    detect_noise_bursts,
    detect_outliers,
    impute_gaps,
    profile_data,
    standardize_timeline,
    validate_ranges,
    visualize,
)


def run_pipeline(session: CleaningSession) -> list[dict]:
    """Fixed expert ordering. Structure first, then values, then gaps."""
    steps = [
        profile_data(session),
        standardize_timeline(session, freq="h"),
        validate_ranges(session, drop_to_nan=True),
        detect_flatlines(session, min_run=6),
        detect_noise_bursts(session, ratio=3.0, min_run=24),
        detect_outliers(session, window=25, n_sigma=5.0),
        check_consistency(session),
        correct_drift(session, min_offset=2.0),
        impute_gaps(session, short_gap_max=6, long_gap_max=24 * 7),
    ]
    return steps


def score_against_truth(cleaned: pd.DataFrame, clean_path: str) -> dict:
    """RMSE/MAE of cleaned vs true values, on the regular hourly grid.

    Aligns on (timestamp, sensor, variable). Only cells where both truth and a
    cleaned value exist are scored; we also report coverage so a low error from
    simply dropping hard cells cannot masquerade as success.
    """
    truth = pd.read_csv(clean_path, parse_dates=["timestamp"], dtype={"sensor_id": str})
    key = ["timestamp", "sensor_id", "variable"]

    merged = truth.merge(
        cleaned[key + ["value"]], on=key, how="left", suffixes=("_true", "_clean")
    )
    both = merged.dropna(subset=["value_true", "value_clean"])
    err = both["value_clean"].to_numpy() - both["value_true"].to_numpy()

    per_var = {}
    for variable, block in both.groupby("variable"):
        e = block["value_clean"].to_numpy() - block["value_true"].to_numpy()
        per_var[variable] = {
            "rmse": round(float(np.sqrt(np.mean(e**2))), 3),
            "mae": round(float(np.mean(np.abs(e))), 3),
        }

    return {
        "n_truth_cells": int(len(truth)),
        "n_scored_cells": int(len(both)),
        "coverage": round(len(both) / len(truth), 4),
        "rmse_overall": round(float(np.sqrt(np.mean(err**2))), 3),
        "mae_overall": round(float(np.mean(np.abs(err))), 3),
        "per_variable": per_var,
    }


def baseline_dirty_score(dirty_path: str, clean_path: str) -> dict:
    """Quality of the raw dirty panel, snapped to grid, with no cleaning."""
    dirty = pd.read_csv(dirty_path, parse_dates=["timestamp"], dtype={"sensor_id": str})
    dirty["timestamp"] = dirty["timestamp"].dt.round("h")
    key = ["timestamp", "sensor_id", "variable"]
    dirty = dirty.groupby(key, as_index=False)["value"].median()
    return score_against_truth(dirty, clean_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default="data/cleaned_pipeline.csv")
    parser.add_argument("--no-figure", action="store_true")
    args = parser.parse_args()

    data = Path(args.data)
    session = CleaningSession.from_csv(str(data / "dirty.csv"))

    print("running expert pipeline ...\n")
    steps = run_pipeline(session)
    for step in steps:
        print(f"[{step['step']}] {step['tool']}")
        for k, v in step.items():
            if k in ("step", "tool"):
                continue
            print(f"      {k}: {v}")
        print()

    cleaned = session.clean_frame()
    cleaned.to_csv(args.out, index=False)

    print("=== quality vs ground truth ===")
    before = baseline_dirty_score(str(data / "dirty.csv"), str(data / "clean.csv"))
    after = score_against_truth(cleaned, str(data / "clean.csv"))
    print(f"  dirty (no cleaning):  RMSE {before['rmse_overall']:>8}   "
          f"MAE {before['mae_overall']:>8}   coverage {before['coverage']}")
    print(f"  after expert pipeline: RMSE {after['rmse_overall']:>8}   "
          f"MAE {after['mae_overall']:>8}   coverage {after['coverage']}")
    improvement = 100 * (1 - after["rmse_overall"] / before["rmse_overall"])
    print(f"  RMSE improvement: {improvement:.1f}%\n")

    print("  per-variable RMSE (dirty -> cleaned):")
    for var in before["per_variable"]:
        b = before["per_variable"][var]["rmse"]
        a = after["per_variable"][var]["rmse"]
        print(f"      {var:<12} {b:>8}  ->  {a:>8}")

    (data / "pipeline_report.json").write_text(
        json.dumps(
            {"history": session.history(), "before": before, "after": after},
            indent=2,
        )
    )

    if not args.no_figure:
        fig = visualize(session, "URB001", "pm25", out_dir="figures")
        print(f"\n  figure: {fig.get('path')}  actions: {fig.get('actions_shown')}")


if __name__ == "__main__":
    main()
