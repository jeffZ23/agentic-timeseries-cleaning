"""Build the synthetic air-quality benchmark.

Writes four artifacts to the output directory:

    clean.csv       defect-free ground truth (never shown to the agent)
    dirty.csv       the corrupted panel -- this is the agent's input
    defect_log.csv  one row per injected corruption, with the true value
    metadata.json   run configuration, variable units, valid ranges, summary

Usage:
    python src/generate.py                      # defaults: 6 sensors, 1 year hourly
    python src/generate.py --out data --seed 7
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from defects import PROFILES, VALUE_LEVEL_TYPES, inject_all
from domain import UNITS, VALID_RANGES, VARIABLES
from signals import SignalConfig, generate_clean


def summarize(clean: pd.DataFrame, dirty: pd.DataFrame, log: pd.DataFrame) -> dict:
    """Headline numbers for the paper's dataset description table."""
    by_type = log["defect_type"].value_counts().to_dict()
    n_missing = int(dirty["value"].isna().sum())
    return {
        "n_rows_clean": int(len(clean)),
        "n_rows_dirty": int(len(dirty)),
        "n_sensors": int(dirty["sensor_id"].nunique()),
        "n_variables": int(dirty["variable"].nunique()),
        "time_range": [
            str(dirty["timestamp"].min()),
            str(dirty["timestamp"].max()),
        ],
        "n_defects_logged": int(len(log)),
        "defects_by_type": {k: int(v) for k, v in by_type.items()},
        "n_missing_cells_in_dirty": n_missing,
        "anomaly_rate_pct": round(
            100.0
            * len(
                log[log["defect_type"].isin(VALUE_LEVEL_TYPES)]
                .drop_duplicates(subset=["timestamp", "sensor_id", "variable"])
            )
            / len(clean),
            3,
        ),
        "pct_missing": round(100.0 * n_missing / len(dirty), 3),
        "pct_rows_affected": round(100.0 * len(log) / len(dirty), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data", help="output directory")
    parser.add_argument("--seed", type=int, default=20240719, help="signal seed")
    parser.add_argument("--defect-seed", type=int, default=421, help="defect seed")
    parser.add_argument(
        "--profile",
        default="default",
        choices=sorted(PROFILES),
        help="corruption profile: 'default' (~16%% of cells) or 'golden' (~5%%)",
    )
    parser.add_argument("--start", default="2024-01-01 00:00")
    parser.add_argument("--end", default="2024-12-31 23:00")
    parser.add_argument(
        "--wide",
        action="store_true",
        help="also emit a wide (one column per variable) copy of dirty.csv",
    )
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    signal_cfg = SignalConfig(start=args.start, end=args.end, seed=args.seed)
    defect_cfg = PROFILES[args.profile](seed=args.defect_seed)

    print("generating clean signal ...")
    clean = generate_clean(signal_cfg)

    print("injecting defects ...")
    dirty, log = inject_all(clean, defect_cfg)

    print("writing artifacts ...")
    clean.to_csv(out_dir / "clean.csv", index=False)
    dirty.to_csv(out_dir / "dirty.csv", index=False)
    log.to_csv(out_dir / "defect_log.csv", index=False)

    if args.wide:
        wide = dirty.pivot_table(
            index=["timestamp", "sensor_id"],
            columns="variable",
            values="value",
            aggfunc="first",
        ).reset_index()
        wide.to_csv(out_dir / "dirty_wide.csv", index=False)

    summary = summarize(clean, dirty, log)
    metadata = {
        "signal_config": {
            "start": signal_cfg.start,
            "end": signal_cfg.end,
            "freq": signal_cfg.freq,
            "seed": signal_cfg.seed,
            "sensors": [
                {
                    "sensor_id": s.sensor_id,
                    "site_type": s.site_type,
                    "pollution_scale": s.pollution_scale,
                    "latitude": s.latitude,
                    "longitude": s.longitude,
                }
                for s in signal_cfg.network
            ],
        },
        "profile": args.profile,
        "defect_config": vars(defect_cfg),
        "variables": VARIABLES,
        "units": UNITS,
        "valid_ranges": {k: list(v) for k, v in VALID_RANGES.items()},
        "summary": summary,
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))

    print("\n=== dataset summary ===")
    for key, value in summary.items():
        if isinstance(value, dict):
            print(f"{key}:")
            for k, v in sorted(value.items(), key=lambda kv: -kv[1]):
                print(f"    {k:<20} {v:>8,}")
        else:
            print(f"{key:<28} {value}")
    print(f"\nwrote artifacts to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
