"""Turn the Logan River files into the project's format, plus the answer key.

Readings are every 15 minutes; the tools work on an hourly grid, so each hour
becomes the median of its readings. Logger error codes are left out of the
median and kept only when an hour has nothing else, so the range check still
sees them.

The answer key follows pyhydroqc (Jones et al. 2022), the published baseline on
this data: a reading is anomalous when the technician attached a qualifier
code to it. Each hour is scored as

  anomaly     at least half of its readings carry a code
  clean       none do
  mixed       some do -- left out of scoring, because the hourly median may or
              may not show the fault
  unlabeled   the technician never produced corrected values for it (most of
              2020) -- left out of scoring

The key also keeps what the technician did with the hour (deleted: corrected
value -9999; replaced: a different value; kept: unchanged), their corrected
value, and the most common qualifier code, which is what the simulated
analyst's reasons are built from.

Splits are by time and by site, never at random: neighbouring readings are
near-copies, so a random split would leak answers into the test set.

  learn       2014-2017, five main-stem sites  -- the system iterates on this
  validation  2018, the same sites             -- progress is checked on this
  test        2019, the same sites, and every year of Blacksmith Fork, a site
              the system never sees while learning -- used once, at the end

Usage:
    python src/lro_load.py --src data_lro --out data_lro_hourly
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = {
    "temp": "water_temp",
    "cond": "spec_conductance",
    "ph": "ph",
    "do": "dissolved_oxygen",
    "turb": "turbidity",
    "stage": "stage",
}
SENTINELS = (-9999.0, 7999.0, -7999.0)
DELETED = -9999.0

HELD_OUT_SITE = "BlackSmithFork"
SPLITS = {
    "learn": {"years": range(2014, 2018), "exclude_site": HELD_OUT_SITE},
    "validation": {"years": [2018], "exclude_site": HELD_OUT_SITE},
    "test_later_year": {"years": [2019], "exclude_site": HELD_OUT_SITE},
    "test_new_site": {"years": range(2014, 2020), "only_site": HELD_OUT_SITE},
}


def _files(src: Path) -> list[tuple[str, int, Path]]:
    out = []
    for path in sorted(src.glob("*.csv")):
        m = re.fullmatch(r"([A-Za-z]+)(\d{4})\.csv", path.name)
        if m:
            out.append((m.group(1), int(m.group(2)), path))
    return out


def load_site_year(path: Path, site: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One file -> (hourly readings, hourly answer key), both in long format."""
    raw = pd.read_csv(path, low_memory=False)
    ts = pd.to_datetime(raw["datetime"])
    hour = ts.dt.floor("h")

    values, keys = [], []
    for short, name in COLUMNS.items():
        if short not in raw.columns:
            continue
        v = pd.to_numeric(raw[short], errors="coerce")
        cor = pd.to_numeric(raw.get(f"{short}_cor"), errors="coerce")
        qual = raw.get(f"{short}_qual")
        coded = qual.notna() if qual is not None else pd.Series(False, index=raw.index)

        frame = pd.DataFrame({
            "hour": hour,
            "raw": v,
            "real": v.where(~v.isin(SENTINELS)),
            "sentinel": v.where(v.isin(SENTINELS)),
            "has_raw": v.notna(),
            "coded": coded & v.notna(),
            "code": qual.where(coded) if qual is not None else np.nan,
            "cor": cor.where(cor != DELETED),
            "deleted": (cor == DELETED) & v.notna(),
            "replaced": v.notna() & cor.notna() & (cor != DELETED)
                        & ~np.isclose(v, cor, atol=1e-6),
            "processed": cor.notna(),
        })
        g = frame.groupby("hour")
        value = g["real"].median().where(g["real"].count() > 0, g["sentinel"].first())
        n = g["has_raw"].sum()
        n_coded = g["coded"].sum()
        processed = g["processed"].sum() > 0

        label = pd.Series("clean", index=n.index)
        label[n_coded > 0] = "mixed"
        label[n_coded >= np.ceil(n / 2.0)] = "anomaly"
        label[(n == 0) | (n_coded == 0) & ~processed] = "unlabeled"
        label[~processed] = "unlabeled"

        n_del, n_rep = g["deleted"].sum(), g["replaced"].sum()
        action = pd.Series("kept", index=n.index)
        action[n_rep > 0] = "replaced"
        action[n_del >= np.ceil(n / 2.0)] = "deleted"

        code = g["code"].agg(lambda s: s.mode().iloc[0] if s.notna().any() else np.nan)

        values.append(pd.DataFrame({
            "timestamp": value.index, "sensor_id": site, "variable": name,
            "value": value.to_numpy(),
        }))
        keys.append(pd.DataFrame({
            "timestamp": n.index, "sensor_id": site, "variable": name,
            "label": label.to_numpy(), "action": action.to_numpy(),
            "code": code.to_numpy(), "corrected": g["cor"].median().to_numpy(),
            "raw": value.to_numpy(), "n_readings": n.to_numpy(), "n_coded": n_coded.to_numpy(),
        }))
    return pd.concat(values, ignore_index=True), pd.concat(keys, ignore_index=True)


def build_split(src: Path, name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    spec = SPLITS[name]
    vals, keys = [], []
    for site, year, path in _files(src):
        if year not in spec["years"]:
            continue
        if spec.get("exclude_site") == site or spec.get("only_site", site) != site:
            continue
        v, k = load_site_year(path, site)
        vals.append(v)
        keys.append(k)
    readings = pd.concat(vals, ignore_index=True)
    key = pd.concat(keys, ignore_index=True)
    # Put every series on one complete hourly grid, so outages are explicit.
    grid = pd.date_range(readings["timestamp"].min(), readings["timestamp"].max(), freq="h")
    series = readings[["sensor_id", "variable"]].drop_duplicates()
    full = series.merge(pd.DataFrame({"timestamp": grid}), how="cross")
    readings = full.merge(readings, on=["timestamp", "sensor_id", "variable"], how="left")
    readings = readings.sort_values(["sensor_id", "variable", "timestamp"]).reset_index(drop=True)
    return readings[["timestamp", "sensor_id", "variable", "value"]], key


def write_metadata(d: Path, name: str, readings: pd.DataFrame) -> None:
    """What the interface's overview needs: which stations, in river order."""
    import json

    from domains.lro import LRO_SITES

    present = set(readings["sensor_id"].unique())
    meta = {
        "source": "Logan River Observatory (Utah State University), via HydroShare",
        "river": "Logan River, Utah",
        "split": name,
        "period": [str(readings["timestamp"].min())[:10], str(readings["timestamp"].max())[:10]],
        "sites": [
            {"site_no": s["site"], "name": s["name"], "site_type": s["position"], "order": i}
            for i, s in enumerate(LRO_SITES) if s["site"] in present
        ],
        "ground_truth": True,
        "note": "Answer key in truth.csv: the technician's qualifier codes and corrected values.",
    }
    (d / "metadata.json").write_text(json.dumps(meta, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", default="data_lro")
    parser.add_argument("--out", default="data_lro_hourly")
    args = parser.parse_args()
    src, out = Path(args.src), Path(args.out)

    for name in SPLITS:
        readings, key = build_split(src, name)
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        readings.to_csv(d / "dirty.csv", index=False)
        key.to_csv(d / "truth.csv", index=False)
        write_metadata(d, name, readings)
        scored = key[key["label"].isin(["anomaly", "clean"])]
        print(f"{name:<16} {len(readings):>9,} hourly readings | "
              f"{readings['sensor_id'].nunique()} sites | "
              f"anomalous hours {(scored['label'] == 'anomaly').mean():.2%} of {len(scored):,} scored | "
              f"{readings['timestamp'].min():%Y-%m-%d} -> {readings['timestamp'].max():%Y-%m-%d}")


if __name__ == "__main__":
    main()
