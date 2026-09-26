"""Download real river-gauge data from USGS and normalise it.

Pulls instantaneous values from the USGS National Water Information System for
a network of gauges on one river, resamples to an hourly grid, and writes the
project's long format so every existing tool runs on it unchanged.

This is real operational data from a government monitoring agency, which is the
point: it arrives with the defects the project exists to handle -- sentinel
values of -999999, multi-day station outages, ice-affected readings, sensor
fouling -- none of them injected by us.

There is no ground truth for real data, so it cannot be scored. Use it to
demonstrate the workflow and to calibrate the synthetic hydrology generator,
which does carry ground truth.

Usage:
    python src/hydro_fetch.py --out data_hydro --start 2024-01-01 --end 2024-12-31
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from domains.hydrology import ILLINOIS_RIVER_NETWORK, USGS_PARAMETERS

IV_ENDPOINT = "https://waterservices.usgs.gov/nwis/iv/"
# USGS asks for a descriptive agent so they can contact heavy users.
USER_AGENT = "agentic-timeseries-cleaning/0.1 (research; contact via GitHub jeffZ23)"


def _site_type(river_km: float) -> str:
    """Position on the channel -- the hydrological analogue of site class."""
    if river_km <= 40:
        return "upstream"
    if river_km <= 200:
        return "middle"
    return "downstream"


def _fetch_json(url: str, retries: int = 3, pause: float = 2.0) -> dict | None:
    """GET with retries. Public APIs fail transiently; one blip is not an error."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                return json.loads(resp.read().decode())
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            if attempt == retries - 1:
                print(f"    failed after {retries} attempts: {exc}")
                return None
            time.sleep(pause * (attempt + 1))
    return None


def fetch_site(
    site_no: str, start: str, end: str, parameters: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One gauge, one period. Returns (values_long, qualifiers_long).

    A year of 15-minute data is fetched in quarterly chunks: the service times
    out on long multi-parameter spans, and a partial year is worse than a slow
    one.
    """
    frames: list[pd.DataFrame] = []
    qual_frames: list[pd.DataFrame] = []
    periods = pd.date_range(start, end, freq="QS").union(
        pd.DatetimeIndex([pd.Timestamp(start), pd.Timestamp(end)])
    )
    bounds = list(zip(periods[:-1], periods[1:]))

    for lo, hi in bounds:
        url = (
            f"{IV_ENDPOINT}?format=json&sites={site_no}"
            f"&startDT={lo:%Y-%m-%d}&endDT={hi:%Y-%m-%d}"
            f"&parameterCd={','.join(parameters)}"
        )
        payload = _fetch_json(url)
        if not payload:
            continue
        for series in payload.get("value", {}).get("timeSeries", []):
            code = series["variable"]["variableCode"][0]["value"]
            name = USGS_PARAMETERS.get(code)
            if name is None:
                continue
            no_data = float(series["variable"]["noDataValue"])
            records = series["values"][0]["value"]
            if not records:
                continue
            block = pd.DataFrame(records)
            block["timestamp"] = pd.to_datetime(
                block["dateTime"], format="ISO8601", utc=True
            ).dt.tz_convert("America/Chicago").dt.tz_localize(None)
            block["value"] = pd.to_numeric(block["value"], errors="coerce")
            # Leave the sentinel in place deliberately: detecting it is the
            # cleaning system's job, not the loader's.
            block["variable"] = name
            frames.append(block[["timestamp", "variable", "value"]])

            quals = block[["timestamp", "variable"]].copy()
            quals["qualifiers"] = [
                ",".join(q) if isinstance(q, list) else "" for q in block["qualifiers"]
            ]
            qual_frames.append(quals)
        time.sleep(0.5)  # be polite to a public service

    if not frames:
        return pd.DataFrame(), pd.DataFrame()
    return (
        pd.concat(frames, ignore_index=True),
        pd.concat(qual_frames, ignore_index=True),
    )


def to_hourly(long_df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Resample each variable to a complete hourly grid.

    Gaps become explicit NaN rows rather than absent rows, so a station outage
    is visible to the cleaning tools instead of silently shortening the series.
    Sentinel values are excluded from the mean -- averaging -999999 with real
    readings would smear one bad sample across an hour and destroy the evidence
    that a sentinel was ever there.
    """
    grid = pd.date_range(start, f"{end} 23:00", freq="h")
    out = []
    for variable, block in long_df.groupby("variable"):
        s = block.set_index("timestamp")["value"].sort_index()
        real = s.where(s > -9999)  # keep sentinels out of the average
        hourly = real.resample("h").mean().reindex(grid)
        # If every sample in an hour was a sentinel, preserve one so the
        # detector still sees it.
        sentinel_hours = s.where(s <= -9999).resample("h").first().reindex(grid)
        hourly = hourly.where(hourly.notna(), sentinel_hours)
        out.append(pd.DataFrame({"timestamp": grid, "variable": variable, "value": hourly.to_numpy()}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data_hydro")
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2024-12-31")
    parser.add_argument(
        "--parameters",
        default="00010,00095,00300,63680,00065,00060",
        help="USGS parameter codes",
    )
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    parameters = args.parameters.split(",")

    all_values, all_quals, site_meta = [], [], []
    for site in ILLINOIS_RIVER_NETWORK:
        print(f"fetching {site['site_no']}  {site['name']} ...")
        raw, quals = fetch_site(site["site_no"], args.start, args.end, parameters)
        if raw.empty:
            print("    no data returned")
            continue
        hourly = to_hourly(raw, args.start, args.end)
        hourly["sensor_id"] = site["site_no"]
        hourly["site_type"] = _site_type(site["river_km"])
        all_values.append(hourly)

        quals["sensor_id"] = site["site_no"]
        all_quals.append(quals)

        present = sorted(hourly["variable"].unique())
        coverage = 1.0 - hourly["value"].isna().mean()
        site_meta.append({**site, "site_type": _site_type(site["river_km"]),
                          "variables": present, "coverage": round(float(coverage), 4)})
        print(f"    {len(present)} variables, {len(hourly):,} hourly rows, "
              f"{coverage:.1%} non-missing")

    if not all_values:
        raise SystemExit("no data fetched -- check network access to USGS")

    panel = pd.concat(all_values, ignore_index=True)
    panel = panel[["timestamp", "sensor_id", "site_type", "variable", "value"]]
    panel = panel.sort_values(["sensor_id", "variable", "timestamp"]).reset_index(drop=True)
    panel.to_csv(out_dir / "dirty.csv", index=False)
    pd.concat(all_quals, ignore_index=True).to_csv(out_dir / "usgs_qualifiers.csv", index=False)

    meta = {
        "source": "USGS NWIS instantaneous values",
        "endpoint": IV_ENDPOINT,
        "river": "Illinois River mainstem",
        "period": [args.start, args.end],
        "n_rows": int(len(panel)),
        "n_sensors": int(panel["sensor_id"].nunique()),
        "variables": sorted(panel["variable"].unique()),
        "sites": site_meta,
        "ground_truth": False,
        "note": "Real observations; no injected defects and no defect log. "
                "Use for demonstration and for calibrating the synthetic "
                "hydrology generator, not for scored evaluation.",
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2, default=str))

    print(f"\nwrote {len(panel):,} rows to {out_dir/'dirty.csv'}")
    print(f"missing overall: {panel['value'].isna().mean():.1%}")


if __name__ == "__main__":
    main()
