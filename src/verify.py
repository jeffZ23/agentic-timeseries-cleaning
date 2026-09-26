"""Sanity checks on the generated benchmark.

Confirms the clean signal is physically plausible and that every defect family
actually landed in the dirty panel. Run this after `generate.py`; it prints a
pass/fail table and writes diagnostic figures to `figures/`.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA = Path("data")
FIGURES = Path("figures")


def _set_paths(data_dir: str, fig_dir: str) -> None:
    """Point the checks at a different dataset (e.g. the golden set)."""
    global DATA, FIGURES
    DATA, FIGURES = Path(data_dir), Path(fig_dir)


def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    clean = pd.read_csv(DATA / "clean.csv", parse_dates=["timestamp"], dtype={"sensor_id": str})
    dirty = pd.read_csv(DATA / "dirty.csv", parse_dates=["timestamp"], dtype={"sensor_id": str})
    log = pd.read_csv(DATA / "defect_log.csv", parse_dates=["timestamp"], dtype={"sensor_id": str})
    return clean, dirty, log


def check(label: str, condition: bool, detail: str = "") -> bool:
    mark = "PASS" if condition else "FAIL"
    print(f"  [{mark}] {label}" + (f"  ({detail})" if detail else ""))
    return condition


def physical_checks(clean: pd.DataFrame) -> None:
    print("\nPhysical plausibility of the clean signal:")
    wide = clean.pivot_table(
        index=["timestamp", "sensor_id"], columns="variable", values="value"
    ).reset_index()

    # PM2.5 is a subset of PM10, so PM10 must dominate everywhere.
    ratio = (wide["pm10"] >= wide["pm25"]).mean()
    check("pm10 >= pm25 everywhere", ratio > 0.999, f"{ratio:.4%} of rows")

    # NO2 titrates O3, so they should be negatively correlated.
    corr = wide["no2"].corr(wide["o3"])
    check("no2 vs o3 anticorrelated", corr < -0.2, f"r = {corr:.3f}")

    # Temperature and humidity anticorrelated.
    corr_th = wide["temperature"].corr(wide["humidity"])
    check("temperature vs humidity anticorrelated", corr_th < -0.3, f"r = {corr_th:.3f}")

    # Diurnal structure: O3 should peak in the afternoon.
    o3_by_hour = wide.groupby(wide["timestamp"].dt.hour)["o3"].mean()
    peak_hour = int(o3_by_hour.idxmax())
    check("o3 peaks in afternoon", 12 <= peak_hour <= 18, f"peak at {peak_hour}:00")

    # NO2 should show rush-hour structure (morning peak before 10am).
    no2_by_hour = wide.groupby(wide["timestamp"].dt.hour)["no2"].mean()
    morning = int(no2_by_hour.loc[5:11].idxmax())
    check("no2 morning rush-hour peak", 6 <= morning <= 10, f"peak at {morning}:00")

    # Seasonality: PM2.5 higher in winter than summer.
    month = wide["timestamp"].dt.month
    winter = wide.loc[month.isin([12, 1, 2]), "pm25"].mean()
    summer = wide.loc[month.isin([6, 7, 8]), "pm25"].mean()
    check("pm25 winter > summer", winter > summer, f"{winter:.1f} vs {summer:.1f} ug/m3")

    # Urban sites dirtier than background sites.
    urban = clean[(clean["site_type"] == "urban") & (clean["variable"] == "pm25")]["value"].mean()
    background = clean[(clean["site_type"] == "background") & (clean["variable"] == "pm25")]["value"].mean()
    check("urban > background pm25", urban > background, f"{urban:.1f} vs {background:.1f}")

    # Magnitudes should be in a believable range for an urban network.
    mean_pm25 = clean[clean["variable"] == "pm25"]["value"].mean()
    check("pm25 mean in realistic range", 5 < mean_pm25 < 35, f"{mean_pm25:.1f} ug/m3")


def defect_checks(dirty: pd.DataFrame, log: pd.DataFrame) -> None:
    print("\nDefect injection coverage:")
    expected = {
        "missing_random", "missing_outage", "spike", "impossible_value",
        "sentinel_code", "drift_linear", "drift_step", "flatline",
        "noise_burst", "unit_switch", "duplicate_row", "timestamp_jitter",
        "out_of_order", "dst_artifact",
    }
    present = set(log["defect_type"].unique())
    check("all 14 defect families present", expected <= present,
          f"missing: {sorted(expected - present) or 'none'}")

    # Defects must be observable in the dirty panel, not just logged.
    check("negative values present", (dirty["value"] < 0).any(),
          f"{int((dirty['value'] < 0).sum())} cells")
    check("sentinel codes present", dirty["value"].isin([-999, 9999, -9999]).any(),
          f"{int(dirty['value'].isin([-999, 9999, -9999]).sum())} cells")
    check("NaNs present", dirty["value"].isna().any(),
          f"{int(dirty['value'].isna().sum())} cells")

    dupes = dirty.duplicated(subset=["timestamp", "sensor_id", "variable"]).sum()
    check("duplicate keys present", dupes > 0, f"{dupes} duplicated keys")

    off_grid = (dirty["timestamp"].dt.minute != 0).sum()
    check("off-grid timestamps present", off_grid > 0, f"{off_grid} rows")

    # Ground truth must be recoverable: every logged value defect keeps truth.
    value_defects = log[log["defect_type"].isin(
        ["spike", "impossible_value", "sentinel_code", "flatline", "unit_switch"]
    )]
    check("value defects retain ground truth",
          value_defects["true_value"].notna().all(),
          f"{len(value_defects)} rows checked")


def figures(clean: pd.DataFrame, dirty: pd.DataFrame, log: pd.DataFrame) -> None:
    FIGURES.mkdir(exist_ok=True)

    # Figure 1: a clean week, all variables, one sensor.
    sensor = "URB001"
    week = clean[
        (clean["sensor_id"] == sensor)
        & (clean["timestamp"] >= "2024-07-08")
        & (clean["timestamp"] < "2024-07-15")
    ]
    fig, axes = plt.subplots(6, 1, figsize=(11, 12), sharex=True)
    for ax, variable in zip(axes, ["pm25", "pm10", "no2", "o3", "temperature", "humidity"]):
        sub = week[week["variable"] == variable]
        ax.plot(sub["timestamp"], sub["value"], lw=1.2)
        ax.set_ylabel(variable)
        ax.grid(alpha=0.3)
    axes[0].set_title(f"Clean signal, one July week at {sensor} (diurnal structure)")
    fig.tight_layout()
    fig.savefig(FIGURES / "01_clean_week.png", dpi=130)
    plt.close(fig)

    # Figure 2: full-year PM2.5, clean vs dirty, showing injected damage.
    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True, sharey=True)
    c = clean[(clean["sensor_id"] == sensor) & (clean["variable"] == "pm25")]
    d = dirty[(dirty["sensor_id"] == sensor) & (dirty["variable"] == "pm25")].sort_values("timestamp")
    axes[0].plot(c["timestamp"], c["value"], lw=0.4, color="tab:green")
    axes[0].set_title(f"{sensor} pm25 -- clean ground truth")
    axes[1].plot(d["timestamp"], d["value"], lw=0.4, color="tab:red")
    axes[1].set_title(f"{sensor} pm25 -- dirty (what the agent sees)")
    for ax in axes:
        ax.set_ylim(-30, 150)
        ax.grid(alpha=0.3)
        ax.set_ylabel("ug/m3")
    fig.tight_layout()
    fig.savefig(FIGURES / "02_clean_vs_dirty.png", dpi=130)
    plt.close(fig)

    # Figure 3: defect type counts.
    counts = log["defect_type"].value_counts().sort_values()
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(counts.index, counts.to_numpy(), color="tab:blue")
    ax.set_xscale("log")
    ax.set_xlabel("cells affected (log scale)")
    ax.set_title("Injected defects by family")
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    fig.savefig(FIGURES / "03_defect_counts.png", dpi=130)
    plt.close(fig)

    # Figure 4: data availability heatmap (sensor x day) exposing outages.
    pm = dirty[dirty["variable"] == "pm25"].copy()
    pm["day"] = pm["timestamp"].dt.floor("D")
    avail = pm.groupby(["sensor_id", "day"])["value"].apply(lambda s: s.notna().mean())
    grid = avail.unstack(level=0)
    fig, ax = plt.subplots(figsize=(13, 4))
    im = ax.imshow(grid.T.to_numpy(), aspect="auto", cmap="RdYlGn", vmin=0, vmax=1,
                   interpolation="nearest")
    ax.set_yticks(range(len(grid.columns)))
    ax.set_yticklabels(grid.columns)
    ax.set_title("pm25 daily data availability (red = outage)")
    ax.set_xlabel("day of year")
    fig.colorbar(im, ax=ax, label="fraction present")
    fig.tight_layout()
    fig.savefig(FIGURES / "04_availability.png", dpi=130)
    plt.close(fig)

    print(f"\nwrote 4 figures to {FIGURES.resolve()}")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data")
    parser.add_argument("--figures", default="figures")
    args = parser.parse_args()
    _set_paths(args.data, args.figures)

    clean, dirty, log = load()
    physical_checks(clean)
    defect_checks(dirty, log)
    figures(clean, dirty, log)


if __name__ == "__main__":
    main()
