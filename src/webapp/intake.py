"""Turn an uploaded CSV into a dataset, and propose its training/validation split.

The file can be long (one reading per row) or wide (one column per measurement
or station), under whatever column names its author chose; the columns are
guessed and can be corrected. The split is chronological, never shuffled: a
validation set must come after what was learned from, as new data will.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import pandas as pd

ALIASES = {
    "timestamp": ("timestamp", "datetime", "date_time", "valuedatetime", "date", "time", "ts", "dt"),
    "site": ("sensor_id", "sensor", "site", "site_no", "site_code", "sitecode", "site_id", "station",
             "station_id", "gauge", "gage", "location"),
    "variable": ("variable", "variable_code", "variablecode", "parameter", "param", "analyte", "measurement", "var"),
    "value": ("value", "reading", "datavalue", "data_value", "result", "obs", "observation"),
    "label": ("label", "is_anomaly", "anomaly", "is_error", "qc_label"),
}
# Words that give a column's role away inside a longer name ("Station Name").
WORDS = {
    "timestamp": ("datetime", "timestamp", "date", "time"),
    "site": ("station", "site", "gauge", "gage", "sensor", "location"),
    "variable": ("parameter", "variable", "analyte"),
    "value": ("value", "result", "reading"),
}
ERROR_WORDS = {"anomaly", "error", "bad", "fault", "1", "1.0", "true", "yes"}
FINE_WORDS = {"clean", "normal", "good", "ok", "0", "0.0", "false", "no"}
COARSEST_MINUTES = 90        # the checks work on an hourly grid
MIN_READINGS = 48
FULL_YEAR_FROM = 8           # quarters of data before a whole year can be held out


def _key(name: str) -> str:
    return str(name).strip().lower().replace(" ", "_").replace("-", "_")


def clean_name(name: str) -> str:
    """Station and measurement names reach the page, so only plain characters pass."""
    return re.sub(r"[^\w .()%/-]", "_", str(name)).strip() or "unnamed"


def _read(path: Path, **kw) -> pd.DataFrame:
    with open(path, encoding="utf-8-sig", errors="replace") as f:
        sample = f.read(4096)
    try:
        sep = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        sep = ","
    return pd.read_csv(path, sep=sep, comment="#", encoding="utf-8-sig", encoding_errors="replace", **kw)


def _parse_times(col: pd.Series) -> pd.Series:
    """Naive timestamps; those with an offset are brought to UTC first."""
    times = pd.to_datetime(col, errors="coerce", utc=True)
    if times.isna().mean() > 0.1:            # the first row's format did not fit the rest
        times = pd.to_datetime(col, errors="coerce", utc=True, format="mixed")
    return times.dt.tz_convert(None)


def detect_columns(head: pd.DataFrame) -> dict:
    """Guess which column is which from names, then from contents."""
    by_key = {_key(c): c for c in head.columns}
    found = {role: next((by_key[a] for a in names if a in by_key), None) for role, names in ALIASES.items()}
    taken = {c for c in found.values() if c is not None}
    for role, words in WORDS.items():
        if found[role] is None:
            match = next((c for w in words for k, c in by_key.items() if c not in taken and w in k.split("_")), None)
            if match is not None:
                found[role] = match
                taken.add(match)
    if found["timestamp"] is None:
        for c in head.columns:
            if head[c].dtype == object and _parse_times(head[c]).notna().mean() > 0.9:
                found["timestamp"] = c
                break
    return {**found, "columns_are": "measurements"}


def _value_columns(frame: pd.DataFrame, mapping: dict) -> list:
    """In a wide file: the mostly numeric columns not playing another role."""
    roles = {mapping.get(r) for r in ("timestamp", "site", "label")}
    return [c for c in frame.columns if c not in roles
            and pd.to_numeric(frame[c], errors="coerce").notna().mean() >= 0.5]


def load_canonical(path: Path, mapping: dict, default_site: str = "Site") -> tuple[pd.DataFrame, pd.DataFrame | None, dict]:
    """The file as timestamp/sensor_id/variable/value rows, its answer key, and what was dropped."""
    if not mapping.get("timestamp"):
        raise ValueError("Choose which column holds the date and time.")
    raw = _read(path, dtype={c: str for c in (mapping.get("site"), mapping.get("variable")) if c})
    wanted = {"timestamp": mapping["timestamp"], "site": mapping.get("site"), "variable": mapping.get("variable"),
              "value": mapping.get("value"), "label": mapping.get("label")}
    missing = [c for c in wanted.values() if c and c not in raw.columns]
    if missing:
        raise ValueError(f"No column named {missing[0]!r} in this file.")

    if wanted["value"]:
        df = pd.DataFrame({"timestamp": raw[wanted["timestamp"]], "value": raw[wanted["value"]]})
        df["sensor_id"] = raw[wanted["site"]] if wanted["site"] else default_site
        df["variable"] = raw[wanted["variable"]] if wanted["variable"] else "value"
        df["_label"] = raw[wanted["label"]] if wanted["label"] else None
    else:                                    # wide: one column per measurement or station
        columns = _value_columns(raw, mapping)
        if not columns:
            raise ValueError("Found no column of numeric readings.")
        id_vars = [c for c in (wanted["timestamp"], wanted["site"]) if c]
        long = raw.melt(id_vars=id_vars, value_vars=columns, var_name="_col", value_name="value")
        as_stations = mapping.get("columns_are") == "stations"
        df = pd.DataFrame({"timestamp": long[wanted["timestamp"]], "value": long["value"]})
        df["sensor_id"] = long["_col"] if as_stations else (long[wanted["site"]] if wanted["site"] else default_site)
        df["variable"] = "value" if as_stations else long["_col"]
        df["_label"] = None

    n_rows = len(df)
    df["timestamp"] = _parse_times(df["timestamp"])
    n_bad_times = int(df["timestamp"].isna().sum())
    if n_rows and n_bad_times / n_rows > 0.1:
        raise ValueError(f"{n_bad_times:,} of {n_rows:,} rows have no readable date in column {wanted['timestamp']!r}.")
    df = df.dropna(subset=["timestamp"])
    text_present = df["value"].notna()
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    n_not_numeric = int((text_present & df["value"].isna()).sum())
    df["sensor_id"] = df["sensor_id"].fillna(default_site).map(clean_name)
    df["variable"] = df["variable"].fillna("value").map(clean_name)
    df = df.sort_values(["sensor_id", "variable", "timestamp"]).reset_index(drop=True)
    truth = _answer_key(df) if wanted["label"] else None
    return df.drop(columns="_label"), truth, {"n_rows": n_rows, "n_bad_times": n_bad_times,
                                              "n_not_numeric": n_not_numeric}


def _answer_key(df: pd.DataFrame) -> pd.DataFrame:
    """A label column as the hourly answer key the app scores against."""
    words = df["_label"].astype(str).str.strip().str.lower()
    rank = words.map(lambda w: 2 if w in ERROR_WORDS else 0 if w in FINE_WORDS else 1)
    hourly = df.assign(timestamp=df["timestamp"].dt.round("h"), _rank=rank)
    g = hourly.groupby(["timestamp", "sensor_id", "variable"], sort=False)
    key = g.agg(_rank=("_rank", "max"), raw=("value", "median")).reset_index()
    key["label"] = key["_rank"].map({0: "clean", 1: "mixed", 2: "anomaly"})
    key["action"] = key["label"].map({"clean": "kept", "mixed": "kept", "anomaly": "deleted"})
    key["code"] = float("nan")
    key["corrected"] = key["raw"].where(key["label"] != "anomaly")
    return key[["timestamp", "sensor_id", "variable", "label", "action", "code", "corrected", "raw"]]


def sampling_minutes(df: pd.DataFrame) -> float:
    """The typical gap between readings of one series."""
    gaps = df.dropna(subset=["value"]).groupby(["sensor_id", "variable"])["timestamp"].diff().dropna()
    return float(gaps.median().total_seconds() / 60) if len(gaps) else 0.0


def propose_split(df: pd.DataFrame) -> dict:
    """Which leading part to review, and which trailing part to hold out for validation.

    Whole calendar quarters from the end, so seasons stay whole. With two years
    or more the last year is held out: every season then appears on both sides,
    and rivers change more by season than by anything else. Shorter records
    give up about a quarter of their length, and say what that costs. A quarter
    with under half the usual readings does not count towards the holdout.
    """
    present = df.dropna(subset=["value"])
    if present.empty:
        return {"train_start": None, "train_end": None, "val_start": None, "share": 0, "n_quarters": 0,
                "reasons": [], "warnings": ["This file has no numeric readings."]}
    stamps = present["timestamp"]
    start = str(stamps.min().floor("D"))
    counts = stamps.dt.to_period("Q").value_counts().sort_index()
    counts = counts.reindex(pd.period_range(counts.index[0], counts.index[-1], freq="Q"), fill_value=0)
    typical = counts[counts > 0].median()
    whole = counts >= 0.5 * typical
    n = int(whole.sum())

    out = {"train_start": start, "train_end": None, "val_start": None, "share": 0.0,
           "n_quarters": len(counts), "reasons": [], "warnings": []}
    if n < 3:
        out["warnings"].append(f"Only {n} full quarter{'' if n == 1 else 's'} of readings: too short to hold "
                               "any back, so all of it goes to training and nothing validates it.")
        return out

    want = 4 if n >= FULL_YEAR_FROM else max(1, round(n / 4))
    cut, held = None, 0
    for q in counts.index[::-1]:
        held += int(whole[q])
        if held == want:
            cut = q
            break
    out["train_end"] = out["val_start"] = str(cut.start_time)
    out["share"] = round(float((stamps >= cut.start_time).mean()), 3)
    if want == 4:
        out["reasons"].append("The last 4 quarters are held out for validation: a full year of seasons, "
                              f"with {n - 4} quarters left for training.")
    else:
        out["reasons"].append(f"The record has {n} full quarters, so the last {want} are held out for validation.")
        out["warnings"].append("Less than two years of data: validation will not cover every season, "
                               "so its result may not hold for the seasons it misses.")

    series = list(zip(present["sensor_id"], present["variable"]))
    is_val = (stamps >= cut.start_time).to_numpy()
    in_val = {s for s, v in zip(series, is_val) if v}
    in_train = {s for s, v in zip(series, is_val) if not v}
    name = lambda pairs: ", ".join(f"{a} / {b}" for a, b in sorted(pairs)[:4]) + (" …" if len(pairs) > 4 else "")
    if in_val - in_train:
        out["warnings"].append(f"Only in the validation part, so never reviewed: {name(in_val - in_train)}.")
    if in_train - in_val:
        out["warnings"].append(f"Stops before the validation part, so never validated: {name(in_train - in_val)}.")
    return out


def inspect(path: Path, mapping: dict | None = None, default_site: str = "Site") -> dict:
    """What the file looks like, how it was read, and the split proposed for it."""
    try:
        head = _read(path, nrows=2000)
    except ValueError as exc:                # includes the parser's own errors
        return {"ok": False, "columns": [], "error": f"This does not read as a CSV file: {exc}"}
    mapping = {**detect_columns(head), **(mapping or {})}
    out = {"columns": [str(c) for c in head.columns], "mapping": mapping,
           "preview": head.head(5).astype(object).where(head.head(5).notna(), None).values.tolist(),
           "ok": False}
    try:
        df, truth, report = load_canonical(path, mapping, default_site)
    except ValueError as exc:
        return {**out, "error": str(exc)}
    minutes = sampling_minutes(df)
    n_present = int(df["value"].notna().sum())
    problems = []
    if n_present < MIN_READINGS:
        problems.append(f"Only {n_present} numeric readings; at least {MIN_READINGS} are needed.")
    if minutes > COARSEST_MINUTES:
        problems.append(f"Readings are about {minutes / 60:.0f} hours apart. The checks work on hourly "
                        "or finer data, so this file cannot be reviewed yet.")
    notes = []
    repeats = df.duplicated(["timestamp", "sensor_id", "variable"]).mean()
    if repeats > 0.05 and minutes == 0:
        notes.append(f"{repeats:.0%} of rows repeat the same time, station and measurement, and repeats are "
                     "merged into one reading. If this file holds several stations or measurements, "
                     "choose their columns above.")
    if 0 < minutes < 45:
        notes.append(f"Readings every {minutes:.0f} minutes will be combined into hourly medians.")
    if report["n_bad_times"]:
        notes.append(f"{report['n_bad_times']:,} rows without a readable date were dropped.")
    if report["n_not_numeric"]:
        notes.append(f"{report['n_not_numeric']:,} non-numeric readings count as missing.")
    return {**out, "ok": not problems, "error": " ".join(problems) or None, "notes": notes,
            "split": propose_split(df), "has_labels": truth is not None,
            "n_readings": n_present,
            "period": [str(df["timestamp"].min())[:10], str(df["timestamp"].max())[:10]],
            "stations": sorted(df["sensor_id"].unique().tolist())[:20],
            "n_stations": int(df["sensor_id"].nunique()),
            "measurements": sorted(df["variable"].unique().tolist())[:20],
            "n_measurements": int(df["variable"].nunique())}


def save_dataset(folder: Path, name: str, mapping: dict, split: dict) -> None:
    """Write the upload as a dataset the app runs on, beside the original file."""
    df, truth, _ = load_canonical(folder / "original.csv", mapping, default_site=name)
    df.to_csv(folder / "dirty.csv", index=False)
    if truth is not None:
        truth.to_csv(folder / "truth.csv", index=False)
    (folder / "metadata.json").write_text(json.dumps({
        "source": f"Uploaded file {name}",
        "river": name,
        "split": "upload",
        "domain": "generic",
        "ground_truth": truth is not None,
        "period": [str(df["timestamp"].min())[:10], str(df["timestamp"].max())[:10]],
        "review_split": split,
        "mapping": mapping,
    }, indent=2))
