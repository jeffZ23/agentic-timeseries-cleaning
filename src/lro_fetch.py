"""Download Logan River Observatory sensor data with technician corrections.

The one public dataset found that records, for every reading, both what the
sensor reported and what a technician did about it. Each file holds one site
and one year; for each variable there are three columns:

    <var>        the raw value the sensor reported
    <var>_cor    the value after technician quality control (corrected or removed)
    <var>_qual   the technician's label for that reading

That pairing is the ground truth for this project's goal: automating the
deletions and corrections an agency technician makes by hand.

Source: Jones, A. S., Jones, T. L., Horsburgh, J. S. (2022). Supporting data
and tools for "Toward automating post processing of aquatic sensor data".
HydroShare, doi:10.4211/hs.a6ea89ae20354e39b3c9f1228997e27a (CC BY 4.0).

Usage:
    python src/lro_fetch.py --out data_lro
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import time
import urllib.request
from pathlib import Path

RESOURCE = "a6ea89ae20354e39b3c9f1228997e27a"
LISTING = f"https://www.hydroshare.org/hsapi/resource/{RESOURCE}/files/"
FOLDER = "LRO_data/"
USER_AGENT = "agentic-timeseries-cleaning/0.1 (research; contact via GitHub jeffZ23)"

CITATION = (
    "Jones, A. S., Jones, T. L., Horsburgh, J. S. (2022). Supporting data and tools "
    "for 'Toward automating post processing of aquatic sensor data'. HydroShare. "
    "https://doi.org/10.4211/hs.a6ea89ae20354e39b3c9f1228997e27a"
)


def _get(url: str, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError("unreachable")


def list_files() -> list[dict]:
    """Every file in the resource, following the listing's pagination."""
    files, url = [], LISTING
    while url:
        page = json.loads(_get(url))
        files.extend(page["results"])
        url = page.get("next")
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data_lro")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    wanted = [f for f in list_files() if f"/contents/{FOLDER}" in f["url"]]
    print(f"{len(wanted)} files, {sum(f['size'] for f in wanted) / 1e6:.1f} MB")

    for f in sorted(wanted, key=lambda f: f["url"]):
        name = f["url"].split(f"/contents/{FOLDER}", 1)[1]
        target = out / name
        # Skip files already downloaded intact, so an interrupted run resumes.
        if target.exists() and hashlib.md5(target.read_bytes()).hexdigest() == f["checksum"]:
            continue
        body = _get(f["url"].replace("http://", "https://", 1))
        if hashlib.md5(body).hexdigest() != f["checksum"]:
            raise SystemExit(f"checksum mismatch for {name}; not saved")
        target.write_bytes(body)
        print(f"  {name}  {len(body) / 1e6:.1f} MB")
        time.sleep(0.3)  # be polite to a public service

    meta = {
        "source": "Logan River Observatory, via HydroShare",
        "doi": "10.4211/hs.a6ea89ae20354e39b3c9f1228997e27a",
        "license": "CC BY 4.0",
        "citation": CITATION,
        "fetched_at": _dt.datetime.now().isoformat(timespec="seconds"),
        "files": sorted(p.name for p in out.glob("*.csv")),
        "columns": {
            "<var>": "raw sensor value",
            "<var>_cor": "value after technician quality control",
            "<var>_qual": "technician label",
        },
        "ground_truth": True,
    }
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {out}/metadata.json")


if __name__ == "__main__":
    main()
