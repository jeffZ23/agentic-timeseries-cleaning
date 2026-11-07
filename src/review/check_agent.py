"""Designing extra checks from the faults the built-in checks miss.

A loop between a model and a test harness, one measurement at a time:

  1. show     the faults the built-in checks never flagged (from the technician
              record of the learning years), summarised as evidence, next to
              normal readings
  2. propose  Claude proposes checks from the menu (tools/learned_checks.py)
  3. test     each proposal is run on the learning years: faults it newly
              catches, false alarms it raises, how much it flags
  4. revise   the results go back to Claude, with what is still missed

The same harness runs a plain search over the menu -- the baseline that shows
whether the model adds anything beyond trying every setting.

A check passes if, on the learning years, at least half of the readings it
newly flags are real faults, it newly catches at least 20 fault hours, and it
flags at most 1% of that measurement's readings. Passing checks are combined
greedily: each is kept only if it still adds catches and the combination stays
at least half right.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

import domain
from review.distill import _extract_json
from review.loop import scan
from tools.learned_checks import (
    CHECK_TYPES,
    FEATURES,
    _unit,
    _value_bounds,
    apply_check,
    describe,
    reading_features,
    validate_check,
)
from tools.session import CleaningSession

KEY = ["timestamp", "sensor_id", "variable"]
MIN_PRECISION, MIN_CATCHES, MAX_FLAG_RATE, MIN_ADDED = 0.5, 20, 0.01, 10


# --------------------------------------------------------------------------
# The test bench: one dataset, one measurement
# --------------------------------------------------------------------------

@dataclass
class Bench:
    variable: str
    frame: pd.DataFrame       # this measurement's readings, sorted by station and hour
    feats: pd.DataFrame
    fault: np.ndarray         # the technician marked it
    normal: np.ndarray        # the technician left it alone
    flagged: np.ndarray       # a built-in check already flags it
    action: np.ndarray        # deleted / replaced / kept
    code: np.ndarray
    boundary: np.ndarray      # first row of each station's series

    @property
    def scored(self) -> np.ndarray:
        return self.fault | self.normal


def build_benches(readings: pd.DataFrame, truth: pd.DataFrame) -> dict[str, Bench]:
    """Run the built-in checks once, then cut the result by measurement."""
    session = CleaningSession(frame=readings.copy())
    points = scan(session)["points"]
    frame = session.frame.sort_values(["variable", "sensor_id", "timestamp"]).reset_index(drop=True)
    flagged_keys = pd.DataFrame(
        [(pd.Timestamp(p.timestamp), p.sensor_id, p.variable) for p in points], columns=KEY
    ).drop_duplicates()
    flagged = frame[KEY].merge(flagged_keys.assign(f=1), on=KEY, how="left")["f"].fillna(0).to_numpy().astype(bool)
    t = frame[KEY].merge(truth, on=KEY, how="left")
    feats = reading_features(frame)
    benches = {}
    for variable in frame["variable"].unique():
        m = (frame["variable"] == variable).to_numpy()
        f = frame[m].reset_index(drop=True)
        sensors = f["sensor_id"].to_numpy()
        benches[variable] = Bench(
            variable=variable, frame=f, feats=feats[m].reset_index(drop=True),
            fault=(t["label"] == "anomaly").to_numpy()[m],
            normal=(t["label"] == "clean").to_numpy()[m],
            flagged=flagged[m],
            action=t["action"].fillna("").to_numpy()[m],
            code=t["code"].to_numpy()[m],
            boundary=np.r_[True, sensors[1:] != sensors[:-1]],
        )
    return benches


def run_check(check: dict, bench: Bench) -> np.ndarray:
    """apply_check with the bench's precomputed series boundaries (fast path)."""
    c = dict(check, min_hours=1)
    hit = apply_check(c, bench.frame, bench.feats)
    h = int(check.get("min_hours", 1))
    if h > 1 and hit.any():
        start = hit & (bench.boundary | ~np.r_[False, hit[:-1]])
        run_id = np.cumsum(start) * hit
        hit = hit & (np.bincount(run_id)[run_id] >= h)
    return hit


def score_check(hit: np.ndarray, bench: Bench) -> dict:
    """What a check adds beyond the built-in checks, against the technician."""
    new = hit & ~bench.flagged & bench.scored
    catches = new & bench.fault
    n_new, n_catch = int(new.sum()), int(catches.sum())
    sites = {}
    for s in np.unique(bench.frame["sensor_id"][new]):
        ms = (bench.frame["sensor_id"] == s).to_numpy()
        sites[s] = {"flags": int((new & ms).sum()), "catches": int((catches & ms).sum())}
    return {
        "new_flags": n_new, "catches": n_catch, "false_alarms": n_new - n_catch,
        "precision": round(n_catch / n_new, 3) if n_new else 0.0,
        "flag_rate": round(n_new / max(1, int(bench.scored.sum())), 4),
        "recall_gain": round(n_catch / max(1, int(bench.fault.sum())), 4),
        "by_site": sites,
    }


def passes(stats: dict) -> bool:
    return (stats["precision"] >= MIN_PRECISION and stats["catches"] >= MIN_CATCHES
            and stats["flag_rate"] <= MAX_FLAG_RATE)


def select(candidates: list[tuple[dict, np.ndarray, dict]], bench: Bench) -> list[dict]:
    """Greedy combination: most catches first, kept while it adds and stays right."""
    chosen, union = [], np.zeros(len(bench.frame), dtype=bool)
    usable = ~bench.flagged & bench.scored
    for check, hit, stats in sorted(candidates, key=lambda c: -c[2]["catches"]):
        if not passes(stats):
            continue
        trial = union | hit
        added = int((trial & ~union & usable & bench.fault).sum())
        new = trial & usable
        precision = (new & bench.fault).sum() / max(1, new.sum())
        if added >= MIN_ADDED and precision >= MIN_PRECISION:
            chosen.append(check)
            union = trial
    return chosen


def check_id(check: dict) -> str:
    raw = json.dumps({k: check.get(k) for k in ("variable", "type", "k", "min_hours", "sites", "months")},
                     sort_keys=True)
    return f"{check['variable']}-{check['type']}-" + hashlib.sha1(raw.encode()).hexdigest()[:8]


# --------------------------------------------------------------------------
# What the model is shown
# --------------------------------------------------------------------------

def _q(x: np.ndarray) -> list:
    x = x[np.isfinite(x)]
    return [round(float(v), 3) for v in np.percentile(x, [10, 50, 90])] if x.size else []


def missed_summary(bench: Bench, covered: np.ndarray | None = None, n_examples: int = 8) -> dict:
    """The faults still missed, against normal readings, in numbers."""
    missed = bench.fault & ~bench.flagged
    if covered is not None:
        missed &= ~covered
    normal = bench.normal & ~bench.flagged
    f = bench.frame
    months = pd.Series(bench.feats["month"].to_numpy()[missed]).value_counts().sort_index()
    out = {
        "measurement": bench.variable,
        "unit": domain.UNITS.get(bench.variable, ""),
        "fault_hours": int(bench.fault.sum()),
        "caught_by_builtin_checks": int((bench.fault & bench.flagged).sum()),
        "still_missed": int(missed.sum()),
        "normal_hours": int(normal.sum()),
        "missed_by_station": pd.Series(f["sensor_id"].to_numpy()[missed]).value_counts().to_dict(),
        "missed_by_month": {int(k): int(v) for k, v in months.items()},
        "missed_by_technician_action": pd.Series(bench.action[missed]).value_counts().to_dict(),
        "evidence_p10_p50_p90": {
            name: {"missed_faults": _q(bench.feats[name].to_numpy(dtype=float)[missed]),
                   "normal_readings": _q(bench.feats[name].to_numpy(dtype=float)[normal])}
            for name in FEATURES
        },
    }
    # Example stretches of missed fault hours, the longest first.
    starts = missed & (bench.boundary | ~np.r_[False, missed[:-1]])
    run_id = np.cumsum(starts) * missed
    runs = pd.Series(run_id[missed]).value_counts()
    examples = []
    for rid in runs.index[:n_examples]:
        idx = np.flatnonzero(run_id == rid)
        ff = bench.feats.iloc[idx]
        examples.append({
            "station": f["sensor_id"].iloc[idx[0]], "start": str(f["timestamp"].iloc[idx[0]])[:16],
            "hours": int(idx.size), "technician": f"{bench.action[idx[0]]} (code {bench.code[idx[0]]})",
            "value_range": [round(float(np.nanmin(ff["value"])), 3), round(float(np.nanmax(ff["value"])), 3)]
                           if ff["value"].notna().any() else None,
            "max_dev_day": _r(ff["dev_day"].max()), "max_dev_week": _r(ff["dev_week"].max()),
            "max_jump": _r(ff["jump"].max()), "max_still_hours": _r(ff["still_hours"].max()),
            "min_daily_cycle": _r(ff["daily_cycle"].min()), "max_away_from_others": _r(ff["away_from_others"].max()),
            "water_temp_here": _r(ff["water_temp_here"].median()),
        })
    out["example_missed_stretches"] = examples
    return out


def _r(x) -> float | None:
    return None if x is None or not np.isfinite(x) else round(float(x), 3)


def menu_text(variable: str) -> str:
    lines = []
    for kind, (feature, op, bounds, says) in CHECK_TYPES.items():
        lo, hi = bounds or _value_bounds(variable)
        lines.append(f'- "{kind}": flags when the reading {says.format(k="k", unit=_unit(variable))}'
                     f" [evidence: {feature}, k from {lo:g} to {hi:g}]")
    return "\n".join(lines)


DESIGN_SYSTEM = """\
You design extra data-quality checks for a government agency's river sensors. \
The agency's built-in checks (spikes, stuck sensors, logger error codes, \
impossible values) miss many faults that technicians later deleted or \
corrected. For one measurement you see those missed faults, summarised as \
evidence, next to normal readings. Propose checks that catch them without \
flagging many normal readings.

Each check must come from this menu: one condition on one piece of evidence, \
with a setting k.
{menu}

Evidence meanings:
{features}

Each check may also have:
- "min_hours": the condition must hold for at least this many hours in a row (1-336)
- "sites": limit it to some stations
- "months": limit it to some months (1-12)

A check is useful only if, on the record you are shown, at least half of the \
readings it newly flags are real faults, it newly catches at least 20 fault \
hours, and it flags at most 1% of the measurement's readings. Readings the \
built-in checks already flag count neither way.

Think like a hydrologist: what does each kind of missed fault look like in this \
evidence -- ice, a fouled or buried sensor, a sensor out of the water, a \
reading drifting until the sensor is cleaned? Prefer checks a technician would \
recognise and that will still hold next year; a check fitted to one week at \
one station will not. Some faults are not visible in the readings at all \
(corrections made from field calibration visits); do not chase those with \
checks that flag normal readings.

Return ONLY a JSON array of up to 6 checks, each: {{"name": short name, "type": \
menu type, "k": number, "min_hours": integer, "sites": [...] or null, \
"months": [...] or null, "rationale": one sentence}}.\
"""


def _results_table(tried: list[tuple[dict, dict]]) -> str:
    rows = ["| check | newly flags | faults caught | false alarms | right | share of readings | passes | by station (caught/flagged) |",
            "|---|---|---|---|---|---|---|---|"]
    for check, st in tried:
        sites = "; ".join(f"{s} {v['catches']}/{v['flags']}" for s, v in st["by_site"].items())
        rows.append(f"| {check['name']}: {describe(check)} | {st['new_flags']} | {st['catches']} | "
                    f"{st['false_alarms']} | {st['precision']:.0%} | {st['flag_rate']:.2%} | "
                    f"{'yes' if passes(st) else 'no'} | {sites} |")
    return "\n".join(rows)


# --------------------------------------------------------------------------
# The two designers: Claude, and a plain search
# --------------------------------------------------------------------------

def design_with_model(bench: Bench, provider, rounds: int = 4, log=print) -> dict:
    """Propose, test and revise checks with the model; return all that was tried."""
    sites = set(bench.frame["sensor_id"].unique())
    system = DESIGN_SYSTEM.format(
        menu=menu_text(bench.variable),
        features="\n".join(f"- {k}: {v}" for k, v in FEATURES.items()),
    )
    tried: list[tuple[dict, np.ndarray, dict]] = []
    refused: list[dict] = []
    for r in range(1, rounds + 1):
        covered = np.zeros(len(bench.frame), dtype=bool)
        for check in select(tried, bench):
            covered |= run_check(check, bench)
        message = (
            f"Measurement: {bench.variable} ({domain.UNITS.get(bench.variable, '')}), stations: "
            f"{', '.join(sorted(sites))}.\n\nFaults still missed"
            f"{' after the checks that pass so far' if r > 1 else ''}, against normal readings:\n"
            + json.dumps(missed_summary(bench, covered), indent=1)
        )
        if tried:
            message += ("\n\nChecks tried so far, tested on the record:\n"
                        + _results_table([(c, s) for c, _, s in tried])
                        + "\n\nRevise: keep checks that pass (you may tighten or widen them), fix or "
                          "drop the rest, and propose new ones for faults still missed. Do not "
                          "repeat a check already tried.")
        reply = provider.complete(system=system, user_message=message)
        n_new = 0
        for raw in _extract_json(reply):
            check = {"variable": bench.variable, "type": raw.get("type"), "k": raw.get("k"),
                     "min_hours": int(raw.get("min_hours") or 1), "sites": raw.get("sites") or None,
                     "months": raw.get("months") or None, "name": str(raw.get("name", ""))[:60],
                     "rationale": str(raw.get("rationale", "")).strip()}
            ok, why = validate_check(check, sites)
            if not ok:
                refused.append({"proposal": raw, "reason": why})
                continue
            check["id"] = check_id(check)
            if any(c["id"] == check["id"] for c, _, _ in tried):
                continue
            hit = run_check(check, bench)
            tried.append((check, hit, score_check(hit, bench)))
            n_new += 1
        log(f"    round {r}: {n_new} new checks, {sum(passes(s) for _, _, s in tried)} pass so far")
    return {"tried": tried, "refused": refused}


def grid_candidates(bench: Bench) -> list[dict]:
    """Every combination of a coarse grid over the same menu."""
    v = bench.feats["value"].to_numpy(dtype=float)
    v = v[np.isfinite(v)]
    settings = {
        "far_from_day_normal": [5, 8, 12, 20, 30],
        "far_from_week_normal": [3, 5, 8, 12, 20],
        "sudden_jump": [5, 10, 20, 40, 80],
        "stuck": [6, 12, 24, 48, 96],
        "daily_cycle_lost": [0.05, 0.1, 0.2, 0.3],
        "away_from_others": [3, 5, 8, 12, 20],
        "below": sorted({round(float(np.percentile(v, q)), 3) for q in (0.5, 1, 2)}) if v.size else [],
        "above": sorted({round(float(np.percentile(v, q)), 3) for q in (98, 99, 99.5)}) if v.size else [],
        "near_freezing": [0.0, 0.5, 1.0],
    }
    sites = [None] + [[s] for s in sorted(bench.frame["sensor_id"].unique())]
    months = [None, [12, 1, 2, 3], [6, 7, 8, 9]]
    out = []
    for kind, ks in settings.items():
        lo, hi = CHECK_TYPES[kind][2] or _value_bounds(bench.variable)
        for k in ks:
            if not lo <= k <= hi:
                continue
            for h in (1, 3, 6, 24):
                for s in sites:
                    for m in months:
                        c = {"variable": bench.variable, "type": kind, "k": k, "min_hours": h,
                             "sites": s, "months": m, "name": f"search {kind}", "rationale": "grid search"}
                        c["id"] = check_id(c)
                        out.append(c)
    return out


def design_with_search(bench: Bench) -> dict:
    tried = []
    for check in grid_candidates(bench):
        hit = run_check(check, bench)
        stats = score_check(hit, bench)
        if passes(stats):                      # keep memory small: only what could be chosen
            tried.append((check, hit, stats))
    return {"tried": tried, "n_evaluated": len(grid_candidates(bench))}


def finalize(checks: list[dict], bench: Bench, author: str) -> list[dict]:
    """Attach the track record each chosen check earned on the learning years."""
    out = []
    for c in checks:
        stats = score_check(run_check(c, bench), bench)
        out.append({**c, "description": describe(c), "author": author,
                    "designed": _dt.date.today().isoformat(),
                    "track_record": {k: stats[k] for k in ("new_flags", "catches", "precision", "flag_rate")}})
    return out
