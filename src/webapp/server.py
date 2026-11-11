"""Local web application for reviewing and cleaning gauge data.

Runs on the analyst's own machine with no external services and no web
framework -- the Python standard library only. That is deliberate: this is
built for staff at an agency where installing packages may require approval,
and where data must not leave the workstation.

    python src/app.py --data data_hydro

Then open http://127.0.0.1:8000 . Nothing is sent anywhere; the browser talks
only to this process.
"""

from __future__ import annotations

import json
import mimetypes
import re
import shutil
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd

from review.points import REVIEWABLE_FLAGS, SEGMENT_FLAGS
from tools.session import ORIGINAL_VALUE
from webapp import intake
from webapp.state import STAGES, STATE, _between

STATIC = Path(__file__).parent / "static"

# Readings sent either side of a flagged point -- enough for the widest zoom
# (three weeks), so zooming never needs another request.
CONTEXT_HOURS = 252

UPLOADS = Path("uploads")
MAX_UPLOAD_BYTES = 2 * 1024**3


def _jsonable(x):
    """NumPy and pandas types are not JSON-serialisable; normalise them."""
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return None if not np.isfinite(x) else round(float(x), 6)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (pd.Timestamp,)):
        return str(x)
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def context_series(point) -> dict:
    """Readings around one point, plus the neighbouring gauges for comparison.

    The peer trace is the evidence that decides most calls: a reading that
    departs from its own history *and* from every other gauge on the river is a
    fault; one that moves with the network is a real event.
    """
    s = STATE.session
    if s is None:
        return {}
    df = s.frame
    col = ORIGINAL_VALUE if ORIGINAL_VALUE in df.columns else "value"
    ts = pd.Timestamp(point.timestamp)
    lo, hi = ts - pd.Timedelta(hours=CONTEXT_HOURS), ts + pd.Timedelta(hours=CONTEXT_HOURS)

    same_var = df[(df["variable"] == point.variable)
                  & (df["timestamp"] >= lo) & (df["timestamp"] <= hi)]
    subject = (same_var[same_var["sensor_id"] == point.sensor_id]
               .sort_values("timestamp"))
    if subject.empty:
        return {}

    peers = (same_var[same_var["sensor_id"] != point.sensor_id]
             .pivot_table(index="timestamp", columns="sensor_id", values=col)
             .median(axis=1)
             .reindex(subject["timestamp"]))

    # Rings mark other *point* findings only. Segment-level findings (gauge
    # drift) cover every reading in a period, so drawing them as dots buried
    # the line under 144 rings and mislabelled a drift period as "other flagged
    # readings". They are returned separately and drawn as a shaded band.
    point_cols = [c for c in REVIEWABLE_FLAGS if c in df.columns]
    seg_cols = [c for c in SEGMENT_FLAGS if c in df.columns]
    flagged = (subject[point_cols].any(axis=1).to_numpy()
               if point_cols else np.zeros(len(subject), bool))
    in_segment = (subject[seg_cols].any(axis=1).to_numpy()
                  if seg_cols else np.zeros(len(subject), bool))

    def clean(a):
        return [None if v is None or not np.isfinite(v) else round(float(v), 4) for v in a]

    info = (getattr(s, "peer_info", None) or {}).get((point.sensor_id, point.variable), {})
    peer_ids = info.get("peers", [])
    names = _station_names()

    return {
        "t": [str(x)[:16] for x in subject["timestamp"]],
        "v": clean(subject[col].to_numpy()),
        "peers": clean(peers.to_numpy()),
        "flagged": [bool(x) for x in flagged],
        "in_segment": [bool(x) for x in in_segment],
        "focus": str(ts)[:16],
        "unit": point.evidence.get("unit", ""),
        # What the grey line is made of, and whether it counts as evidence.
        "station_name": names.get(point.sensor_id, point.sensor_id),
        "peer_names": [names.get(p, p) for p in peer_ids],
        "peer_agreement": info.get("agreement"),
        "peers_informative": bool(info.get("informative", False)),
    }


def _station_names() -> dict[str, str]:
    """Display names for the active domain's stations, keyed by sensor id."""
    import domain

    for attr, key in (("ILLINOIS_RIVER_NETWORK", "site_no"), ("LRO_SITES", "site")):
        sites = getattr(domain.ACTIVE, attr, None)
        if sites:
            return {s[key]: s["name"].replace("Illinois R at ", "") for s in sites}
    return {}


def _display_units() -> dict[str, str]:
    """The active domain's units, written the way an analyst reads them."""
    import domain

    pretty = {"degC": "°C", "uS/cm": "µS/cm", "ft3/s": "ft³/s", "std": ""}
    return {v: pretty.get(u, u) for v, u in domain.UNITS.items()}


class Handler(BaseHTTPRequestHandler):
    server_version = "GaugeReview/0.1"

    def log_message(self, fmt, *args):  # quieter console
        pass

    # -- plumbing ------------------------------------------------------------

    def _send(self, payload, code=200):
        body = json.dumps(_jsonable(payload)).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _static(self, rel: str):
        path = (STATIC / rel).resolve()
        if not str(path).startswith(str(STATIC.resolve())) or not path.is_file():
            self.send_error(404)
            return
        data = path.read_bytes()
        ctype = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        if not n:
            return {}
        try:
            return json.loads(self.rfile.read(n).decode())
        except json.JSONDecodeError:
            return {}

    def _upload(self, name: str):
        """Receive a CSV as the raw request body, and say how it reads.

        Requiring a type a plain web form cannot send keeps other sites open in
        the browser from posting files to this local server.
        """
        size = int(self.headers.get("Content-Length") or 0)
        problem = ("Send the file as text/csv." if self.headers.get("Content-Type") != "text/csv"
                   else "The file is empty." if not size
                   else "Files over 2 GB are not supported." if size > MAX_UPLOAD_BYTES else None)
        if problem:
            self.close_connection = True
            return self._send({"ok": False, "error": problem})
        stem = re.sub(r"[^\w-]+", "_", Path(name).stem).strip("_")[:60] or "upload"
        slug, n = stem, 1
        while (UPLOADS / slug).exists():
            n += 1
            slug = f"{stem}-{n}"
        folder = UPLOADS / slug
        folder.mkdir(parents=True)
        with open(folder / "original.csv", "wb") as f:
            left = size
            while left:
                chunk = self.rfile.read(min(left, 1024 * 1024))
                if not chunk:
                    break
                f.write(chunk)
                left -= len(chunk)
        seen = intake.inspect(folder / "original.csv", None, slug)
        if not seen.get("columns"):          # nothing readable: nothing worth keeping
            shutil.rmtree(folder)
        return self._send({**seen, "id": slug, "name": name})

    # -- routes --------------------------------------------------------------

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        try:
            if u.path in ("/", "/index.html"):
                return self._static("index.html")
            if not u.path.startswith("/api/"):
                return self._static(u.path.lstrip("/"))

            if u.path == "/api/status":
                return self._send({
                    "status": STATE.status,
                    "message": STATE.message,
                    "error": STATE.error,
                    "stages": STATE.stage_log,
                    "n_stages": len(STAGES),
                    "summary": STATE.summary(),
                    "n_queue": len(STATE.queue),
                    "n_adjustments": len(STATE.adjustments),
                    "reviewer": STATE.reviewer,
                    "dataset": str(STATE.data_dir),
                    "version": STATE.version(),
                    "writing_rules": STATE.writing_rules,
                    "units": _display_units(),
                    "batch_size": STATE.batch_size,
                    "answers": STATE.answer_counts(),
                    "demo": STATE.demo_info(),
                    "progress": STATE.progress,
                    "update": {
                        "answers_since": STATE.answers_since_update,
                        "last": _named(STATE.last_update),
                        "walk": STATE.walk, "period": STATE.period,
                    },
                })

            if u.path == "/api/overview":
                return self._send(overview())

            if u.path == "/api/timeline":
                return self._send(timeline(q.get("variable", [""])[0], q.get("marks", ["record"])[0],
                                           q.get("start", [""])[0], q.get("end", [""])[0]))

            if u.path == "/api/readings":
                return self._send(readings(*(q.get(k, [""])[0] for k in ("sensor", "variable", "start", "end"))))

            if u.path == "/api/criteria":
                return self._send(criteria())

            if u.path == "/api/split":
                return self._send(STATE.split_info())

            if u.path == "/api/segments":
                return self._send(STATE.segments_view())

            if u.path == "/api/queue":
                limit = int(q.get("limit", ["12"])[0])
                out = []
                for p in STATE.queue[:limit]:
                    d = p.to_dict()
                    d["series"] = context_series(p)
                    d["stretch"] = STATE.stretch_info(p)
                    out.append(d)
                return self._send({"points": out, "total_open": len(STATE.queue)})

            if u.path == "/api/adjustments":
                return self._send({"adjustments": [a.to_dict() for a in STATE.adjustments]})

            if u.path == "/api/memory":
                return self._send(memory_view())

            if u.path == "/api/results":
                return self._send(results_view())

            return self._send({"error": "unknown endpoint"}, 404)
        except Exception:
            return self._send({"error": traceback.format_exc(limit=3)}, 500)

    def do_POST(self):
        u = urlparse(self.path)
        if u.path == "/api/upload":
            return self._upload(parse_qs(u.query).get("name", ["upload.csv"])[0])
        body = self._body()
        try:
            if u.path in ("/api/split", "/api/validate", "/api/dataset/use") and STATE.status == "running":
                return self._send({"ok": False, "error": "Something is still running; try again in a moment."})

            if u.path == "/api/split":
                return self._send(STATE.set_split(body.get("train_start"), body.get("train_end")))

            if u.path == "/api/validate":
                STATE.status = "running"          # before the first poll can see "ready"
                threading.Thread(target=STATE.run_validation, daemon=True).start()
                return self._send({"ok": True})

            if u.path == "/api/dataset/inspect":
                folder = _upload_folder(body.get("id"))
                if folder is None:
                    return self._send({"ok": False, "error": "That upload is gone; upload the file again."})
                return self._send({**intake.inspect(folder / "original.csv", body.get("mapping"), folder.name),
                                   "id": folder.name})

            if u.path == "/api/dataset/use":
                return self._send(_use_upload(body))

            if u.path == "/api/run":
                if STATE.status == "running":
                    return self._send({"ok": False, "error": "already running"})
                if body.get("dataset"):
                    STATE.data_dir = Path(body["dataset"])
                if body.get("reviewer"):
                    STATE.reviewer = body["reviewer"]
                STATE.status = "running"          # before the first poll can see "ready"
                threading.Thread(target=STATE.run_pipeline, daemon=True).start()
                return self._send({"ok": True})

            if u.path in ("/api/label", "/api/label_range", "/api/autofill") and STATE.status == "running":
                return self._send({"ok": False, "error": "The timeline is updating; try again in a moment."})

            if u.path == "/api/label":
                with STATE.lock:
                    scope = "stretch" if body.get("scope") == "stretch" else "point"
                    return self._send(_start_update_if_due(STATE.label_point(
                        body.get("id", ""), body.get("label", ""),
                        body.get("reason", ""), scope=scope)))

            if u.path == "/api/settings":
                with STATE.lock:
                    if "walk" in body:
                        return self._send(STATE.set_walk(body["walk"]))
                    return self._send(STATE.set_batch_size(body.get("batch_size", 30)))

            if u.path == "/api/update":
                if STATE.status == "running":
                    return self._send({"ok": False, "error": "already running"})
                return self._send(_start_update_if_due({"ok": True, "update_due": True}))

            if u.path == "/api/rule_disabled":
                if STATE.status == "running":
                    return self._send({"ok": False, "error": "The timeline is updating; try again in a moment."})
                return self._send(_start_update_if_due(STATE.set_rule_disabled(
                    body.get("id", ""), bool(body.get("disabled", True)))))

            if u.path == "/api/label_range":
                with STATE.lock:
                    return self._send(_start_update_if_due(STATE.label_range(
                        body.get("id", ""), body.get("start", ""), body.get("end", ""),
                        body.get("reason", ""), body.get("view_start", ""),
                        body.get("view_end", ""))))

            if u.path == "/api/learn_rules":
                return self._send(STATE.write_rules())

            if u.path == "/api/autofill":
                with STATE.lock:
                    out = STATE.autofill()
                names = _station_names()
                for a in out.get("answers", []):
                    a["station"] = names.get(a["sensor_id"], a["sensor_id"])
                return self._send(_start_update_if_due(out))

            if u.path == "/api/label_adjustment":
                with STATE.lock:
                    return self._send(STATE.label_adjustment(
                        body.get("id", ""), body.get("label", ""), body.get("reason", "")))

            return self._send({"error": "unknown endpoint"}, 404)
        except Exception:
            return self._send({"error": traceback.format_exc(limit=3)}, 500)


def _upload_folder(upload_id) -> Path | None:
    """The folder of an upload named by the page; never anything outside uploads/."""
    if not isinstance(upload_id, str) or not re.fullmatch(r"[\w-]+", upload_id):
        return None
    folder = UPLOADS / upload_id
    return folder if (folder / "original.csv").exists() else None


def _use_upload(body: dict) -> dict:
    """Make an upload the working dataset, split as proposed or as the analyst changed it."""
    folder = _upload_folder(body.get("id"))
    if folder is None:
        return {"ok": False, "error": "That upload is gone; upload the file again."}
    seen = intake.inspect(folder / "original.csv", body.get("mapping"), folder.name)
    if not seen["ok"]:
        return {"ok": False, "error": seen.get("error") or "This file cannot be used."}
    split = seen["split"]
    try:
        end = str(pd.Timestamp(body["train_end"])) if body.get("train_end") else None
    except ValueError:
        return {"ok": False, "error": "Dates must look like 2018-01-01."}
    if "train_end" in body and end != split["train_end"]:
        split = {**split, "train_end": end, "val_start": end, "reasons": ["You set this split."], "warnings": []}
    intake.save_dataset(folder, folder.name, seen["mapping"], split)
    STATE.use_dataset(folder, folder / "knowledge")
    return {"ok": True}


def _start_update_if_due(out: dict) -> dict:
    """A finished batch updates the timeline in the background."""
    if out.get("update_due") and STATE.status != "running":
        STATE.status = "running"          # before the first poll can see "ready"
        threading.Thread(target=STATE.update_timeline, daemon=True).start()
        out["updating"] = True
    return out


def _named(update: dict | None) -> dict | None:
    """The last update's summary, with station names for the interface."""
    if not update:
        return update
    names = _station_names()
    return {**update, "examples": [{**e, "station": names.get(e["sensor_id"], e["sensor_id"])}
                                   for e in update["examples"]]}


def overview() -> dict:
    """What dataset is loaded, and is it fit to work with."""
    path = STATE.data_dir / "dirty.csv"
    if not path.exists():
        return {"loaded": False, "error": f"no dataset at {path}"}
    df = pd.read_csv(path, parse_dates=["timestamp"], dtype={"sensor_id": str})
    meta = {}
    mp = STATE.data_dir / "metadata.json"
    if mp.exists():
        meta = json.loads(mp.read_text())

    gauges = []
    site_info = {s["site_no"]: s for s in meta.get("sites", [])}
    for sensor, block in df.groupby("sensor_id"):
        info = site_info.get(sensor, {})
        gauges.append({
            "sensor_id": sensor,
            "name": info.get("name", sensor),
            "position": info.get("site_type", block["site_type"].iloc[0] if "site_type" in block else ""),
            "river_km": info.get("river_km"),
            "order": info.get("order"),
            "variables": sorted(block["variable"].unique()),
            "coverage": round(float(1 - block["value"].isna().mean()), 4),
            "n_rows": int(len(block)),
        })
    gauges.sort(key=lambda g: g["order"] if g["order"] is not None else (g["river_km"] or 0))

    per_var = []
    for v, b in df.groupby("variable"):
        per_var.append({
            "variable": v,
            "n": int(len(b)),
            "missing": round(float(b["value"].isna().mean()), 4),
            "min": _jsonable(b["value"].min()),
            "max": _jsonable(b["value"].max()),
        })

    return {
        "loaded": True,
        "source": meta.get("source", "local dataset"),
        "river": meta.get("river", ""),
        "period": meta.get("period", [str(df["timestamp"].min())[:10], str(df["timestamp"].max())[:10]]),
        "ground_truth": bool(meta.get("ground_truth", False)),
        "n_rows": int(len(df)),
        "gauges": gauges,
        "variables": sorted(per_var, key=lambda x: x["variable"]),
    }


# --------------------------------------------------------------------------
# The whole record at a glance (step 1)
# --------------------------------------------------------------------------

TIMELINE_BINS = 700          # columns per chart: about one per pixel
DETAIL_MAX = pd.Timedelta(days=14)
_CACHE: dict = {}


def _cached(name: str, load):
    """One copy per dataset of what the timeline reads; reloaded when it changes."""
    if _CACHE.get("dir") != STATE.data_dir:
        _CACHE.clear()
        _CACHE["dir"] = STATE.data_dir
    if name not in _CACHE:
        _CACHE[name] = load()
    return _CACHE[name]


def _readings() -> pd.DataFrame:
    return _cached("readings", lambda: pd.read_csv(
        STATE.data_dir / "dirty.csv", parse_dates=["timestamp"], dtype={"sensor_id": str}))


def _record_marks() -> pd.DataFrame | None:
    """Hours the technician marked as faulty, when the dataset has an answer key."""
    path = STATE.data_dir / "truth.csv"
    if not path.exists():
        return None

    def load():
        t = (STATE.truth if STATE.truth is not None and STATE.key_path == path
             else pd.read_csv(path, usecols=["timestamp", "sensor_id", "variable", "label"],
                              parse_dates=["timestamp"], dtype={"sensor_id": str}))
        t = t[t["label"] == "anomaly"][["timestamp", "sensor_id", "variable"]]
        return t.astype({"sensor_id": str, "variable": str})
    return _cached("record", load)


def _check_marks() -> pd.DataFrame | None:
    """Hours any check flagged in the last run (before anyone answered)."""
    s = STATE.session
    if s is None:
        return None
    df = s.frame
    cols = [c for c in REVIEWABLE_FLAGS if c in df.columns]
    if not cols:
        return df.iloc[:0][["timestamp", "sensor_id", "variable"]]
    marks = df.loc[df[cols].any(axis=1), ["timestamp", "sensor_id", "variable"]].astype(
        {"sensor_id": str, "variable": str})
    if not STATE.frozen_until:
        return marks
    # Reviewed periods show the flags as they were reviewed, not the latest scan's.
    reviewed = [(pd.Timestamp(p.timestamp), p.sensor_id, p.variable)
                for p in STATE.points if p.timestamp < STATE.frozen_until]
    later = marks[marks["timestamp"] >= pd.Timestamp(STATE.frozen_until)]
    return pd.concat([pd.DataFrame(reviewed, columns=list(later.columns)).drop_duplicates(), later])


def timeline(variable: str, marks: str, start: str = "", end: str = "") -> dict:
    """Every station's record of one measurement, with faulty hours marked.

    The whole record, or the stretch from `start` to `end` when zoomed in.
    Binned to about one column per pixel: each column keeps the lowest and
    highest reading in it, so a one-hour spike survives the binning; zoomed in
    far enough, each column is one hour. Error codes and impossible values are
    left out of the line (they would flatten it) but still count, and show, as
    marked hours.
    """
    import domain

    path = STATE.data_dir / "dirty.csv"
    if not path.exists():
        return {"ok": False, "error": f"no dataset at {path}"}
    df = _readings()
    variables = sorted(df["variable"].unique())
    if variable not in variables:
        variable = next((v for v in ("stage", "gage_height", "turbidity") if v in variables), variables[0])
    record = _record_marks()
    sources = {"record": record is not None, "checks": STATE.session is not None}
    if not sources.get(marks):
        marks = "record" if sources["record"] else "checks"
    mark = record if marks == "record" else _check_marks()
    split = STATE.split_info()
    holdout = (split["validation"] or {}).get("start")
    if holdout and mark is not None:         # the holdout's answers stay out of sight
        mark = _between(mark, None, holdout)

    first, last = df["timestamp"].min(), df["timestamp"].max()
    try:
        t0 = max(first, pd.Timestamp(start)) if start else first
        t1 = min(last, pd.Timestamp(end)) if end else last
    except ValueError:
        t0, t1 = first, last
    if t1 - t0 < pd.Timedelta(hours=6):
        t0, t1 = first, last
    span = max(1.0, (t1 - t0).total_seconds())
    bins = int(min(TIMELINE_BINS, span // 3600 + 1))
    lo_ok, hi_ok = domain.VALID_RANGES.get(variable, (-np.inf, np.inf))
    block = df[(df["variable"] == variable) & (df["timestamp"] >= t0) & (df["timestamp"] <= t1)]
    if mark is not None:
        hit = mark[mark["variable"] == variable].assign(_m=True)
        block = block.merge(hit, on=["timestamp", "sensor_id", "variable"], how="left")
        block["_m"] = block["_m"].fillna(False).astype(bool)
    else:
        block = block.assign(_m=False)

    meta = {}
    mp = STATE.data_dir / "metadata.json"
    if mp.exists():
        meta = {s["site_no"]: s for s in json.loads(mp.read_text()).get("sites", [])}
    names = _station_names()

    def r(x):
        return None if x is None or not np.isfinite(x) else float(f"{x:.4g}")

    stations = []
    for sensor, g in block.groupby("sensor_id"):
        v = g["value"].astype(float)
        bad = v.isin(domain.SENTINEL_CODES) | (v < lo_ok) | (v > hi_ok)
        ok = v.where(~bad)
        if ok.notna().any():
            lo, hi = np.nanquantile(ok, 0.005), np.nanquantile(ok, 0.995)
        else:
            lo, hi = 0.0, 1.0
        pad = (hi - lo) * 0.08 or 1.0
        lo, hi = max(lo - pad, lo_ok), hi + pad      # no room below what is possible
        col = ((g["timestamp"] - t0).dt.total_seconds() / span * (bins - 1)).round().astype(int)
        env = ok.groupby(col).agg(["min", "max"]).reindex(range(bins))
        red_v = v.where(~bad, np.where(v > hi, hi, lo)).clip(lo, hi).where(g["_m"])
        red = red_v.groupby(col).agg(["min", "max"]).reindex(range(bins))
        rug = g["_m"].groupby(col).sum().reindex(range(bins), fill_value=0)
        stations.append({
            "sensor_id": sensor,
            "name": names.get(sensor, sensor),
            "order": meta.get(sensor, {}).get("order", 99),
            "lo": r(lo), "hi": r(hi),
            "env": [[r(a), r(b)] for a, b in env.to_numpy()],
            "red": [[r(a), r(b)] for a, b in red.to_numpy()],
            "rug": [int(x) for x in rug.to_numpy()],
            "n_hours": int(v.notna().sum()),
            "n_marked": int(g["_m"].sum()),
        })
    stations.sort(key=lambda s: (s["order"], s["sensor_id"]))
    return {"ok": True, "variable": variable, "variables": variables, "marks": marks,
            "sources": sources, "t0": str(t0), "t1": str(t1), "bins": bins,
            "first": str(first), "last": str(last), "hourly": bins == span // 3600 + 1,
            "train_start": split["train_start"], "train_end": split["train_end"], "holdout": holdout,
            "unit": _display_units().get(variable, ""), "stations": stations}


def readings(sensor: str, variable: str, start: str, end: str) -> dict:
    """One station's hourly readings over a short stretch, and every flag in it.

    For each flagged hour: which checks raised it, whether the technician
    marked it, and where the review stands (answered, settled by the system,
    or open, with its confidence). Inside the holdout the readings are shown
    but nothing about them is.
    """
    try:
        t0, t1 = pd.Timestamp(start), pd.Timestamp(end)
    except ValueError:
        return {"ok": False, "error": "start and end must be times"}
    t1 = min(t1, t0 + DETAIL_MAX)
    df = _readings()
    rows = df[(df["sensor_id"] == sensor) & (df["variable"] == variable)
              & (df["timestamp"] >= t0) & (df["timestamp"] <= t1)].sort_values("timestamp")
    holdout = (STATE.split_info()["validation"] or {}).get("start")
    hidden = (lambda ts: ts >= pd.Timestamp(holdout)) if holdout else (lambda ts: False)

    record = _record_marks()
    marked = set() if record is None else set(record[(record["sensor_id"] == sensor) & (record["variable"] == variable)
                                                     & (record["timestamp"] >= t0) & (record["timestamp"] <= t1)]["timestamp"])
    checks: dict = {}
    if STATE.session is not None:
        frame = STATE.session.frame
        cols = [c for c in REVIEWABLE_FLAGS if c in frame.columns]
        near = frame[(frame["sensor_id"] == sensor) & (frame["variable"] == variable)
                     & (frame["timestamp"] >= t0) & (frame["timestamp"] <= t1)]
        for c in cols:
            for ts in near.loc[near[c].astype(bool), "timestamp"]:
                checks.setdefault(ts, []).append(REVIEWABLE_FLAGS[c])
    points: dict = {}
    for p in STATE.points:
        if p.sensor_id == sensor and p.variable == variable and str(t0) <= p.timestamp <= str(t1):
            points.setdefault(pd.Timestamp(p.timestamp), []).append(p)

    def status(found) -> dict:
        p = max(found, key=lambda x: x.is_labeled)            # an answer outranks an open flag
        decided = p.label or {"definite": "anomaly", "likely_false": "normal"}.get(p.verdict)
        by = ("you" if p.label_source == "human" else "memory" if p.label_source in ("ledger", "stretch", "rule")
              else "system") if decided else None
        return {"decided": decided, "by": by, "confidence": p.confidence, "reason": p.label_reason}

    flags = []
    for ts, value in zip(rows["timestamp"], rows["value"]):
        if hidden(ts) or not (ts in marked or ts in checks or ts in points):
            continue
        flags.append({"t": str(ts)[:16], "value": _jsonable(value), "record": ts in marked,
                      "checks": sorted(set(checks.get(ts, []) + [p.detector for p in points.get(ts, [])])),
                      **(status(points[ts]) if ts in points else {"decided": None, "by": None, "confidence": None})})
    return {"ok": True, "sensor": sensor, "station": _station_names().get(sensor, sensor), "variable": variable,
            "unit": _display_units().get(variable, ""), "start": str(t0), "end": str(t1),
            "t": [str(x)[:16] for x in rows["timestamp"]], "v": [_jsonable(x) for x in rows["value"]],
            "red": [bool(ts in marked or ts in checks) and not hidden(ts) for ts in rows["timestamp"]],
            "flags": flags, "holdout": holdout, "scanned": STATE.session is not None}


def criteria() -> dict:
    """How readings are flagged before anyone has answered anything."""
    import domain
    from review.loop import DEFAULT_PARAMS
    from review.points import AUTO_CONFIRM, AUTO_DISMISS, DETECTOR_PRIORS

    units = _display_units()
    return {
        "params": DEFAULT_PARAMS,
        "priors": DETECTOR_PRIORS,
        "auto_confirm": AUTO_CONFIRM, "auto_dismiss": AUTO_DISMISS,
        "sentinels": list(domain.SENTINEL_CODES),
        "ranges": [{"variable": v, "lo": lo, "hi": hi, "unit": units.get(v, "")}
                   for v, (lo, hi) in domain.VALID_RANGES.items()],
        "n_checks": len(STATE.checks),
    }


def memory_view() -> dict:
    """What the system has learned, and from whom."""
    STATE.open_memory()
    mem, kb = STATE.memory, STATE.knowledge
    rules = [{
        "id": i.id, "kind": i.kind, "statement": i.statement,
        "action": i.action, "confidence": i.confidence, "scope": i.scope,
        "author": i.author, "created": i.created, "n_supporting": i.n_supporting,
        "origin": i.origin or "person", "detector_params": i.detector_params,
        "disabled": i.disabled,
    } for i in (kb.items if kb else [])]

    calib = []
    for (det, sensor, variable), c in (mem.calibration() if mem else {}).items():
        n = c["confirmed"] + c["rejected"]
        calib.append({
            "detector": det, "sensor_id": sensor, "variable": variable,
            "confirmed": c["confirmed"], "rejected": c["rejected"],
            "n": n, "reject_rate": round(c["rejected"] / n, 3) if n else 0,
        })
    calib.sort(key=lambda r: -r["n"])

    policy_notes, policy_changes = [], []
    if STATE.session is not None and getattr(STATE.session, "policy", None) is not None:
        policy_notes = STATE.session.policy.summary().get("notes", [])
        policy_changes = list(getattr(STATE.session.policy, "changes", []))

    fresh = len(STATE.answers_for_rules())
    checks = [{"name": c.get("name", ""), "description": c.get("description", ""),
               "author": c.get("author", ""), "rationale": c.get("rationale", ""),
               "track_record": c.get("track_record", {})} for c in STATE.checks]
    return {
        "stats": mem.stats() if mem else {},
        "version": STATE.version(),
        "checks": checks,
        "n_examples": len(mem.labeled_examples()) if mem else 0,
        "answers_not_yet_in_rules": fresh,
        "writing_rules": STATE.writing_rules,
        "rules": rules,
        "calibration": calib[:40],
        "policy_notes": policy_notes,
        "policy_changes": policy_changes,
        "labels_this_session": sum(1 for p in STATE.points if p.label_source == "human"),
    }


def results_view() -> dict:
    """What the run changed, and what is still open."""
    if STATE.session is None:
        return {"ready": False}
    df = STATE.session.frame
    flag_cols = [c for c in df.columns if c.startswith("flag_")]
    by_flag = {c.replace("flag_", ""): int(df[c].sum()) for c in flag_cols}

    labeled = [p for p in STATE.points if p.is_human_labeled]
    confirmed = sum(1 for p in labeled if p.label == "anomaly")
    return {
        "ready": True,
        "n_rows": int(len(df)),
        "flags": by_flag,
        "n_points": len(STATE.points),
        "n_adjustments": len(STATE.adjustments),
        "n_labeled": len(labeled),
        "n_confirmed": confirmed,
        "n_rejected": len(labeled) - confirmed,
        "stages": STATE.stage_log,
    }


def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    httpd = ThreadingHTTPServer((host, port), Handler)
    print(f"\n  Gauge data review  ->  http://{host}:{port}\n")
    print("  Nothing leaves this machine. Press Ctrl-C to stop.\n")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n  stopped")
