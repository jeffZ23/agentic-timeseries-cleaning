"""Point-level anomaly labelling with active learning.

The review unit is one reading: a single (timestamp, sensor, variable) cell.
Grouping contiguous flags into spans made a queue shorter, but it asked the
expert an ambiguous question -- a six-hour "event" may be genuinely faulty for
two hours and fine for four, and a single verdict cannot say so. A point label
is unambiguous, it is the unit that anomaly-detection benchmarks score against,
and it is directly reusable as training data.

The obvious objection to point labels is volume: nobody adjudicates 18,000
cells. The answer is not to coarsen the question but to ask fewer of them.

  1. select   rank flagged points by how much labelling them would teach, and
              show only the top few dozen
  2. label    the expert rules on individual points
  3. propagate each label updates the confidence of *similar* unlabelled points,
              so a few dozen labels re-score the whole panel

Step 3 is what makes the system adapt as more data arrives. Points are compared
in a feature space built from the deterministic evidence -- local deviation,
agreement with neighbouring gauges, position in the series' own distribution --
so "similar" means physically similar, not merely adjacent in time.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from domain import VALID_RANGES
from review.peers import peer_agreement
from tools.session import ORIGINAL_VALUE, CleaningSession

# Findings that are genuinely about ONE reading, and so get one label each.
REVIEWABLE_FLAGS = {
    "flag_sentinel": "sentinel",
    "flag_impossible": "impossible",
    "flag_spike": "spike",
    "flag_flatline": "flatline",
    "flag_learned": "learned",
}

# Findings that are about a whole SEGMENT of a series, not a point. Calibration
# drift is the case: the instrument's baseline shifted, and every reading after
# the change point is affected by the same fault. Asking an expert to label
# 3,898 consecutive readings individually is not more precise than asking once
# -- it is the same single judgement, repeated until the expert stops reading.
#
# On real river data this matters enormously. Drift marked 86% of all candidate
# points in the first run over the Illinois River, drowning the genuine
# point-level findings. These are reviewed once per affected segment instead.
SEGMENT_FLAGS = {
    "flag_drift_corrected": "drift",
}

# How certain the physics alone makes a detector, before any evidence or
# expert input. Sentinels and impossible values are settled by definition;
# everything else needs judgement.
DETECTOR_PRIORS = {
    "sentinel": 0.99,
    "impossible": 0.95,
    "flatline": 0.70,
    "spike": 0.60,
    "drift": 0.50,
    "learned": 0.50,      # replaced by the check's own track record
}

AUTO_CONFIRM = 0.90   # at or above this, do not spend expert time
AUTO_DISMISS = 0.10   # at or below, treat as a false positive


@dataclass
class AnomalyPoint:
    """One flagged reading -- the atomic unit of review and of memory."""

    id: str
    sensor_id: str
    variable: str
    timestamp: str
    detector: str
    value: float | None = None

    # Deterministic evidence, and the feature vector derived from it.
    evidence: dict = field(default_factory=dict)

    # Context: the contiguous run this point belongs to, so the expert can see
    # that a reading is isolated or part of a sustained stretch without the run
    # itself becoming the thing being labelled.
    run_index: int = 0
    run_length: int = 1
    run_position: int = 0

    confidence: float | None = None      # P(this is a genuine fault)
    verdict: str | None = None           # definite | dubious | likely_false
    explanation: str = ""
    proposed_action: str = ""

    label: str | None = None             # "anomaly" | "normal"
    label_reason: str = ""
    labeled_by: str = ""
    labeled_at: str = ""
    label_source: str = ""               # human | ledger | propagated | prior

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def is_labeled(self) -> bool:
        return self.label is not None

    @property
    def is_human_labeled(self) -> bool:
        return self.label is not None and self.label_source in ("human", "ledger")

    def summary_line(self) -> str:
        v = "n/a" if self.value is None or not np.isfinite(self.value) else f"{self.value:.3g}"
        run = f" [{self.run_position + 1}/{self.run_length} of a run]" if self.run_length > 1 else ""
        return f"{self.sensor_id}/{self.variable} {self.timestamp} = {v} ({self.detector}){run}"


def _point_id(sensor: str, variable: str, timestamp: str, detector: str) -> str:
    raw = f"{sensor}|{variable}|{timestamp}|{detector}"
    return hashlib.sha1(raw.encode()).hexdigest()[:12]


def _runs(mask: np.ndarray):
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return
    breaks = np.where(np.diff(idx) > 1)[0]
    starts = np.r_[idx[0], idx[breaks + 1]]
    ends = np.r_[idx[breaks], idx[-1]] + 1
    yield from zip(starts.tolist(), ends.tolist())


def _network_residual(df: pd.DataFrame, col: str) -> dict[str, pd.DataFrame]:
    """Per variable: each gauge minus the median of its peers, standardised.

    The single most informative piece of evidence. A reading that departs from
    its own history *and* from every neighbouring gauge is a fault; one that
    moves with the network is a real event -- a storm wave, a seasonal shift.
    """
    out: dict[str, pd.DataFrame] = {}
    for variable, block in df.groupby("variable"):
        wide = block.pivot_table(
            index="timestamp", columns="sensor_id", values=col, aggfunc="median"
        )
        if wide.shape[1] < 2:
            continue
        resid = pd.DataFrame(index=wide.index, columns=wide.columns, dtype=float)
        for sensor in wide.columns:
            peers = wide[[c for c in wide.columns if c != sensor]].median(axis=1)
            d = wide[sensor] - peers
            scale = float(np.nanmedian(np.abs(d - np.nanmedian(d)))) * 1.4826
            resid[sensor] = d / (scale if scale > 1e-9 else 1.0)
        out[variable] = resid
    return out


# A stuck stretch is judged against how much the series normally changes over
# a stretch that long, at the same time of year.
SEASON_DAYS = 30          # either side of the stretch
MAX_BASELINE_HOURS = 168  # longest window the baseline is measured over


def _typical_change(series: np.ndarray, start: int, end: int) -> tuple[float | None, int, str]:
    """How much this series typically changes over a stretch as long as [start, end).

    The median, over rolling windows of the stretch's length (up to a week), of
    max - min -- measured within SEASON_DAYS either side of the stretch, with
    the stretch itself left out. Rivers change far more in some seasons than
    others: water near freezing barely moves in February and swings every day
    in summer, so a whole-year figure ("normally changes 7.2 C in 130 hours")
    made winter ice look like a stuck sensor. The stretch is left out because
    its own stuck readings would otherwise define the baseline it is judged
    against, which is what made an earlier local estimate collapse.

    Falls back to the whole record when the season has too little data.
    Returns (change, window hours, "season" | "year").
    """
    s = pd.Series(np.array(series, dtype=float))     # a copy: the caller's data stays intact
    s.iloc[start:end] = np.nan
    h = int(min(MAX_BASELINE_HOURS, max(3, end - start)))
    w = SEASON_DAYS * 24
    season = s.iloc[max(0, start - w):min(len(s), end + w)]
    for scope, data in (("season", season), ("year", s)):
        if data.notna().sum() < max(100, 3 * h):
            continue
        r = data.rolling(h, min_periods=max(2, h // 2))
        rng = (r.max() - r.min()).to_numpy()
        rng = rng[np.isfinite(rng)]
        if rng.size:
            return float(np.median(rng)), h, scope
    return None, h, "year"


def _year_change(series: np.ndarray, hours: int) -> float | None:
    """The other stations' typical change over up to 72 hours, across the record.

    Used where the comparison feeds a decision (the stuck-sensor score in
    `prior_confidence`). A same-season version was tried and lowered precision
    on the 2018 validation year from 0.71 to 0.63, so the tested comparison is
    kept; the card states the window it actually uses.
    """
    s = pd.Series(series)
    if s.notna().sum() < 100:
        return None
    h = int(min(72, max(3, hours)))
    r = s.rolling(h, min_periods=max(2, h // 2))
    rng = (r.max() - r.min()).to_numpy()
    rng = rng[np.isfinite(rng)]
    return float(np.median(rng)) if rng.size else None


def _peer_medians(df: pd.DataFrame, col: str) -> dict[str, pd.DataFrame]:
    """Per variable: for each gauge, the median of the *other* gauges' readings."""
    out: dict[str, pd.DataFrame] = {}
    for variable, block in df.groupby("variable"):
        wide = block.pivot_table(index="timestamp", columns="sensor_id", values=col, aggfunc="median")
        if wide.shape[1] < 2:
            continue
        out[variable] = pd.DataFrame(
            {s: wide[[c for c in wide.columns if c != s]].median(axis=1) for s in wide.columns}
        )
    return out


def extract_points(session: CleaningSession, max_points: int = 60000) -> list[AnomalyPoint]:
    """Turn flagged cells into labelled-candidate points with evidence.

    Deterministic: no model involved, so the candidate set is identical on
    every rerun and a point keeps its identity across sessions.
    """
    df = session.frame
    present = [c for c in REVIEWABLE_FLAGS if c in df.columns]
    if not present:
        return []

    col = ORIGINAL_VALUE if ORIGINAL_VALUE in df.columns else "value"
    residuals = _network_residual(df, col)
    peer_meds = _peer_medians(df, col)
    # Measured once per run and kept on the session, so the interface can say
    # whether the neighbour trace it draws is evidence or only context.
    agreement = peer_agreement(df, col)
    session.peer_info = agreement

    points: list[AnomalyPoint] = []
    for (sensor, variable), pos in session.groups():
        block = df.iloc[pos]
        values = block[col].to_numpy(dtype=float)
        stamps = block["timestamp"].to_numpy()

        # Series-level context, computed once, with out-of-range readings
        # excluded so a -999999 cannot define the scale it is measured against.
        lo, hi = VALID_RANGES.get(variable, (-np.inf, np.inf))
        plausible = values.copy()
        plausible[(plausible < lo) | (plausible > hi)] = np.nan
        med = float(np.nanmedian(plausible)) if np.isfinite(plausible).any() else 0.0
        mad = float(np.nanmedian(np.abs(plausible - med))) * 1.4826 if np.isfinite(plausible).any() else 0.0
        series_scale = mad if mad > 1e-9 else 1.0
        finite = plausible[np.isfinite(plausible)]

        resid_frame = residuals.get(variable)
        resid_series = (
            resid_frame[sensor].reindex(pd.DatetimeIndex(stamps)).to_numpy()
            if resid_frame is not None and sensor in resid_frame.columns
            else np.full(len(stamps), np.nan)
        )

        pm_frame = peer_meds.get(variable)
        peer_med = (
            pm_frame[sensor].reindex(pd.DatetimeIndex(stamps)).to_numpy()
            if pm_frame is not None and sensor in pm_frame.columns
            else np.full(len(stamps), np.nan)
        )

        # Local (rolling) baseline: what "normal" looks like right around here.
        s = pd.Series(plausible)
        local_med = s.rolling(49, center=True, min_periods=8).median().to_numpy()
        local_mad = (
            (s - pd.Series(local_med)).abs()
            .rolling(49, center=True, min_periods=8).median().to_numpy() * 1.4826
        )

        dz = block["spike_z"].to_numpy(dtype=float) if "spike_z" in block else None
        lc = block["learned_check"].to_numpy() if "learned_check" in block else None
        checks = session.learned_checks or {}
        dmed = block["spike_local_median"].to_numpy(dtype=float) if "spike_local_median" in block else None

        for flag_col in present:
            detector = REVIEWABLE_FLAGS[flag_col]
            mask = block[flag_col].to_numpy(dtype=bool)
            for run_i, (start, end) in enumerate(_runs(mask)):
                peer_change = own_typical = peer_typical = None
                baseline_hours, baseline_scope = None, None
                if detector == "flatline":
                    seg = peer_med[start:end]
                    if np.isfinite(seg).sum() >= 2:
                        peer_change = float(np.nanmax(seg) - np.nanmin(seg))
                    own_typical, baseline_hours, baseline_scope = _typical_change(plausible, start, end)
                    peer_typical = _year_change(peer_med, end - start)
                for offset, i in enumerate(range(start, end)):
                    value = float(values[i]) if np.isfinite(values[i]) else None
                    ls = local_mad[i] if np.isfinite(local_mad[i]) and local_mad[i] > 1e-9 else series_scale
                    lm = float(local_med[i]) if np.isfinite(local_med[i]) else None
                    lz = None if value is None or lm is None else abs(value - lm) / ls
                    # For a spike, report the detector's own baseline and score:
                    # the card must show the evidence that raised the flag.
                    if detector == "spike" and dz is not None and np.isfinite(dz[i]):
                        lz = float(dz[i])
                        if dmed is not None and np.isfinite(dmed[i]):
                            lm = float(dmed[i])
                    ev = {
                        "value": None if value is None else round(value, 4),
                        "series_median": round(med, 4),
                        "local_median": None if lm is None else round(lm, 4),
                        "robust_z_local": None if lz is None else round(lz, 2),
                        # The spread the score was measured against. Showing
                        # only the ratio ("2.7x") hid both numbers needed to
                        # check it.
                        "usual_variation": None if detector == "flatline" or lz is None or lz <= 0
                                           or value is None or lm is None
                                           else round(abs(value - lm) / lz, 4),
                        # Stuck-sensor evidence: change over the stretch's own
                        # duration, for this gauge normally and for the others
                        # during the stretch and normally.
                        "own_typical_change": None if own_typical is None else round(own_typical, 4),
                        "peer_change_during_run": None if peer_change is None else round(peer_change, 4),
                        "peer_typical_change": None if peer_typical is None else round(peer_typical, 4),
                        # Over how many hours, and whether from the same season.
                        "baseline_hours": baseline_hours,
                        "baseline_scope": baseline_scope,
                        "peer_baseline_hours": None if detector != "flatline"
                                               else int(min(72, max(3, end - start))),
                        "robust_z_series": None if value is None else round(abs(value - med) / series_scale, 2),
                        "network_residual_z": None if not np.isfinite(resid_series[i])
                                              else round(float(resid_series[i]), 2),
                        "pct_in_series": None if value is None or finite.size == 0
                                         else round(float((finite < value).mean()), 4),
                        "run_length": end - start,
                        "hour": int(pd.Timestamp(stamps[i]).hour),
                        "month": int(pd.Timestamp(stamps[i]).month),
                        "out_of_range": bool(value is not None and (value < lo or value > hi)),
                        **(_check_evidence(checks.get(lc[i])) if detector == "learned" and lc is not None else {}),
                        "peer_agreement": agreement.get((sensor, variable), {}).get("agreement"),
                        "peers_informative": bool(
                            agreement.get((sensor, variable), {}).get("informative", False)
                        ),
                    }
                    p = AnomalyPoint(
                        id=_point_id(sensor, variable, str(pd.Timestamp(stamps[i])), detector),
                        sensor_id=sensor,
                        variable=variable,
                        timestamp=str(pd.Timestamp(stamps[i])),
                        detector=detector,
                        value=value,
                        evidence=ev,
                        run_index=run_i,
                        run_length=end - start,
                        run_position=offset,
                    )
                    p.confidence = round(prior_confidence(p), 3)
                    p.verdict = classify(p.confidence)
                    points.append(p)
                    if len(points) >= max_points:
                        return points
    return points


def _check_evidence(check: dict | None) -> dict:
    """What a review card says about the extra check that raised a flag."""
    if not check:
        return {}
    record = check.get("track_record") or {}
    return {"check_id": check["id"], "check_name": check.get("name", ""),
            "check_description": check.get("description", ""),
            "check_rationale": check.get("rationale", ""),
            "check_author": check.get("author", ""),
            "check_precision": record.get("precision")}


def prior_confidence(p: AnomalyPoint) -> float:
    """Confidence from physics and evidence alone, before any expert input."""
    c = DETECTOR_PRIORS.get(p.detector, 0.5)
    ev = p.evidence

    if p.detector == "learned":
        # An extra check is as good as its track record on the years it was
        # designed on -- bounded, so no check is ever treated as certain.
        return float(min(0.85, max(0.3, ev.get("check_precision") or 0.5)))

    if ev.get("out_of_range"):
        c = max(c, 0.95)

    if p.detector == "flatline":
        # A stuck sensor usually freezes at a perfectly ordinary value, so how
        # far the reading is from normal says nothing about it, and neither
        # does whether its level matches the other stations. Both rules were
        # applied here before and pushed genuine stuck sensors toward
        # "probably fine". What does bear on it: did the other stations keep
        # changing during the stretch while this one sat still?
        # Compare the other stations with *themselves*: their change during
        # the stretch against how much they usually change over that long.
        change = ev.get("peer_change_during_run")
        typical = ev.get("peer_typical_change")
        if ev.get("peers_informative") and change is not None and typical:
            if change >= 0.5 * typical:
                c += 0.15          # the river moved as usual; this sensor did not
            elif change <= 0.25 * typical:
                c -= 0.15          # the whole river was unusually still
        return float(min(0.99, max(0.02, c)))

    # Departure from the local baseline is direct evidence of a fault...
    z = ev.get("robust_z_local")
    if z is not None:
        if z >= 12:
            c += 0.18
        elif z >= 6:
            c += 0.08
        elif z <= 2.5:
            c -= 0.12

    # ...but only if the neighbouring gauges disagree. A reading that moves
    # with the rest of the river is a real event, however extreme -- provided
    # the neighbours normally move with this station at all. Where they do not
    # (measured agreement below 0.4), their behaviour says nothing about this
    # reading and must not move the score in either direction.
    nz = ev.get("network_residual_z")
    if nz is not None and ev.get("peers_informative"):
        if abs(nz) <= 1.5:
            c -= 0.22
        elif abs(nz) >= 5:
            c += 0.15

    # A long stretch is a sustained condition, which for a spike detector
    # argues against a transient fault.
    if p.detector == "spike" and ev.get("run_length", 1) >= 8:
        c -= 0.12

    return float(min(0.99, max(0.02, c)))


def classify(confidence: float) -> str:
    if confidence >= AUTO_CONFIRM:
        return "definite"
    if confidence <= AUTO_DISMISS:
        return "likely_false"
    return "dubious"


# --------------------------------------------------------------------------
# Feature space, used for both active selection and label propagation
# --------------------------------------------------------------------------

FEATURES = (
    "robust_z_local",
    "robust_z_series",
    "network_residual_z",
    "pct_in_series",
    "run_length",
)


def feature_matrix(points: list[AnomalyPoint]) -> np.ndarray:
    """Standardised numeric view of the evidence, for nearest-neighbour work.

    The season is included as a point on a circle (December sits next to
    January): the same stillness means ice in winter and a fault in summer.
    """
    raw = np.zeros((len(points), len(FEATURES) + 2), dtype=float)
    for i, p in enumerate(points):
        for j, key in enumerate(FEATURES):
            v = p.evidence.get(key)
            if key == "network_residual_z" and not p.evidence.get("peers_informative"):
                v = None
            raw[i, j] = 0.0 if v is None else float(v)
        month = p.evidence.get("month")
        if month:
            raw[i, -2] = np.sin(2 * np.pi * float(month) / 12.0)
            raw[i, -1] = np.cos(2 * np.pi * float(month) / 12.0)
    raw[:, FEATURES.index("run_length")] = np.log1p(raw[:, FEATURES.index("run_length")])
    mu = raw.mean(axis=0)
    sd = raw.std(axis=0)
    sd[sd < 1e-9] = 1.0
    return (raw - mu) / sd


# --------------------------------------------------------------------------
# Active selection: which points are worth an expert's attention
# --------------------------------------------------------------------------


def select_active_batch(
    points: list[AnomalyPoint],
    budget: int = 30,
    per_series_cap: int = 4,
    diversity_hours: int = 6,
    answered: list[AnomalyPoint] | None = None,
) -> list[AnomalyPoint]:
    """Choose the points whose labels would teach the system the most.

    Expert attention is the scarce resource, so the queue is not "everything
    uncertain". Three factors combine:

      uncertainty     a point the system is already sure about teaches nothing;
                      value peaks at confidence 0.5
      representativeness a point sitting in a dense cluster of similar
                      unlabelled points teaches more than an isolated oddity,
                      because its label propagates to all its neighbours
      diversity       caps per series and per time window, so one bad gauge or
                      one storm cannot consume the whole session

    Points already settled -- by the ledger, by a rule, or by being obvious --
    are excluded before ranking.

    With `answered` (past answers, possibly none), a fourth factor applies:

      novelty         a point much like one already answered, or already in this
                      batch, is asked later, so experts are not asked the same
                      question twice
    """
    open_points = [p for p in points if not p.is_labeled and p.verdict == "dubious"]
    if not open_points:
        return []

    feats = feature_matrix(open_points)
    uncertainty = np.array(
        [1.0 - abs((p.confidence or 0.5) - 0.5) * 2.0 for p in open_points]
    )

    # Representativeness: mean distance to a sample of peers, inverted. Sampled
    # rather than exhaustive so this stays linear on large panels.
    n = len(open_points)
    rng = np.random.default_rng(0)
    sample = feats[rng.choice(n, size=min(n, 512), replace=False)]
    dist = np.linalg.norm(feats[:, None, :] - sample[None, :, :], axis=2)
    density = 1.0 / (1.0 + dist.mean(axis=1))

    score = uncertainty * (0.5 + density)

    chosen: list[AnomalyPoint] = []
    per_series: dict[tuple[str, str], int] = {}
    claimed: dict[tuple[str, str], list[pd.Timestamp]] = {}

    if answered is not None:
        return _select_novel(open_points, score, answered, budget, per_series_cap, diversity_hours)

    for idx in np.argsort(-score):
        if len(chosen) >= budget:
            break
        p = open_points[idx]
        key = (p.sensor_id, p.variable)
        if per_series.get(key, 0) >= per_series_cap:
            continue
        ts = pd.Timestamp(p.timestamp)
        near = claimed.setdefault(key, [])
        if any(abs((ts - t).total_seconds()) < diversity_hours * 3600 for t in near):
            continue
        chosen.append(p)
        per_series[key] = per_series.get(key, 0) + 1
        near.append(ts)

    return chosen


def _select_novel(open_points, score, answered, budget, per_series_cap, diversity_hours):
    """Greedy selection that discounts points like those answered or already chosen."""
    FLOOR = 0.1                 # a repeat is asked late, not never
    groups: dict[tuple[str, str], list[int]] = {}
    for i, p in enumerate(open_points):
        groups.setdefault((p.detector, p.variable), []).append(i)
    past: dict[tuple[str, str], list[AnomalyPoint]] = {}
    for q in answered:
        past.setdefault((q.detector, q.variable), []).append(q)

    # Similarity is measured as in propagation: the same kernel, in units
    # standardised over the group.
    feats, novelty = {}, np.ones(len(open_points))
    for key, idx in groups.items():
        old = past.get(key, [])
        f = feature_matrix([open_points[i] for i in idx] + old)
        feats[key] = f[: len(idx)]
        if old:
            d = np.linalg.norm(f[: len(idx), None, :] - f[len(idx) :][None, :, :], axis=2)
            novelty[idx] = 1.0 - np.exp(-0.5 * d.min(axis=1) ** 2)

    chosen: list[AnomalyPoint] = []
    per_series: dict[tuple[str, str], int] = {}
    claimed: dict[tuple[str, str], list[pd.Timestamp]] = {}
    alive = np.ones(len(open_points), dtype=bool)
    while len(chosen) < budget and alive.any():
        ranked = score * (FLOOR + (1 - FLOOR) * novelty)
        ranked[~alive] = -1.0
        i = int(np.argmax(ranked))
        alive[i] = False
        p = open_points[i]
        key = (p.sensor_id, p.variable)
        if per_series.get(key, 0) >= per_series_cap:
            continue
        ts = pd.Timestamp(p.timestamp)
        near = claimed.setdefault(key, [])
        if any(abs((ts - t).total_seconds()) < diversity_hours * 3600 for t in near):
            continue
        chosen.append(p)
        per_series[key] = per_series.get(key, 0) + 1
        near.append(ts)
        group = (p.detector, p.variable)
        idx = groups[group]
        d = np.linalg.norm(feats[group] - feats[group][idx.index(i)], axis=1)
        novelty[idx] = np.minimum(novelty[idx], 1.0 - np.exp(-0.5 * d**2))
    return chosen


def example_points(examples: list[dict]) -> list[AnomalyPoint]:
    """Past decisions from the ledger, as labelled points to learn from."""
    out = []
    for e in examples:
        p = AnomalyPoint(
            id=e["id"], sensor_id=e["sensor_id"], variable=e["variable"],
            timestamp=e.get("timestamp") or "", detector=e["detector"],
            value=e["evidence"].get("value"), evidence=dict(e["evidence"]),
        )
        p.label = "anomaly" if e["verdict"] == "confirmed" else "normal"
        p.label_source = "ledger"
        p.labeled_by = e.get("reviewer", "")
        out.append(p)
    return out


def propagate_labels(
    points: list[AnomalyPoint],
    k: int = 15,
    prior_weight: float = 1.0,
    min_labeled: int = 3,
    examples: list[dict] | None = None,
) -> dict:
    """Spread each expert label to physically similar unlabelled points.

    This is what turns a few dozen labels into a re-scoring of the whole panel,
    and what makes the system improve as more data is reviewed. For every
    unlabelled point we find its nearest human-labelled neighbours *within the
    same detector and variable* -- comparing a turbidity spike to a dissolved-
    oxygen flatline would be meaningless -- and shift its confidence toward
    what those neighbours were judged to be.

    Each point's confidence becomes a vote of its closest labelled neighbours,
    weighted by how close they are, blended with the point's own evidence-based
    confidence counted as `prior_weight` votes (1, chosen on the Logan River
    validation year over 3: precision 0.71 vs 0.64 at equal recall). A sparse or distant
    neighbourhood barely moves it; many close verdicts that agree do. (The first
    version capped every shift at a small fraction; on the Logan River record
    463 verdicts then barely changed a decision.) A propagated point is never treated
    as labelled: it can be re-ranked into a later review batch, and it never
    feeds calibration, or the system would learn from its own guesses.

    `examples` are past decisions from the ledger (`MemoryStore.labeled_examples`).
    They are what lets a *new* dataset benefit: its readings never match an old
    reading's id, but a stuck-sensor stretch this year can resemble one an
    analyst judged last year.
    """
    labeled = [p for p in points if p.is_human_labeled]
    seen = {p.id for p in points}
    past = [q for q in example_points(examples or []) if q.id not in seen]
    if len(labeled) + len(past) < min_labeled:
        return {"n_labeled": len(labeled), "n_past": len(past), "n_updated": 0,
                "skipped": "too few labels"}

    updated = 0
    by_group: dict[tuple[str, str], list[AnomalyPoint]] = {}
    for p in points + past:
        by_group.setdefault((p.detector, p.variable), []).append(p)

    for group in by_group.values():
        anchors = [p for p in group if p.is_human_labeled]
        targets = [p for p in group if not p.is_labeled]
        if len(anchors) < 2 or not targets:
            continue

        both = anchors + targets
        feats = feature_matrix(both)
        a_feats = feats[: len(anchors)]
        t_feats = feats[len(anchors) :]
        a_label = np.array([1.0 if p.label == "anomaly" else 0.0 for p in anchors])

        dist = np.linalg.norm(t_feats[:, None, :] - a_feats[None, :, :], axis=2)
        kk = min(k, len(anchors))
        nearest = np.argsort(dist, axis=1)[:, :kk]

        for i, target in enumerate(targets):
            idx = nearest[i]
            d = dist[i, idx]
            # A Gaussian kernel: a neighbour two standard units away counts for
            # little, one three away for nothing.
            w = np.exp(-0.5 * d**2)
            # Always blend from the evidence-based confidence, never from an
            # earlier posterior: the web app re-propagates after every label,
            # and compounding would let neighbours count again each time.
            prior = target.evidence.setdefault(
                "base_confidence", target.confidence if target.confidence is not None else 0.5
            )
            posterior = float((w @ a_label[idx] + prior_weight * prior) / (w.sum() + prior_weight))
            if abs(posterior - prior) < 0.01:
                continue
            target.confidence = float(min(0.99, max(0.02, posterior)))
            target.verdict = classify(target.confidence)
            target.label_source = "propagated"
            updated += 1

    return {"n_labeled": len(labeled), "n_past": len(past), "n_updated": updated}


def summarize_points(points: list[AnomalyPoint]) -> dict:
    by_detector: dict[str, int] = {}
    by_verdict: dict[str, int] = {}
    for p in points:
        by_detector[p.detector] = by_detector.get(p.detector, 0) + 1
        by_verdict[p.verdict or "?"] = by_verdict.get(p.verdict or "?", 0) + 1
    return {
        "n_points": len(points),
        "n_labeled": sum(1 for p in points if p.is_labeled),
        "n_human_labeled": sum(1 for p in points if p.is_human_labeled),
        "n_stretch_applied": sum(1 for p in points if p.label_source == "stretch"),
        "by_detector": by_detector,
        "by_verdict": by_verdict,
    }


# --------------------------------------------------------------------------
# Segment-level findings (calibration drift), reviewed once per segment
# --------------------------------------------------------------------------


@dataclass
class SeriesAdjustment:
    """A calibration finding covering a contiguous segment of one series.

    Deliberately NOT an anomaly point. The question it asks -- "did this
    instrument's baseline shift here?" -- is answered once for the whole
    segment, and the answer is an engineering fact about the sensor rather than
    a judgement about any individual reading.
    """

    id: str
    sensor_id: str
    variable: str
    detector: str
    start: str
    end: str
    n_points: int
    evidence: dict = field(default_factory=dict)
    confidence: float | None = None
    explanation: str = ""

    label: str | None = None             # "adjust" | "leave"
    label_reason: str = ""
    labeled_by: str = ""
    labeled_at: str = ""
    label_source: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def is_labeled(self) -> bool:
        return self.label is not None

    def summary_line(self) -> str:
        days = self.n_points / 24.0
        return (
            f"{self.sensor_id}/{self.variable} {self.detector}: "
            f"{self.start[:10]} to {self.end[:10]} ({days:.0f} days)"
        )


def extract_adjustments(session: CleaningSession) -> list[SeriesAdjustment]:
    """Collect segment-level calibration findings, one per affected stretch."""
    df = session.frame
    present = [c for c in SEGMENT_FLAGS if c in df.columns]
    if not present:
        return []

    col = ORIGINAL_VALUE if ORIGINAL_VALUE in df.columns else "value"
    residuals = _network_residual(df, col)
    out: list[SeriesAdjustment] = []

    for (sensor, variable), pos in session.groups():
        block = df.iloc[pos]
        stamps = block["timestamp"].to_numpy()
        values = block[col].to_numpy(dtype=float)
        resid_frame = residuals.get(variable)
        resid = (
            resid_frame[sensor].reindex(pd.DatetimeIndex(stamps)).to_numpy()
            if resid_frame is not None and sensor in resid_frame.columns
            else np.full(len(stamps), np.nan)
        )

        for flag_col in present:
            detector = SEGMENT_FLAGS[flag_col]
            mask = block[flag_col].to_numpy(dtype=bool)
            for start, end in _runs(mask):
                seg_vals = values[start:end]
                seg_res = resid[start:end]
                before = resid[max(0, start - 720) : start]
                ev = {
                    "n_points": end - start,
                    "days": round((end - start) / 24.0, 1),
                    "mean_value": None if not np.isfinite(seg_vals).any()
                                  else round(float(np.nanmean(seg_vals)), 3),
                    "peer_offset_z": None if not np.isfinite(seg_res).any()
                                     else round(float(np.nanmedian(seg_res)), 2),
                    "peer_offset_before": None if not np.isfinite(before).any()
                                          else round(float(np.nanmedian(before)), 2),
                }
                # A genuine calibration shift shows a step in the peer offset:
                # the sensor agreed with its neighbours, then stopped.
                shift = None
                if ev["peer_offset_z"] is not None and ev["peer_offset_before"] is not None:
                    shift = abs(ev["peer_offset_z"] - ev["peer_offset_before"])
                    ev["peer_offset_shift"] = round(shift, 2)
                conf = 0.5
                if shift is not None:
                    conf = 0.35 + min(0.55, shift / 8.0)
                out.append(
                    SeriesAdjustment(
                        id=_point_id(sensor, variable, str(pd.Timestamp(stamps[start])), detector),
                        sensor_id=sensor,
                        variable=variable,
                        detector=detector,
                        start=str(pd.Timestamp(stamps[start])),
                        end=str(pd.Timestamp(stamps[end - 1])),
                        n_points=end - start,
                        evidence=ev,
                        confidence=round(float(min(0.95, max(0.05, conf))), 3),
                    )
                )
    return out
