"""Agreement with the technician's answer key.

What the experiments measure, and what the application shows when a dataset
ships its answer key. A reading counts as caught when the product ends up
treating it as a fault: settled as one, or left with confidence of at least
0.5. Scored per hour against the technician's qualifier codes (lro_load.py).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DECIDE_AT = 0.5


def decided_anomaly(p) -> bool:
    if p.label in ("anomaly", "normal"):
        return p.label == "anomaly"
    return (p.confidence or 0.0) >= DECIDE_AT


def score(points, truth: pd.DataFrame) -> dict:
    """Hour-level agreement with the technician, plus what it would cost a person."""
    decided: dict[tuple, bool] = {}
    for p in points:
        cell = (pd.Timestamp(p.timestamp), p.sensor_id, p.variable)
        decided[cell] = decided.get(cell, False) or decided_anomaly(p)

    key = truth[truth["label"].isin(["anomaly", "clean"])]
    cells = list(zip(key["timestamp"], key["sensor_id"], key["variable"]))
    y = (key["label"] == "anomaly").to_numpy()
    pred = np.array([decided.get(c, False) for c in cells])
    flagged = np.array([c in decided for c in cells])

    tp, fp, fn = int((pred & y).sum()), int((pred & ~y).sum()), int((~pred & y).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    open_points = [p for p in points if p.label is None and p.verdict == "dubious"]
    by_var = (
        pd.DataFrame({"variable": key["variable"].to_numpy(), "hit": pred, "y": y})
        .query("y").groupby("variable")["hit"].mean().round(3).to_dict()
    )
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "tp": tp, "fp": fp, "fn": fn,
        "flag_recall": round(float((flagged & y).sum() / max(1, y.sum())), 4),
        "n_flagged_points": len(points),
        "needs_review": len(open_points),
        "recall_by_variable": by_var,
    }
