"""A simulated analyst who answers from a real technician's record.

The Logan River record says, for every reading, what a trained technician did
with it (see lro_load.py). This reviewer looks a flagged reading up there and
answers the way an analyst using the review screen would: a verdict, plus a
reason in plain words. The reason carries what the technician actually did --
removed the reading, replaced it with another value, or marked it but kept it
-- and their qualifier code, so the rule-writing step learns from the real
decision rather than from a template.

It answers only when the record is unambiguous. An hour in which the
technician marked some readings but not most ("mixed"), or which they never
processed ("unlabeled"), gets no answer, as a person would skip a reading they
could not judge.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from domain import UNITS


def _code(c) -> str:
    try:
        return str(int(float(c)))
    except (TypeError, ValueError):
        return "?"


def _num(x: float) -> str:
    return f"{x:.3g}" if abs(x) < 1000 else f"{x:,.0f}"


class TechnicianReviewer:
    """Answers verdicts on flagged readings from the technician's answer key."""

    def __init__(self, truth: pd.DataFrame, name: str = "technician") -> None:
        self.name = name
        key = truth.copy()
        key["timestamp"] = pd.to_datetime(key["timestamp"]).astype(str)
        self._key = key.set_index(["timestamp", "sensor_id", "variable"]).sort_index()

    def lookup(self, point) -> pd.Series | None:
        try:
            row = self._key.loc[(str(pd.Timestamp(point.timestamp)), point.sensor_id, point.variable)]
        except KeyError:
            return None
        return row.iloc[0] if isinstance(row, pd.DataFrame) else row

    def answer(self, point) -> tuple[str, str] | None:
        """("anomaly" | "normal", reason), or None when the record cannot say."""
        row = self.lookup(point)
        if row is None or row["label"] not in ("anomaly", "clean"):
            return None
        unit = UNITS.get(point.variable, "")
        raw, cor = row["raw"], row["corrected"]

        if row["label"] == "anomaly":
            code = _code(row["code"])
            if row["action"] == "deleted" or not np.isfinite(cor):
                return "anomaly", (
                    f"Technician marked this reading (qualifier {code}) and "
                    "removed it from the record."
                )
            if row["action"] == "replaced" and np.isfinite(raw):
                return "anomaly", (
                    f"Technician marked this reading (qualifier {code}) and replaced "
                    f"{_num(raw)} with {_num(cor)} {unit}."
                )
            return "anomaly", (
                f"Technician marked this reading (qualifier {code}) but kept the value."
            )

        if np.isfinite(raw) and np.isfinite(cor) and not np.isclose(raw, cor, atol=1e-6):
            return "normal", (
                "Technician accepted this reading; only a calibration adjustment of "
                f"{cor - raw:+.3g} {unit} was applied."
            )
        return "normal", "Technician accepted this reading unchanged."
