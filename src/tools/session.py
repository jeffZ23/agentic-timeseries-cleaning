"""Shared mutable state for a cleaning run.

The agent never handles the data frame directly. Instead every tool reads and
writes a `CleaningSession`, which owns:

  * `frame`   the working panel (long format: timestamp, sensor_id, variable,
              value, plus tool-added flag columns)
  * `log`     an ordered record of every tool invocation and its summary, which
              becomes the agent's audit trail and the paper's provenance record
  * flag columns that tools add to mark suspect/repaired cells without deleting
    data, so decisions remain reversible and inspectable

Keeping data out of the model context (the agent sees only summaries) is what
makes the approach scale to real archives.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import pandas as pd

# Standard columns tools may add. Flags mark *why* a cell is suspect; `value`
# is only ever changed by repair tools, which first copy the original aside.
FLAG_PREFIX = "flag_"
ORIGINAL_VALUE = "value_original"


@dataclass
class ActionRecord:
    """One tool invocation, for the audit trail."""

    step: int
    tool: str
    params: dict
    summary: dict
    seconds: float


@dataclass
class CleaningSession:
    """Working state threaded through every tool call."""

    frame: pd.DataFrame
    log: list[ActionRecord] = field(default_factory=list)
    _step: int = 0
    # Optional per-series detector overrides derived from expert memory. Tools
    # consult it if present; the agent never sees it. This is how prior human
    # judgement changes what gets flagged, not just what gets filtered after.
    policy: object | None = None
    # Per (sensor, variable): does the rest of the network track this station?
    # Filled by point extraction; read by the interface.
    peer_info: dict | None = None

    def detector_params(self, detector: str, sensor_id: str, variable: str, **defaults) -> dict:
        """Effective parameters for one series, honouring any memory override."""
        if self.policy is None:
            return dict(defaults)
        return self.policy.params(detector, sensor_id, variable, defaults)

    @classmethod
    def from_csv(cls, path: str) -> "CleaningSession":
        frame = pd.read_csv(path, parse_dates=["timestamp"], dtype={"sensor_id": str})
        return cls(frame=frame)

    # -- flag management -----------------------------------------------------

    def ensure_flag(self, name: str) -> str:
        """Create a boolean flag column if absent; return its full name."""
        col = name if name.startswith(FLAG_PREFIX) else FLAG_PREFIX + name
        if col not in self.frame.columns:
            self.frame[col] = False
        return col

    def flag_columns(self) -> list[str]:
        return [c for c in self.frame.columns if c.startswith(FLAG_PREFIX)]

    def preserve_original(self) -> None:
        """Snapshot the raw values once, before any repair overwrites them."""
        if ORIGINAL_VALUE not in self.frame.columns:
            self.frame[ORIGINAL_VALUE] = self.frame["value"].to_numpy(copy=True)

    # -- audit trail ---------------------------------------------------------

    def record(self, tool: str, params: dict, summary: dict, seconds: float) -> dict:
        self._step += 1
        self.log.append(
            ActionRecord(self._step, tool, dict(params), dict(summary), seconds)
        )
        return {"step": self._step, "tool": tool, **summary}

    def history(self) -> list[dict]:
        return [
            {
                "step": r.step,
                "tool": r.tool,
                "params": r.params,
                "summary": r.summary,
                "seconds": round(r.seconds, 3),
            }
            for r in self.log
        ]

    # -- outputs -------------------------------------------------------------

    def clean_frame(self) -> pd.DataFrame:
        """The cleaned panel with helper columns stripped, ready to score/export."""
        drop = self.flag_columns() + [ORIGINAL_VALUE, "spike_z", "spike_local_median"]
        cols = [c for c in self.frame.columns if c not in drop]
        return self.frame[cols].copy()

    def groups(self):
        """Iterate (sensor_id, variable) sub-frames in time order.

        Returns the positional index into `self.frame` alongside each block so
        tools can write results straight back without an align step.
        """
        for key, idx in self.frame.groupby(
            ["sensor_id", "variable"], sort=False
        ).indices.items():
            order = self.frame.iloc[idx]["timestamp"].argsort().to_numpy()
            yield key, idx[order]


def timed(fn):
    """Wrap a tool so it is timed and auto-logged to the session.

    Tools take `(session, ...)` and return a summary dict; the wrapper records
    the call and returns the summary augmented with step/tool metadata.
    """

    def wrapper(session: "CleaningSession", *args, **kwargs):
        start = time.perf_counter()
        summary = fn(session, *args, **kwargs)
        elapsed = time.perf_counter() - start
        params = {**{f"arg{i}": a for i, a in enumerate(args)}, **kwargs}
        return session.record(fn.__name__, params, summary, elapsed)

    wrapper.__name__ = fn.__name__
    wrapper.__doc__ = fn.__doc__
    wrapper.__wrapped__ = fn
    return wrapper
