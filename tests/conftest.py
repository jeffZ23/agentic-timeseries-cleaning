"""Shared fixtures: small synthetic panels where the right answer is known.

These are the per-section golden sets. Each builder constructs a tiny network
(a few sensors, a few days, hourly) from a smooth deterministic signal and then
injects exactly one thing, so a test can assert precisely which cells a tool
should and should not touch. Nothing here calls a model.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# These golden sets are air-quality panels (pm25, sentinel -999); pin the
# domain so they do not silently run against the hydrology defaults.
os.environ.setdefault("ENVCLEAN_DOMAIN", "air_quality")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tools.session import CleaningSession  # noqa: E402

SENSORS = ["S1", "S2", "S3", "S4"]
HOURS = 24 * 10


def smooth_panel(variable: str = "pm25", base: float = 12.0, seed: int = 0, hours: int = HOURS) -> pd.DataFrame:
    """Four sensors sharing one diurnal signal, plus tiny independent noise.

    Deterministic and gentle on purpose: the only excursions that exist are the
    ones a test injects, so a detector firing anywhere else is a real false
    positive rather than an artifact of the fixture.
    """
    rng = np.random.default_rng(seed)
    t = pd.date_range("2024-06-01", periods=hours, freq="h")
    hour_of_day = t.hour.to_numpy()
    shared = base + 3.0 * np.sin(2 * np.pi * (hour_of_day - 6) / 24)
    frames = []
    for i, s in enumerate(SENSORS):
        values = shared * (1.0 + 0.05 * i) + rng.normal(0, 0.25, hours)
        frames.append(
            pd.DataFrame(
                {
                    "timestamp": t,
                    "sensor_id": s,
                    "site_type": "urban",
                    "variable": variable,
                    "value": values,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def cell_mask(df: pd.DataFrame, sensor: str, start: str, end: str) -> np.ndarray:
    ts = df["timestamp"]
    return (
        (df["sensor_id"] == sensor)
        & (ts >= pd.Timestamp(start))
        & (ts <= pd.Timestamp(end))
    ).to_numpy()


@pytest.fixture
def session_factory():
    def make(df: pd.DataFrame) -> CleaningSession:
        return CleaningSession(frame=df.copy())

    return make
