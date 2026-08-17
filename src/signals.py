"""Clean air-quality signal generation.

Produces physically plausible pollutant and meteorology time series for a
network of sensors. Everything here is the *ground truth* -- no defects are
introduced in this module. Defect injection lives in `defects.py`.

Design notes on realism (these matter for reviewer credibility):
  * PM2.5 carries a winter-high seasonal cycle (heating + inversions), a
    twin-peaked diurnal traffic cycle, AR(1) persistence, and multi-day
    episodic pollution events drawn from a heavy-tailed distribution.
  * PM10 is generated *from* PM2.5 (they are physically nested: PM2.5 is a
    subset of PM10) plus an independent coarse-dust component.
  * NO2 is traffic-driven; O3 is photochemical and anticorrelated with NO2
    via titration, with a summer-high seasonal cycle.
  * Relative humidity is anticorrelated with temperature.
Sensors differ in siting (urban/suburban/background), which scales their
pollutant baselines, so the network is heterogeneous rather than copies.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# Domain priors (variables, units, ranges, detection limits) live in
# `domain.py` so the generator, the defect injector, and the cleaning tools all
# share one definition without depending on each other. Re-exported here for
# backwards compatibility with existing imports.
from domain import (  # noqa: F401
    DETECTION_LIMITS,
    METEOROLOGY,
    POLLUTANTS,
    UNITS,
    VALID_RANGES,
    VARIABLES,
)


@dataclass(frozen=True)
class SensorSpec:
    """One physical sensor in the network."""

    sensor_id: str
    site_type: str          # urban | suburban | background
    pollution_scale: float  # multiplies pollutant baselines
    latitude: float
    longitude: float


# A small heterogeneous network. Background sites see much cleaner air than
# roadside urban sites, which is what makes cross-sensor comparison a useful
# cleaning signal (a drifting sensor breaks rank against its neighbours).
DEFAULT_NETWORK: tuple[SensorSpec, ...] = (
    SensorSpec("URB001", "urban", 1.45, 41.8781, -87.6298),
    SensorSpec("URB002", "urban", 1.30, 41.8850, -87.6220),
    SensorSpec("SUB001", "suburban", 1.00, 41.9450, -87.6890),
    SensorSpec("SUB002", "suburban", 0.92, 41.9100, -87.7400),
    SensorSpec("BKG001", "background", 0.65, 42.0500, -87.8200),
    SensorSpec("BKG002", "background", 0.58, 42.1100, -87.9000),
)


@dataclass
class SignalConfig:
    """Controls the shape and size of the generated clean dataset."""

    start: str = "2024-01-01 00:00"
    end: str = "2024-12-31 23:00"
    freq: str = "h"
    network: tuple[SensorSpec, ...] = field(default_factory=lambda: DEFAULT_NETWORK)
    seed: int = 20240719


def _ar1(n: int, rho: float, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """AR(1) noise: pollution is persistent, not independent hour to hour."""
    noise = np.empty(n)
    noise[0] = rng.normal(0.0, sigma / np.sqrt(1.0 - rho**2))
    innovations = rng.normal(0.0, sigma, size=n)
    for i in range(1, n):
        noise[i] = rho * noise[i - 1] + innovations[i]
    return noise


def _pollution_events(
    index: pd.DatetimeIndex, rng: np.random.Generator
) -> np.ndarray:
    """Multi-day regional haze episodes with smooth rise and decay.

    These are the reason naive outlier detection fails on air-quality data: a
    genuine 4-day pollution episode looks like a huge anomaly but must be
    preserved. The agent has to distinguish these from sensor faults.
    """
    n = len(index)
    events = np.zeros(n)
    # Roughly one episode every three weeks.
    n_events = max(1, int(len(index) / (24 * 21)))
    for _ in range(n_events):
        start = rng.integers(0, n)
        duration = int(rng.integers(24, 24 * 5))  # 1 to 5 days
        peak = rng.lognormal(mean=2.6, sigma=0.55)  # heavy tail
        end = min(n, start + duration)
        span = end - start
        if span <= 0:
            continue
        # Smooth rise-and-fall envelope (half sine).
        shape = np.sin(np.linspace(0.0, np.pi, span))
        events[start:end] += peak * shape
    return events


def _soft_floor(x: np.ndarray, floor: float, scale: float = 1.5) -> np.ndarray:
    """Smoothly bound a series below without stacking values on the bound.

    Hard-clipping negatives to zero produces runs of *exactly* 0.0, which is
    both physically wrong (real sensors report small positive noise near the
    detection limit) and actively harmful here: those flat runs are
    indistinguishable from an injected `flatline` defect and would inflate
    false positives when scoring the agent. A softplus keeps the series
    positive while preserving variance near the floor.
    """
    return floor + scale * np.log1p(np.exp((x - floor) / scale))


def _soft_ceiling(x: np.ndarray, ceiling: float, scale: float = 1.5) -> np.ndarray:
    """Smoothly bound a series above -- mirror of `_soft_floor`.

    Needed for relative humidity, which saturates near 100%. Hard-clipping to
    exactly 100.0 creates flat runs at the bound that masquerade as stuck-sensor
    flatlines; a soft ceiling keeps values just under saturation with realistic
    jitter instead.
    """
    return ceiling - scale * np.log1p(np.exp((ceiling - x) / scale))


def _diurnal(hours: np.ndarray, peaks: tuple[float, ...], width: float) -> np.ndarray:
    """Sum of Gaussian bumps at given hours-of-day, wrapping at midnight."""
    out = np.zeros_like(hours, dtype=float)
    for peak_hour in peaks:
        delta = np.minimum(
            np.abs(hours - peak_hour), 24.0 - np.abs(hours - peak_hour)
        )
        out += np.exp(-0.5 * (delta / width) ** 2)
    return out


def generate_clean(config: SignalConfig | None = None) -> pd.DataFrame:
    """Generate the defect-free ground-truth panel.

    Returns a tidy long-format frame with one row per (timestamp, sensor,
    variable) and the true value. Long format keeps the defect log simple to
    join against and matches how sensor networks actually publish data.
    """
    config = config or SignalConfig()
    rng = np.random.default_rng(config.seed)
    index = pd.date_range(config.start, config.end, freq=config.freq)

    n = len(index)
    hours = index.hour.to_numpy().astype(float)
    doy = index.dayofyear.to_numpy().astype(float)
    dow = index.dayofweek.to_numpy()

    # Seasonal phases. Winter-high for primary pollutants, summer-high for O3.
    winter = np.cos(2 * np.pi * (doy - 15.0) / 365.25)
    summer = -winter
    # Weekday traffic is ~35% heavier than weekend.
    weekday = np.where(dow < 5, 1.0, 0.65)

    frames = []
    for sensor in config.network:
        scale = sensor.pollution_scale

        # --- Meteorology (shared regional weather, slight per-sensor jitter) ---
        temperature = (
            12.0
            + 13.0 * summer                                   # seasonal swing
            + 5.5 * _diurnal(hours, (15.0,), 4.5)             # afternoon max
            + _ar1(n, 0.92, 1.4, rng)
            + rng.normal(0.0, 0.3)                            # site offset
        )
        # RH anticorrelated with temperature. Softly saturated near 100% so it
        # never pins at exactly 100 (which would look like a stuck sensor).
        humidity = (
            70.0
            - 1.15 * (temperature - temperature.mean())
            + _ar1(n, 0.88, 4.0, rng)
        )
        humidity = _soft_ceiling(humidity, 99.0)

        # --- PM2.5: the headline variable ---
        pm25_base = 11.0 * scale
        pm25 = (
            pm25_base
            + 5.0 * scale * winter                              # heating season
            + 3.4 * scale * weekday * _diurnal(hours, (7.5, 18.5), 2.2)
            + _pollution_events(index, rng) * scale * 0.55
            + _ar1(n, 0.90, 2.6 * scale, rng)
        )
        # Humid conditions promote secondary aerosol formation.
        pm25 += 0.045 * np.clip(humidity - 60.0, 0.0, None) * scale

        # --- PM10: physically contains PM2.5, plus coarse dust ---
        coarse = (
            7.0 * scale
            + 4.0 * scale * summer                              # dry-season dust
            + np.clip(_ar1(n, 0.85, 3.2 * scale, rng), 0.0, None)
        )
        pm10 = pm25 * rng.uniform(1.05, 1.15) + coarse

        # --- NO2: traffic-dominated, sharp rush-hour peaks ---
        no2 = (
            9.0 * scale
            + 4.0 * scale * winter
            + 9.5 * scale * weekday * _diurnal(hours, (8.0, 19.0), 1.9)
            + _ar1(n, 0.86, 2.2 * scale, rng)
        )

        # --- O3: photochemical, summer/afternoon high, NO2 titration ---
        # Baseline and titration strength are set so winter urban O3 settles
        # around 10-15 ppb rather than collapsing to the floor.
        o3 = (
            22.0
            + 12.0 * summer
            + 13.0 * _diurnal(hours, (14.5,), 3.6) * np.clip(summer + 1.3, 0.0, None)
            - 0.30 * no2                                        # titration
            + _ar1(n, 0.84, 3.0, rng)
        )

        values = {
            "pm25": pm25,
            "pm10": pm10,
            "no2": no2,
            "o3": o3,
            "temperature": temperature,
            "humidity": humidity,
        }

        for variable, series in values.items():
            low, high = VALID_RANGES[variable]
            if variable in DETECTION_LIMITS:
                # Pollutants get a smooth positive floor near the sensor's
                # detection limit; meteorology is clipped conventionally.
                series = _soft_floor(series, DETECTION_LIMITS[variable])
            frames.append(
                pd.DataFrame(
                    {
                        "timestamp": index,
                        "sensor_id": sensor.sensor_id,
                        "site_type": sensor.site_type,
                        "variable": variable,
                        "value": np.clip(series, low, high),
                    }
                )
            )

    clean = pd.concat(frames, ignore_index=True)
    return clean.sort_values(["sensor_id", "variable", "timestamp"]).reset_index(
        drop=True
    )
