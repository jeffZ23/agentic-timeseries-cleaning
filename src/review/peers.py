"""Is the rest of the network actually evidence about this station?

Cross-station comparison is the strongest evidence the system has *when the
stations share a signal*: a reading that departs from its own history and from
every neighbour is a fault, one that moves with the network is a real event.
But it is only evidence if the neighbours usually move together with this
station, and that has to be measured, not assumed.

On the real Illinois River it mostly does not hold. The five gauges are 30-320
km apart and major tributaries join between them, so downstream turbidity,
conductance, stage and dissolved oxygen are driven largely by local inflows.
Measured agreement with the peer median is 0.65-0.77 for water temperature
(weather reaches every station at once) and 0.03-0.37 for everything else.
Treating an uninformative peer median as evidence produced review cards that
told analysts "the other gauges moved the same way, so this is a real event"
with nothing behind it -- and discounted genuine faults on the same basis.

So every use of network evidence is gated on a measured agreement score.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Agreement at or above this means the peer median tracks this station closely
# enough to count as evidence. Below it the comparison is shown for context
# only and plays no part in scoring.
INFORMATIVE = 0.4


def peer_agreement(
    df: pd.DataFrame, col: str = "value", horizon: int = 24
) -> dict[tuple[str, str], dict]:
    """Agreement between each station and the median of its peers, per variable.

    Measured on day-scale changes: readings smoothed over 24 hours, then the
    change from one day to the next. Hourly changes are dominated by sensor
    noise, and raw levels differ between stations for legitimate reasons
    (datum, dilution, position), so neither says whether stations share a
    signal. Day-over-day change does.

    `horizon` sets the timescale in hours: 24 compares day-scale changes, 1
    compares hour-to-hour changes (which only carry a shared signal where a
    common daily cycle dominates sensor noise, as for water temperature).

    Returns {(sensor, variable): {"agreement", "informative", "peers"}}.
    """
    out: dict[tuple[str, str], dict] = {}
    for variable, block in df.groupby("variable"):
        wide = block.pivot_table(
            index="timestamp", columns="sensor_id", values=col, aggfunc="median"
        ).sort_index()
        smooth = wide.interpolate(limit=6)
        if horizon > 1:
            smooth = smooth.rolling(horizon, center=True, min_periods=max(1, horizon // 2)).mean()
        for sensor in wide.columns:
            peers = [c for c in wide.columns if c != sensor]
            if not peers:
                out[(sensor, variable)] = {"agreement": None, "informative": False, "peers": []}
                continue
            a = smooth[sensor].diff(horizon)
            b = smooth[peers].median(axis=1).diff(horizon)
            ok = a.notna() & b.notna()
            r = float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 200 else None
            if r is not None and not np.isfinite(r):
                r = None
            out[(sensor, variable)] = {
                "agreement": None if r is None else round(r, 3),
                "informative": r is not None and r >= INFORMATIVE,
                "peers": peers,
            }
    return out
