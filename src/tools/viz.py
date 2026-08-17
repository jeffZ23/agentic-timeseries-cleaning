"""visualize -- diagnostic plots the agent can request.

Renders before/after views of a chosen series, colour-coding what each cleaning
step did (flags carried on the session), and returns the saved path plus a
compact description the agent can fold into its report. Writes files rather than
returning image bytes, keeping the model context small.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from tools.session import ORIGINAL_VALUE, CleaningSession, timed

_FLAG_STYLE = {
    "flag_sentinel": ("sentinel code", "tab:purple"),
    "flag_impossible": ("out of range", "tab:red"),
    "flag_spike": ("spike", "tab:orange"),
    "flag_flatline": ("flatline", "tab:brown"),
    "flag_drift_corrected": ("drift corrected", "tab:cyan"),
    "flag_imputed": ("imputed", "tab:green"),
}


@timed
def visualize(
    session: CleaningSession,
    sensor_id: str,
    variable: str,
    out_dir: str = "figures",
    start: str | None = None,
    end: str | None = None,
) -> dict:
    """Plot original vs cleaned for one series, annotating each defect action.

    Args:
        sensor_id, variable: which series to draw.
        out_dir: directory for the PNG.
        start, end: optional ISO date bounds to zoom in on a window.

    Returns the file path and per-flag counts shown, so the agent knows what the
    figure demonstrates without seeing the pixels.
    """
    df = session.frame
    block = df[(df["sensor_id"] == sensor_id) & (df["variable"] == variable)].copy()
    block = block.sort_values("timestamp")
    if start:
        block = block[block["timestamp"] >= pd.Timestamp(start)]
    if end:
        block = block[block["timestamp"] <= pd.Timestamp(end)]
    if block.empty:
        return {"error": f"no data for {sensor_id}/{variable}", "path": None}

    fig, ax = plt.subplots(figsize=(13, 5))
    if ORIGINAL_VALUE in block.columns:
        ax.plot(
            block["timestamp"], block[ORIGINAL_VALUE],
            color="0.75", lw=0.8, label="original", zorder=1,
        )
    ax.plot(
        block["timestamp"], block["value"],
        color="tab:blue", lw=1.0, label="cleaned", zorder=2,
    )

    shown = {}
    for flag, (label, color) in _FLAG_STYLE.items():
        if flag not in block.columns:
            continue
        pts = block[block[flag]]
        if pts.empty:
            continue
        y = pts[ORIGINAL_VALUE] if ORIGINAL_VALUE in pts.columns else pts["value"]
        ax.scatter(pts["timestamp"], y, s=14, color=color, label=label, zorder=3)
        shown[label] = int(len(pts))

    ax.set_title(f"{sensor_id} / {variable}: original vs cleaned")
    ax.set_ylabel(variable)
    ax.legend(loc="upper right", fontsize=8, ncols=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    fname = out_path / f"clean_{sensor_id}_{variable}.png"
    fig.savefig(fname, dpi=130)
    plt.close(fig)

    return {"path": str(fname), "actions_shown": shown, "n_points": int(len(block))}
