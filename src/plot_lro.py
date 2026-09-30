"""Learning curves for Logan River runs: how the product improves with labels.

Usage:
    python src/plot_lro.py nollm-final opus-pw1 --out runs/lro/learning_curve.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PANELS = (
    ("precision", "Precision (share of its fault calls that are right)"),
    ("recall", "Recall (share of technician-marked hours it catches)"),
    ("needs_review", "Readings still needing a person"),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs="+")
    parser.add_argument("--runs", default="runs/lro")
    parser.add_argument("--out", default="runs/lro/learning_curve.png")
    parser.add_argument("--names", nargs="*", help="legend label per tag, in order")
    args = parser.parse_args()

    fig, axes = plt.subplots(1, len(PANELS), figsize=(15, 4.2))
    names = args.names or args.tags
    for tag, name in zip(args.tags, names):
        log = json.loads((Path(args.runs) / tag / "results.json").read_text())
        labels = [r["labels_total"] for r in log["rounds"]]
        for ax, (metric, title) in zip(axes, PANELS):
            ax.plot(labels, [r["validation"][metric] for r in log["rounds"]],
                    marker="o", markersize=3, label=name)
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("Analyst labels given (30 per quarter)")
            ax.grid(alpha=0.3)
            if metric != "needs_review":
                ax.set_ylim(0, 1)  # a zoomed axis would dramatise small changes
    axes[0].legend(fontsize=8)
    fig.suptitle("Logan River, scored on 2018 (validation) after each quarter of learning", fontsize=11)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
