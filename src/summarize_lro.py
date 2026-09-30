"""Summarise Logan River runs: test results with spread across repeats, and cost.

Runs of the same configuration are grouped and reported as mean and range, so a
difference between configurations can be read against run-to-run variation.
LLM output varies between runs even with identical inputs; one run per
configuration cannot show whether an improvement is real.

Usage:
    python src/summarize_lro.py "no LLM=nollm-pw1" \\
        "Opus 5.5=opus-v2,opus-v2-r2,opus-v2-r3" "Sonnet 5.5=sonnet-v2"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

# USD per million tokens (input, output), platform.claude.com pricing, Sept 2026.
PRICES = {
    "claude-opus-5-5": (4.0, 20.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-haiku-4-5-20251001": (1.0, 5.0),
}
METRICS = ("precision", "recall", "f1", "fp", "needs_review")
SPLITS = {"test_later_year": "2019, same sites", "test_new_site": "Blacksmith Fork, unseen"}


def fmt(values: list[float], metric: str) -> str:
    v = np.array(values, dtype=float)
    digits = 0 if metric in ("fp", "needs_review") else 3
    mean = f"{v.mean():,.{digits}f}"
    if len(v) == 1:
        return mean
    return f"{mean} ({v.min():,.{digits}f}-{v.max():,.{digits}f})"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", nargs="+", help='"Label=tag1,tag2,..."')
    parser.add_argument("--runs", default="runs/lro")
    args = parser.parse_args()

    groups = []
    for g in args.groups:
        label, tags = g.split("=", 1)
        logs = [json.loads((Path(args.runs) / t / "results.json").read_text()) for t in tags.split(",")]
        groups.append((label, logs))

    header = "| Test set | Configuration | runs | " + " | ".join(METRICS) + " |"
    print(header)
    print("|" + "---|" * (len(METRICS) + 3))
    for split, name in SPLITS.items():
        base = groups[0][1][0]["test"][split]["no_memory"]
        print(f"| {name} | no memory | 1 | " + " | ".join(fmt([base[m]], m) for m in METRICS) + " |")
        for label, logs in groups:
            tested = [log["test"][split]["learned"] for log in logs if "test" in log]
            if tested:
                print(f"| | {label} | {len(tested)} | "
                      + " | ".join(fmt([t[m] for t in tested], m) for m in METRICS) + " |")

    print("\nValidation (2018) after the last round:")
    for label, logs in groups:
        vals = [log["rounds"][-1]["validation"] for log in logs]
        print(f"  {label:<14} " + "  ".join(f"{m} {fmt([v[m] for v in vals], m)}" for m in METRICS))

    print("\nLLM cost:")
    total = 0.0
    for label, logs in groups:
        for log in logs:
            usage = log.get("llm_usage")
            if not usage:
                continue
            p_in, p_out = PRICES.get(log["config"]["model"], (float("nan"),) * 2)
            cost = usage["input_tokens"] / 1e6 * p_in + usage["output_tokens"] / 1e6 * p_out
            total += cost
            print(f"  {log['config']['tag']:<12} {usage['calls']} calls, "
                  f"{usage['input_tokens']:,} in / {usage['output_tokens']:,} out -> ${cost:.2f}")
    print(f"  total ${total:.2f}")


if __name__ == "__main__":
    main()
