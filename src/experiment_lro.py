"""A complete development cycle on real data with a real answer key.

The system meets the Logan River record one quarter at a time, as an agency
would receive it:

  for each quarter of the learning years (2014-2017):
      scan      detect with everything learned so far
      ask       the readings whose answers would teach the most go to the
                analyst -- simulated from the technician's record
      remember  verdicts go into the ledger together with their evidence
      distill   an LLM turns the verdicts into rules (optional; uses the API)
      check     the product as it now stands is scored on 2018

Finally it is scored once on the test data -- 2019, and every year of a site
it never saw -- with no memory (where it started) and with everything it
learned. The test data plays no part in any decision before that.

A reading counts as caught when the product ends up treating it as a fault:
settled as one, or left with confidence of at least 0.5. The answer key is the
technician's qualifier codes (see lro_load.py).

Usage:
    python src/experiment_lro.py --tag nollm --no-llm
    python src/experiment_lro.py --tag opus --model claude-opus-5-5 --final-test
"""

from __future__ import annotations

import os

os.environ["ENVCLEAN_DOMAIN"] = "lro"  # before anything imports the domain

import argparse  # noqa: E402
import datetime as _dt  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from review.distill import distill_points  # noqa: E402
from review.knowledge import KnowledgeBase  # noqa: E402
from review.loop import scan  # noqa: E402
from review.memory import MemoryStore  # noqa: E402
from review.points import select_active_batch  # noqa: E402
from review.technician import TechnicianReviewer  # noqa: E402
from tools.session import CleaningSession  # noqa: E402

KEY = ["timestamp", "sensor_id", "variable"]
DECIDE_AT = 0.5


def load_split(data: Path, name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    readings = pd.read_csv(data / name / "dirty.csv", parse_dates=["timestamp"])
    truth = pd.read_csv(data / name / "truth.csv", parse_dates=["timestamp"])
    return readings, truth


def quarters(frame: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    q = frame["timestamp"].dt.to_period("Q")
    return [(str(period), block.reset_index(drop=True)) for period, block in frame.groupby(q)]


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


def correction_error(frame: pd.DataFrame, truth: pd.DataFrame) -> dict:
    """How close the cleaned values are to the technician's, next to doing nothing.

    Over hours the technician kept (with or without an adjustment) where the
    product also kept a value: mean absolute difference from the technician's
    corrected value, for the product's output and for the raw readings.
    """
    m = frame[["timestamp", "sensor_id", "variable", "value"]].merge(
        truth[["timestamp", "sensor_id", "variable", "raw", "corrected"]], on=KEY
    )
    m = m[np.isfinite(m["corrected"]) & np.isfinite(m["value"]) & np.isfinite(m["raw"])]
    return {
        "mae_product": round(float((m["value"] - m["corrected"]).abs().mean()), 4),
        "mae_raw": round(float((m["raw"] - m["corrected"]).abs().mean()), 4),
        "n": int(len(m)),
    }


def evaluate(readings, truth, memory, knowledge, prior_weight: float = 3.0) -> dict:
    session = CleaningSession(frame=readings.copy())
    out = scan(session, memory, knowledge, prior_weight=prior_weight)
    return {**score(out["points"], truth),
            "correction": correction_error(session.frame, truth),
            "policy_notes": out["policy_notes"],
            "rules": out["rules"], "propagation": out["propagation"]}


def final_test(data: Path, memory, knowledge, prior_weight: float) -> dict:
    """Score once on both test splits: with no memory, and with what was learned."""
    results = {}
    for split in ("test_later_year", "test_new_site"):
        readings, truth = load_split(data, split)
        m, k, tmp = empty_memory()
        before = evaluate(readings, truth, m, k, prior_weight)
        shutil.rmtree(tmp)
        after = evaluate(readings, truth, memory, knowledge, prior_weight)
        results[split] = {"no_memory": before, "learned": after}
        print(f"\nTEST {split}")
        for name, s in (("no memory", before), ("learned", after)):
            print(f"  {name:<10} P {s['precision']:.3f} R {s['recall']:.3f} F1 {s['f1']:.3f} "
                  f"needs review {s['needs_review']}  MAE vs technician {s['correction']['mae_product']}"
                  f" (raw {s['correction']['mae_raw']})")
    return results


def empty_memory() -> tuple[MemoryStore, KnowledgeBase, Path]:
    tmp = Path(tempfile.mkdtemp(prefix="lro_empty_"))
    return MemoryStore(tmp / "memory.sqlite"), KnowledgeBase(tmp / "knowledge").load(), tmp


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data_lro_hourly")
    parser.add_argument("--runs", default="runs/lro")
    parser.add_argument("--tag", required=True, help="name of this run's directory")
    parser.add_argument("--budget", type=int, default=30, help="readings asked per quarter")
    parser.add_argument("--no-llm", action="store_true", help="skip rule distillation")
    parser.add_argument("--provider", default="anthropic")
    parser.add_argument("--model", default="claude-opus-5-5")
    parser.add_argument("--prior-weight", type=float, default=3.0,
                        help="how many past verdicts a reading's own evidence is worth")
    parser.add_argument("--final-test", action="store_true",
                        help="score once on the test splits at the end")
    parser.add_argument("--fresh", action="store_true", help="replace an existing run directory")
    parser.add_argument("--test-existing", action="store_true",
                        help="skip learning; score an existing run's memory on the test splits")
    args = parser.parse_args()

    data = Path(args.data)
    work = Path(args.runs) / args.tag
    if args.test_existing:
        log = json.loads((work / "results.json").read_text())
        if "test" in log:
            raise SystemExit(f"{work} was already tested; the test set is used once")
        memory = MemoryStore(work / "memory.sqlite")
        knowledge = KnowledgeBase(work / "knowledge").load()
        log["test"] = final_test(data, memory, knowledge, log["config"]["prior_weight"])
        (work / "results.json").write_text(json.dumps(log, indent=1, default=str))
        return
    if work.exists():
        if not args.fresh:
            raise SystemExit(f"{work} exists; pass --fresh to replace it")
        shutil.rmtree(work)
    work.mkdir(parents=True)
    memory = MemoryStore(work / "memory.sqlite")
    knowledge = KnowledgeBase(work / "knowledge").load()

    provider = None
    if not args.no_llm:
        from llm.registry import make_provider
        provider = make_provider(args.provider, args.model, max_tokens=4000)

    learn, learn_truth = load_split(data, "learn")
    val, val_truth = load_split(data, "validation")
    analyst = TechnicianReviewer(learn_truth)

    from review.distill import DISTILL_POINTS_SYSTEM
    log: dict = {
        "config": {**vars(args), "started": _dt.datetime.now().isoformat(timespec="seconds"),
                   "distill_prompt": None if args.no_llm else DISTILL_POINTS_SYSTEM},
        "rounds": [],
    }

    def save():
        (work / "results.json").write_text(json.dumps(log, indent=1, default=str))

    m, k, tmp = empty_memory()
    start = evaluate(val, val_truth, m, k, args.prior_weight)
    shutil.rmtree(tmp)
    log["rounds"].append({"round": 0, "quarter": None, "labels_total": 0, "validation": start})
    print(f"round  0  labels    0  validation P {start['precision']:.3f} R {start['recall']:.3f} "
          f"F1 {start['f1']:.3f}  needs review {start['needs_review']}")

    labels_total = 0
    for r, (quarter, chunk) in enumerate(quarters(learn), start=1):
        t0 = time.time()
        session_id = f"lro-{quarter}"
        session = CleaningSession(frame=chunk)
        out = scan(session, memory, knowledge, prior_weight=args.prior_weight)
        points = out["points"]

        queue = select_active_batch(points, budget=args.budget)
        now = _dt.datetime.now().isoformat(timespec="seconds")
        labeled, skipped = [], 0
        for p in queue:
            answer = analyst.answer(p)
            if answer is None:
                skipped += 1
                continue
            p.label, p.label_reason = answer
            p.labeled_by, p.labeled_at, p.label_source = analyst.name, now, "human"
            memory.record_point(p, session_id, source="oracle")
            labeled.append(p)
        labels_total += len(labeled)

        distilled = None
        if provider is not None and labeled:
            history = memory.history_digest(labeled, exclude_session=session_id)
            distilled = distill_points(points, provider, knowledge, session_id, history=history)
            knowledge.load()

        check = evaluate(val, val_truth, memory, knowledge, args.prior_weight)
        entry = {
            "round": r, "quarter": quarter,
            "flagged_points": len(points),
            "asked": len(queue), "answered": len(labeled), "skipped": skipped,
            "answered_anomaly": sum(p.label == "anomaly" for p in labeled),
            "labels_total": labels_total,
            "n_rules": len(knowledge.items),
            "distilled": None if distilled is None else {
                k: distilled[k] for k in ("n_items", "items", "rejected", "raw_response")
            },
            "validation": check,
            "seconds": round(time.time() - t0, 1),
        }
        log["rounds"].append(entry)
        save()
        print(f"round {r:2d}  {quarter}  labels {labels_total:4d}  "
              f"(+{len(labeled)}, {entry['answered_anomaly']} faults)  rules {len(knowledge.items):2d}  "
              f"validation P {check['precision']:.3f} R {check['recall']:.3f} F1 {check['f1']:.3f}  "
              f"needs review {check['needs_review']}")

    if args.final_test:
        log["test"] = final_test(data, memory, knowledge, args.prior_weight)
        save()

    if provider is not None and hasattr(provider, "usage_totals"):
        log["llm_usage"] = provider.usage_totals
        save()
        print(f"\nLLM usage: {provider.usage_totals}")
    print(f"\nwrote {work / 'results.json'}")


if __name__ == "__main__":
    main()
