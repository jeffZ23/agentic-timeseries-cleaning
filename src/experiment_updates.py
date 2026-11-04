"""Does updating the timeline after each batch spare experts repeat questions?

The record is scanned once at the front, then an analyst -- simulated from the
technician's record -- answers batches of questions. The arms differ only in
what each batch changes before the next one is asked:

  front_only    nothing: the first scan stands, answers settle only themselves
  rescore       similar past answers re-score the open flags
  update        re-scan with everything learned (the retuned checks, recall,
                similar answers), as the app does after each batch
  update_novel  and ask later about readings much like ones already answered
  walk_novel    the same, asking about one quarter at a time, oldest first
  rules_novel   update_novel, with a model writing rules from the answers and
                their reasons after each batch (uses the API)

Scored after each batch on the hours nobody has answered, so answers cannot
flatter the score. With what was learned, each arm is then scored on 2018,
which it never saw. The test data plays no part.

Usage:
    python src/experiment_updates.py --tag nollm
    python src/experiment_updates.py --tag sonnet --arms rules_novel
"""

from __future__ import annotations

import os

os.environ["ENVCLEAN_DOMAIN"] = "lro"  # before anything imports the domain

import argparse  # noqa: E402
import datetime as _dt  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from experiment_lro import empty_memory, evaluate, load_split  # noqa: E402
from review.distill import distill_points  # noqa: E402
from review.loop import scan  # noqa: E402
from review.points import example_points, feature_matrix, propagate_labels, select_active_batch  # noqa: E402
from review.scoring import score  # noqa: E402
from review.technician import TechnicianReviewer  # noqa: E402
from tools.session import CleaningSession  # noqa: E402

ARMS = ("front_only", "rescore", "update", "update_novel", "walk_novel")     # the default: no model
PRICES = {"claude-sonnet-5-5": (2.0, 10.0), "claude-opus-5-5": (4.0, 20.0)}
KERNEL_SAME = 0.6      # kernel weight at which two flags count as the same question


def quarter_of(p) -> str:
    return f"{p.timestamp[:4]}Q{(int(p.timestamp[5:7]) - 1) // 3 + 1}"


def is_repeat(p, label: str, past: list) -> bool:
    """Would an earlier answer have predicted this one? Same check, measurement,
    closely similar evidence, same answer."""
    same = [q for q in past if q.detector == p.detector and q.variable == p.variable]
    if not same:
        return False
    f = feature_matrix(same + [p])
    w = np.exp(-0.5 * np.linalg.norm(f[:-1] - f[-1], axis=1) ** 2)
    nearest = same[int(np.argmax(w))]
    return bool(w.max() >= KERNEL_SAME and nearest.label == label)


def unanswered_truth(truth: pd.DataFrame, answered: set) -> pd.DataFrame:
    if not answered:
        return truth
    done = pd.DataFrame(list(answered), columns=["timestamp", "sensor_id", "variable"]).assign(_a=True)
    done["timestamp"] = pd.to_datetime(done["timestamp"])
    merged = truth.merge(done, on=["timestamp", "sensor_id", "variable"], how="left")
    return truth[merged["_a"].isna().to_numpy()]


def run_arm(arm: str, readings, truth, val, batches: int, budget: int, provider=None) -> dict:
    memory, knowledge, tmp = empty_memory()
    analyst = TechnicianReviewer(truth)
    rescan = arm in ("update", "update_novel", "walk_novel", "rules_novel")
    novel = arm in ("update_novel", "walk_novel", "rules_novel")
    walk = arm == "walk_novel"

    def fresh_scan():
        return scan(CleaningSession(frame=readings.copy()), memory, knowledge, prior_weight=1.0)["points"]

    points = fresh_scan()
    answered, skipped_ids, rows = set(), set(), []
    period, total, repeats = None, 0, 0

    def record(n_round, n_repeats, n_asked, n_errors, t0):
        s = score(points, unanswered_truth(truth, answered))
        rows.append({"batch": n_round, "answers": total, "repeats": n_repeats, "asked": n_asked,
                     "errors": n_errors, "precision": s["precision"], "recall": s["recall"], "f1": s["f1"],
                     "fp": s["fp"], "tp": s["tp"], "needs_review": s["needs_review"],
                     "seconds": round(time.time() - t0, 1)})
        print(f"  {arm:<13} batch {n_round:2d} answers {total:3d} repeats {n_repeats:2d}/{n_asked:2d} "
              f"P {s['precision']:.3f} R {s['recall']:.3f} FP {s['fp']:6d} open {s['needs_review']:6d}", flush=True)

    record(0, 0, 0, 0, time.time())
    for b in range(1, batches + 1):
        t0 = time.time()
        pool = [p for p in points if p.id not in skipped_ids]
        if walk:
            open_periods = sorted({quarter_of(p) for p in pool if not p.is_labeled and p.verdict == "dubious"})
            period = next((q for q in open_periods if period is None or q > period), None)
            if period is None:
                break
            pool = [p for p in pool if quarter_of(p) == period]
        past = example_points(memory.labeled_examples())
        batch = select_active_batch(pool, budget=budget, answered=past if novel else None)
        if not batch:
            break
        now = _dt.datetime.now().isoformat(timespec="seconds")
        session_id, n_repeat, n_err, asked = f"{arm}-{b}", 0, 0, len(batch)
        labeled = []
        for p in batch:
            answer = analyst.answer(p)
            if answer is None:
                skipped_ids.add(p.id)
                continue
            n_repeat += is_repeat(p, answer[0], past)
            p.label, p.label_reason = answer
            p.labeled_by, p.labeled_at, p.label_source = analyst.name, now, "human"
            memory.record_point(p, session_id, source="oracle")
            answered.add((p.timestamp, p.sensor_id, p.variable))
            past.append(p)
            labeled.append(p)
            total += 1
            n_err += answer[0] == "anomaly"
        repeats += n_repeat
        if provider is not None and labeled:
            history = memory.history_digest(labeled, exclude_session=session_id)
            distilled = distill_points(labeled, provider, knowledge, session_id, history=history)
            knowledge.load()
            print(f"  {arm:<13} batch {b:2d} rules kept {distilled['n_items']} refused {len(distilled['rejected'])} "
                  f"total {len(knowledge.items)}", flush=True)
        if rescan:
            points = fresh_scan()
        elif arm == "rescore":
            propagate_labels(points, examples=memory.labeled_examples())
        record(b, n_repeat, asked, n_err, t0)

    val_r, val_t = val
    held = evaluate(val_r, val_t, memory, knowledge, 1.0)
    n_rules = len(knowledge.items)
    shutil.rmtree(tmp)
    return {"rounds": rows, "repeats": repeats, "answers": total, "n_rules": n_rules,
            "validation": {k: held[k] for k in ("precision", "recall", "f1", "fp", "needs_review")}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data_lro_hourly")
    parser.add_argument("--runs", default="runs/updates")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--batches", type=int, default=16)
    parser.add_argument("--budget", type=int, default=30)
    parser.add_argument("--arms", nargs="+", default=list(ARMS))
    parser.add_argument("--model", default="claude-sonnet-5-5")
    args = parser.parse_args()

    data, work = Path(args.data), Path(args.runs) / args.tag
    work.mkdir(parents=True, exist_ok=True)
    readings, truth = load_split(data, "learn")
    val = load_split(data, "validation")
    out = {"config": vars(args), "arms": {}}
    provider = None
    if "rules_novel" in args.arms:
        from llm.registry import make_provider
        provider = make_provider("anthropic", args.model, max_tokens=4000)
    for arm in args.arms:
        print(arm, flush=True)
        out["arms"][arm] = run_arm(arm, readings, truth, val, args.batches, args.budget,
                                   provider if arm == "rules_novel" else None)
        (work / "results.json").write_text(json.dumps(out, indent=1, default=str))
    if provider is not None:
        usage = dict(getattr(provider, "usage_totals", {}))
        p_in, p_out = PRICES.get(args.model, (float("nan"), float("nan")))
        usage["cost_usd"] = round(usage.get("input_tokens", 0) / 1e6 * p_in + usage.get("output_tokens", 0) / 1e6 * p_out, 2)
        out["llm_usage"] = usage
        (work / "results.json").write_text(json.dumps(out, indent=1, default=str))
        print(f"\nLLM usage: {usage}")

    print("\narm            answers repeats  FP start -> end   open start -> end   2018 P     R    FP")
    for arm, r in out["arms"].items():
        a, z, v = r["rounds"][0], r["rounds"][-1], r["validation"]
        print(f"{arm:<14} {r['answers']:6d} {r['repeats']:6d}  {a['fp']:7d} {z['fp']:7d}  "
              f"{a['needs_review']:7d} {z['needs_review']:7d}  {v['precision']:.3f} {v['recall']:.3f} {v['fp']:5d}")


if __name__ == "__main__":
    main()
