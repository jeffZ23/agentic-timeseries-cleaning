"""Human-in-the-loop cleaning: scan, triage, review, distill, apply.

Runs the full loop on a panel:

  0. remember memory tunes the detectors per series, before they run
  1. scan     deterministic detectors flag suspect cells
  2. group    contiguous flags become reviewable anomaly events
  3. recall   the ledger settles exact repeats; rules settle known patterns
  4. triage   the model explains each event and rates its own certainty
  5. review   an expert (or oracle) adjudicates the ambiguous ones
  6. apply    rejected findings are restored; confirmed ones are repaired
  7. learn    decisions go to the ledger; reasoning is distilled into rules

Three memory tiers feed step 0 and step 3 (see review/memory.py):
  episodic     exact decisions, never asked twice, conflicts surfaced
  calibration  per-series detector thresholds move toward what experts uphold
  semantic     distilled rules; only ones upheld by >=3 sessions from >=2
               reviewers may act without a human

Usage:
    # automated, for experiments -- no human, no API cost
    python src/hitl.py --reviewer oracle --no-triage

    # full loop with a real expert at the terminal
    python src/hitl.py --reviewer cli --provider anthropic

    # measure knowledge transfer: run once to learn, again to benefit
    python src/hitl.py --reviewer oracle --knowledge knowledge/
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
from pathlib import Path

import numpy as np
import pandas as pd

import tools as T
from llm import make_provider
from review.candidates import (
    REVIEWABLE_FLAGS,
    AnomalyEvent,
    extract_events,
    select_review_queue,
    summarize_events,
)
from review.distill import distill_session
from review.interface import (
    CLIReviewer,
    FileReviewer,
    OracleReviewer,
    run_review_session,
)
from review.knowledge import KnowledgeBase
from review.memory import MemoryStore
from review.webreview import build_review_page, serve_and_wait, load_decisions
from review.triage import triage_events
from tools.session import ORIGINAL_VALUE, CleaningSession

DETECTOR_TO_FLAG = {v: k for k, v in REVIEWABLE_FLAGS.items()}


# Baseline detector parameters. Memory adjusts these per series, bounded, in the
# direction expert decisions point; scan() must use these same values so an
# override is always a delta from a known starting point.
DETECTOR_DEFAULTS = {
    "spike": {"window": 25, "n_sigma": 5.0, "episode_min_run": 3, "episode_corroboration": 0.5},
    "flatline": {"min_run": 6},
    "noise_burst": {"ratio": 3.0, "min_run": 24},
    "drift": {"min_offset": 2.0},
}


def scan(session: CleaningSession) -> list[dict]:
    """Run the detectors, but not imputation.

    Gap filling is deliberately deferred until after review: imputing before the
    expert rules would fabricate values over cells they may well restore.
    """
    return [
        T.profile_data(session),
        T.standardize_timeline(session, freq="h"),
        T.validate_ranges(session, drop_to_nan=True),
        T.detect_flatlines(session, **DETECTOR_DEFAULTS["flatline"]),
        T.detect_noise_bursts(session, **DETECTOR_DEFAULTS["noise_burst"]),
        T.detect_outliers(session, **DETECTOR_DEFAULTS["spike"]),
        T.check_consistency(session),
        T.correct_drift(session, **DETECTOR_DEFAULTS["drift"]),
    ]


def apply_decisions(session: CleaningSession, events: list[AnomalyEvent]) -> dict:
    """Make the expert's verdicts change the data.

    A rejected finding means the detector was wrong and the reading was real, so
    the original value is put back and the flag cleared. Without this step the
    review is theatre -- the expert's knowledge has to reach the output, not just
    the log.

    Confirmed findings need no action: the detectors already removed or corrected
    them, and imputation will fill what they emptied.
    """
    df = session.frame
    if ORIGINAL_VALUE not in df.columns:
        return {"n_restored_points": 0, "n_events_restored": 0}

    values = df["value"].to_numpy(dtype=float)
    originals = df[ORIGINAL_VALUE].to_numpy(dtype=float)
    timestamps = df["timestamp"].to_numpy()

    restored_points = 0
    restored_events = 0
    blocked_points = 0

    for event in events:
        if event.human_verdict != "rejected":
            continue
        flag_col = DETECTOR_TO_FLAG.get(event.detector)
        if flag_col is None or flag_col not in df.columns:
            continue

        mask = (
            (df["sensor_id"].to_numpy() == event.sensor_id)
            & (df["variable"].to_numpy() == event.variable)
            & df[flag_col].to_numpy(dtype=bool)
            & (timestamps >= np.datetime64(pd.Timestamp(event.start)))
            & (timestamps <= np.datetime64(pd.Timestamp(event.end)))
        )
        if not mask.any():
            continue

        # Rejecting one finding does not overturn the others. A wide drift span
        # overlaps cells that separate detectors condemned as sentinel codes or
        # impossible values, and those judgements still stand -- restoring them
        # wholesale would put -9999 back into the record, where it is no longer
        # NaN and so escapes imputation entirely.
        still_condemned = np.zeros(len(df), dtype=bool)
        for other_detector, other_flag in DETECTOR_TO_FLAG.items():
            if other_detector == event.detector or other_flag not in df.columns:
                continue
            still_condemned |= df[other_flag].to_numpy(dtype=bool)

        restorable = mask & ~still_condemned
        blocked_points += int((mask & still_condemned).sum())

        n = int(restorable.sum())
        # Clear the flag across the whole event -- the expert overruled this
        # detector -- but only put values back where nothing else objects.
        df.loc[df.index[mask], flag_col] = False
        if n == 0:
            continue

        values[restorable] = originals[restorable]
        restored_points += n
        restored_events += 1

    df["value"] = values
    return {
        "n_restored_points": restored_points,
        "n_events_restored": restored_events,
        "n_blocked_by_other_detectors": blocked_points,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data")
    parser.add_argument("--knowledge", default="knowledge")
    parser.add_argument(
        "--memory",
        default=None,
        help="SQLite decision ledger (default: <knowledge>/memory.sqlite)",
    )
    parser.add_argument(
        "--reviewer", default="web", choices=["web", "cli", "oracle"],
        help="web: review in the browser (default); cli: in the terminal; "
             "oracle: simulated expert from the defect log (benchmarks only)",
    )
    parser.add_argument(
        "--decisions",
        default=None,
        help="apply decisions.json exported from the web review page",
    )
    parser.add_argument("--review-out", default="review.html")
    parser.add_argument("--offline", action="store_true",
                        help="web: write the page and exit instead of waiting for the review")
    parser.add_argument("--no-browser", action="store_true",
                        help="web: do not auto-open the page (print the URL only)")
    parser.add_argument("--expert-name", default="expert")
    parser.add_argument("--oracle-accuracy", type=float, default=1.0)
    parser.add_argument("--oracle-seed", type=int, default=0)
    parser.add_argument("--budget", type=int, default=25, help="events shown to the expert")
    parser.add_argument("--provider", default="anthropic")
    parser.add_argument("--model", default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument(
        "--no-triage",
        action="store_true",
        help="skip LLM triage and distillation (deterministic only, no API cost)",
    )
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    data = Path(args.data)
    session_id = _dt.datetime.now().strftime("%Y%m%dT%H%M%S")
    provider = None
    if not args.no_triage:
        provider = make_provider(args.provider, args.model, base_url=args.base_url)

    report: dict = {"session_id": session_id, "reviewer": args.reviewer}

    # -- 0. remember: let prior judgement shape detection itself --------------
    kb = KnowledgeBase(args.knowledge).load()
    memory = MemoryStore(args.memory or Path(args.knowledge) / "memory.sqlite")
    policy = memory.build_policy(DETECTOR_DEFAULTS, rules=kb.items)
    report["memory_before"] = memory.stats()
    report["policy"] = policy.summary()
    if policy.overrides:
        print(f"memory: {len(policy.overrides)} series get adjusted detector thresholds")
        for note in policy.notes[:6]:
            print(f"  - {note}")

    # -- 1-2. scan and group -------------------------------------------------
    print("scanning panel ...")
    session = CleaningSession.from_csv(str(data / "dirty.csv"))
    session.policy = policy
    scan(session)
    events = extract_events(session)
    report["events"] = summarize_events(events)
    print(f"  {report['events']['n_events']} anomaly events "
          f"from {report['events']['n_flagged_points']:,} flagged points")

    # -- 3. recall: exact repeats from the ledger, then known patterns -------
    recalled = memory.apply_recall(events)
    if recalled["n_recalled"] or recalled["n_conflicts"]:
        print(f"  ledger: {recalled['n_recalled']} events already decided, "
              f"{recalled['n_conflicts']} with reviewer disagreement (kept open)")
    rules = kb.apply(events)
    report["knowledge_before"] = kb.summary()
    report["recalled"] = recalled
    report["auto_resolved_by_rules"] = rules["n_auto_resolved"]
    if kb.items:
        print(f"  rules: {len(kb.items)} items, "
              f"auto-resolved {rules['n_auto_resolved']} events")

    # -- 4. triage -----------------------------------------------------------
    open_events = [e for e in events if not e.is_settled]
    if provider is not None and open_events:
        print(f"triaging {len(open_events)} open events ...")
        report["triage"] = triage_events(
            open_events, provider, knowledge_context=kb.advisory_context()
        )
        print(f"  {report['triage']['n_definite']} definite, "
              f"{report['triage']['n_dubious']} dubious")

    # -- 5. review -----------------------------------------------------------
    queue = select_review_queue(events, budget=args.budget)
    print(f"presenting {len(queue)} events for review ...")

    if args.reviewer == "web" and not args.decisions:
        path = build_review_page(session, queue, args.review_out, session_id)
        if args.offline:
            # Hand-off mode: the expert reviews later, elsewhere, and the
            # exported decisions.json is replayed with --decisions.
            print(f"\n  wrote review page to {path}")
            print("  open it in a browser, review, then click 'Finish review' to download decisions.json.")
            print(f"  resume with:  python src/hitl.py --data {args.data} --decisions decisions.json")
            return
        # Default: serve the page, wait for the expert, continue in-process.
        decided = serve_and_wait(path, open_browser=not args.no_browser)
        reviewer = FileReviewer(decided, reviewer_name=args.expert_name)
    elif args.decisions:
        reviewer = FileReviewer(load_decisions(args.decisions), reviewer_name=args.expert_name)
    elif args.reviewer == "cli":
        reviewer = CLIReviewer(args.expert_name)
    else:
        reviewer = OracleReviewer(
            str(data / "defect_log.csv"),
            accuracy=args.oracle_accuracy,
            seed=args.oracle_seed,
        )
    report["review"] = run_review_session(queue, reviewer, session_id)
    print(f"  confirmed {report['review']['n_confirmed']}, "
          f"rejected {report['review']['n_rejected']}")

    # -- 6. apply decisions, then fill remaining gaps ------------------------
    report["applied"] = apply_decisions(session, events)
    print(f"  restored {report['applied']['n_restored_points']:,} points "
          f"from {report['applied']['n_events_restored']} rejected findings")
    T.impute_gaps(session, short_gap_max=6, long_gap_max=24 * 7)

    tag = f"hitl_{args.reviewer}"
    out_csv = args.out or str(data / f"cleaned_{tag}.csv")
    session.clean_frame().to_csv(out_csv, index=False)

    # -- 7. learn: ledger first (deterministic), then distilled rules --------
    source = "oracle" if isinstance(reviewer, OracleReviewer) else "human"
    n_recorded = 0
    for e in events:
        if e.is_settled and not e.reviewed_by.startswith(("ledger:", "knowledge:")):
            memory.record(e, session_id, source)
            n_recorded += 1
    report["ledger_recorded"] = n_recorded
    report["memory_after"] = memory.stats()
    print(f"  ledger: recorded {n_recorded} decisions "
          f"({report['memory_after']['n_decisions']} total across "
          f"{report['memory_after']['n_sessions']} sessions)")

    if provider is not None:
        print("distilling expert reasoning into knowledge ...")
        # Give the distiller the ledger's view of these series from earlier
        # sessions, so it can tell a recurring pattern from a one-off.
        reviewed_now = [e for e in events if e.is_settled
                        and not e.reviewed_by.startswith(("ledger:", "knowledge:"))]
        history = memory.history_digest(reviewed_now, exclude_session=session_id)
        if history:
            print(f"  ledger digest: {len(history)} series with prior decisions")
        report["distilled"] = distill_session(
            events, provider, kb, session_id, history=history
        )
        print(f"  learned {report['distilled']['n_items']} items "
              f"({len(report['distilled']['rejected'])} rejected as unsafe)")
        for item in report["distilled"]["items"]:
            sub = "rules" if item["kind"] == "rule" else "sensors"
            print(f"    [{item['action']}] {item['statement']}")
            print(f"        -> {Path(args.knowledge) / sub / (item['id'] + '.md')}")
        for rej in report["distilled"]["rejected"]:
            print(f"    [rejected] {rej['statement'][:70]} -- {rej['reason']}")

    report["provenance"] = session.history()
    report["events_detail"] = [e.to_dict() for e in events]
    run_log = data / f"hitl_run_{session_id}.json"
    run_log.write_text(json.dumps(report, indent=2, default=str))

    memory.close()
    kdir = Path(args.knowledge)
    print(f"\nwhere this session went:")
    print(f"  cleaned data   {out_csv}")
    print(f"  your decisions {kdir / 'memory.sqlite'}  "
          f"({report['memory_after']['n_decisions']} total across "
          f"{report['memory_after']['n_sessions']} sessions)")
    print(f"  learned rules  {kdir / 'rules'}/  and  {kdir / 'sensors'}/")
    print(f"  full run log   {run_log}")
    print("run this command again and the events you decided will not be asked twice.")


if __name__ == "__main__":
    main()
