"""Print what the system has learned, in the order it is used.

    python src/memory_report.py                 # knowledge/
    python src/memory_report.py --knowledge knowledge_demo

Three sections, matching the three memory tiers: the detector thresholds that
will apply at the next scan (calibration), the decision ledger, and the
distilled rules with their provenance. Read-only; nothing here calls a model.
"""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

from hitl import DETECTOR_DEFAULTS
from review.knowledge import KnowledgeBase
from review.memory import MemoryStore


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--knowledge", default="knowledge")
    parser.add_argument("--rows", type=int, default=15, help="ledger rows to print")
    args = parser.parse_args()
    kdir = Path(args.knowledge)
    db = kdir / "memory.sqlite"

    print(f"\n=== memory in {kdir}/ ===")
    if not db.exists():
        print("  no ledger yet -- nothing has been reviewed.")
        kb = KnowledgeBase(kdir).load()
        if not kb.items:
            print("  no rules yet.\n")
            return

    kb = KnowledgeBase(kdir).load()
    mem = MemoryStore(db)
    stats = mem.stats()

    # -- 1. calibration: what the tools will do differently next run ----------
    print("\n[1] CALIBRATION -- detector thresholds at the next scan")
    policy = mem.build_policy(DETECTOR_DEFAULTS, rules=kb.items)
    if policy.notes:
        for n in policy.notes:
            print(f"    {n}")
    else:
        print("    defaults everywhere (no series, sensor or the network has enough consistent decisions yet)")

    # -- 2. ledger ------------------------------------------------------------
    print(f"\n[2] LEDGER -- {stats['n_decisions']} decisions, {stats['n_sessions']} sessions, "
          f"{stats['n_reviewers']} reviewer(s)")
    conn = sqlite3.connect(db)
    rows = conn.execute(
        """SELECT detector, SUM(verdict='confirmed'), SUM(verdict='rejected')
           FROM decisions WHERE source IN ('human','oracle')
           GROUP BY detector ORDER BY 2+3 DESC"""
    ).fetchall()
    if rows:
        print("    by detector      confirmed  rejected")
        for det, c, r in rows:
            print(f"    {det:<16} {c:>9}  {r:>8}")
    recent = conn.execute(
        """SELECT reviewer, verdict, detector, sensor_id, variable, substr(start_ts,1,10), n_points, reason
           FROM decisions ORDER BY created_at DESC LIMIT ?""", (args.rows,)
    ).fetchall()
    if recent:
        print(f"\n    most recent {len(recent)}:")
        for rev, v, det, sen, var, day, n, reason in recent:
            why = f'  "{reason}"' if reason else ""
            print(f"    {v:<9} {det:<12} {sen}/{var:<12} {day}  {n:>5} pts  by {rev}{why}")
    conn.close()

    # -- 3. rules -------------------------------------------------------------
    print(f"\n[3] RULES -- {len(kb.items)} distilled item(s)")
    if not kb.items:
        print("    none yet (rules are distilled only when the LLM runs after a review)")
    for it in sorted(kb.items, key=lambda i: (i.confidence != "high", i.action == "advisory", i.kind)):
        scope = ", ".join(f"{k}={v}" for k, v in it.scope.items())
        acts = "ACTS ON ITS OWN" if it.confidence == "high" and it.action != "advisory" else "advisory to the model"
        print(f"\n    [{it.action.upper()}] {it.statement}")
        print(f"        scope: {scope}")
        print(f"        {it.confidence} confidence, upheld x{it.n_supporting} by {', '.join(it.reviewers) or it.author}"
              f"  ->  {acts}")
        sub = "rules" if it.kind == "rule" else "sensors"
        print(f"        file: {kdir / sub / (it.id + '.md')}")
    print()
    mem.close()


if __name__ == "__main__":
    main()
