"""Can Claude design checks that catch the faults the built-in checks miss?

For each measurement, Claude designs extra checks from the faults the built-in
checks missed in the technician record of 2014-2017, testing and revising them
over four rounds against that record (review/check_agent.py). A plain search
over the same menu does the same job without a model: the baseline.

Both sets of checks are compared on 2018 (validation). Then the product is
scored once on the test data -- 2019, and Blacksmith Fork -- with and without
the checks, with no memory and with the memory learned from analysts' answers.
`--full-system` scores the whole product: each LLM development run's memory
and rules (experiment_lro.py), with and without Claude's checks.

Usage:
    python src/experiment_checks.py --tag sonnet --final-test
    python src/experiment_checks.py --tag sonnet --full-system opus-v2 opus-v2-r2 opus-v2-r3 sonnet-v2
"""

from __future__ import annotations

import os

os.environ["ENVCLEAN_DOMAIN"] = "lro"  # before anything imports the domain

import argparse  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from experiment_lro import empty_memory, evaluate, load_split  # noqa: E402
from review.check_agent import (  # noqa: E402
    build_benches,
    design_with_model,
    design_with_search,
    finalize,
    run_check,
    score_check,
    select,
)
from review.knowledge import KnowledgeBase  # noqa: E402
from review.memory import MemoryStore  # noqa: E402

PRICES = {"claude-sonnet-5-5": (2.0, 10.0), "claude-opus-5-5": (4.0, 20.0)}


def union_stats(checks, bench) -> dict:
    hit = np.zeros(len(bench.frame), dtype=bool)
    for c in checks:
        hit |= run_check(c, bench)
    s = score_check(hit, bench)
    base = float((bench.fault & bench.flagged).sum() / max(1, bench.fault.sum()))
    return {k: s[k] for k in ("new_flags", "catches", "false_alarms", "precision", "recall_gain")} | {
        "flag_recall_before": round(base, 3), "flag_recall_after": round(base + s["recall_gain"], 3)}


def product(readings, truth, checks, memory_path=None) -> dict:
    """Score the product on one split, with no memory or a copy of a run's memory and rules."""
    if memory_path is None:
        m, k, tmp = empty_memory()
    else:
        tmp = Path(tempfile.mkdtemp(prefix="checks_eval_"))
        shutil.copy(memory_path, tmp / "memory.sqlite")
        rules = Path(memory_path).parent / "knowledge"
        if rules.exists():
            shutil.copytree(rules, tmp / "knowledge")
        m, k = MemoryStore(tmp / "memory.sqlite"), KnowledgeBase(tmp / "knowledge").load()
    out = evaluate(readings, truth, m, k, 1.0, checks=checks or None)
    shutil.rmtree(tmp, ignore_errors=True)
    return {key: out[key] for key in ("precision", "recall", "f1", "tp", "fp", "fn", "flag_recall", "needs_review")}


def final_test(data: Path, chosen: dict, memory: str) -> dict:
    """Score the product once on both test sets, with and without the checks."""
    out = {}
    for split in ("test_later_year", "test_new_site"):
        r, t = load_split(data, split)
        out[split] = {}
        print(f"\nTEST {split}")
        for mem_name, mem in (("no memory", None), ("learned memory", memory)):
            for name, checks in (("built-in only", []), ("+ Claude's checks", chosen["claude"]),
                                 ("+ search checks", chosen["search"])):
                s = product(r, t, checks, mem)
                out[split][f"{mem_name} | {name}"] = s
                print(f"  {mem_name:<15} {name:<20} P {s['precision']:.3f} R {s['recall']:.3f} "
                      f"F1 {s['f1']:.3f} FP {s['fp']:5d} needs review {s['needs_review']}")
    return out


def full_system(data: Path, checks: list, runs: list[str], runs_dir: Path) -> dict:
    """The whole product on the test data: each development run's memory and
    rules, with and without the extra checks. Every part was fixed before this
    was run; nothing is chosen from it."""
    out = {}
    for split in ("test_later_year", "test_new_site"):
        r, t = load_split(data, split)
        print(f"\nTEST {split}")
        for run in runs:
            for name, ch in (("rules", []), ("rules + extra checks", checks)):
                s = product(r, t, ch, runs_dir / run / "memory.sqlite")
                out[f"{split} | {run} | {name}"] = s
                print(f"  {run:<11} {name:<21} P {s['precision']:.3f} R {s['recall']:.3f} "
                      f"F1 {s['f1']:.3f} FP {s['fp']:5d} needs review {s['needs_review']}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data_lro_hourly")
    parser.add_argument("--runs", default="runs/checks")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--model", default="claude-sonnet-5-5")
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--memory", default="runs/lro/nollm-pw1/memory.sqlite",
                        help="memory learned from analysts' answers, for the combined test")
    parser.add_argument("--final-test", action="store_true")
    parser.add_argument("--test-existing", action="store_true",
                        help="skip design; score this run's saved checks on the test data, once")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--full-system", nargs="+", metavar="RUN",
                        help="skip design; score these experiment_lro runs' memory and rules "
                             "with and without this run's Claude checks, on the test data")
    parser.add_argument("--lro-runs", default="runs/lro")
    args = parser.parse_args()

    data, work = Path(args.data), Path(args.runs) / args.tag
    if args.full_system:
        out = work / "full_system.json"
        if out.exists():
            raise SystemExit(f"{out} exists; the test set is used once")
        claude = [json.loads(p.read_text()) for p in sorted((work / "claude").glob("*.json"))]
        result = full_system(data, claude, args.full_system, Path(args.lro_runs))
        out.write_text(json.dumps(result, indent=1))
        print(f"\nwrote {out}")
        return
    if args.test_existing:
        log = json.loads((work / "results.json").read_text())
        if "test" in log:
            raise SystemExit(f"{work} was already tested; the test set is used once")
        chosen = {who: [json.loads(p.read_text()) for p in sorted((work / who).glob("*.json"))]
                  for who in ("claude", "search")}
        log["test"] = final_test(data, chosen, args.memory)
        (work / "results.json").write_text(json.dumps(log, indent=1, default=str))
        return
    if work.exists():
        if not args.fresh:
            raise SystemExit(f"{work} exists; pass --fresh to replace it")
        shutil.rmtree(work)
    (work / "claude").mkdir(parents=True)
    (work / "search").mkdir()

    from llm.registry import make_provider
    provider = make_provider("anthropic", args.model, max_tokens=6000)

    t0 = time.time()
    learn, val = load_split(data, "learn"), load_split(data, "validation")
    bench_learn, bench_val = build_benches(*learn), build_benches(*val)
    print(f"benches ready in {time.time() - t0:.0f}s")

    log = {"config": vars(args), "measurements": {}}
    chosen = {"claude": [], "search": []}
    for variable in sorted(bench_learn):
        b, bv = bench_learn[variable], bench_val[variable]
        print(f"\n{variable}")
        model = design_with_model(b, provider, rounds=args.rounds)
        search = design_with_search(b)
        picked = {
            "claude": finalize(select(model["tried"], b), b, author=f"Claude ({args.model})"),
            "search": finalize(select(search["tried"], b), b, author="search over the menu"),
        }
        entry = {
            "claude_tried": len(model["tried"]), "claude_refused": model["refused"],
            "search_evaluated": search["n_evaluated"],
            "claude_all_tried": [{**c, "stats": {k: v for k, v in s.items() if k != "by_site"}}
                                 for c, _, s in model["tried"]],
        }
        for who in ("claude", "search"):
            for c in picked[who]:
                (work / who / f"{c['id']}.json").write_text(json.dumps(c, indent=1))
            chosen[who] += picked[who]
            entry[who] = {"n_checks": len(picked[who]), "checks": [c["description"] for c in picked[who]],
                          "learn": union_stats(picked[who], b), "validation": union_stats(picked[who], bv)}
            v = entry[who]["validation"]
            print(f"  {who:<6} {len(picked[who]):2d} checks | 2018: +{v['catches']} faults, "
                  f"{v['false_alarms']} false alarms ({v['precision']:.0%} right), flag recall "
                  f"{v['flag_recall_before']:.2f} -> {v['flag_recall_after']:.2f}")
        log["measurements"][variable] = entry
        (work / "results.json").write_text(json.dumps(log, indent=1, default=str))

    print("\nproduct on 2018 (no memory)")
    val_r, val_t = val
    log["validation_product"] = {}
    for name, checks in (("built-in only", []), ("+ Claude's checks", chosen["claude"]),
                         ("+ search checks", chosen["search"])):
        s = product(val_r, val_t, checks)
        log["validation_product"][name] = s
        print(f"  {name:<20} P {s['precision']:.3f} R {s['recall']:.3f} F1 {s['f1']:.3f} "
              f"FP {s['fp']:5d} needs review {s['needs_review']}")

    if args.final_test:
        log["test"] = final_test(data, chosen, args.memory)

    usage = getattr(provider, "usage_totals", {})
    p_in, p_out = PRICES.get(args.model, (float("nan"), float("nan")))
    usage["cost_usd"] = round(usage.get("input_tokens", 0) / 1e6 * p_in + usage.get("output_tokens", 0) / 1e6 * p_out, 2)
    log["llm_usage"] = usage
    (work / "results.json").write_text(json.dumps(log, indent=1, default=str))
    print(f"\nLLM usage: {usage}\nwrote {work / 'results.json'}")


if __name__ == "__main__":
    main()
