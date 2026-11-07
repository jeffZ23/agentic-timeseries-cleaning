"""Entry point for the local review application.

    python src/app.py --data data_hydro                 # learns without an LLM
    python src/app.py --data data_hydro --llm sonnet    # + Claude writes rules
"""

from __future__ import annotations

import argparse
from pathlib import Path

from webapp.server import serve
from webapp.state import STATE

# Sonnet matched Opus on the Logan River test at half the cost.
MODELS = {"off": None, "sonnet": "claude-sonnet-5-5", "opus": "claude-opus-5-5"}
RULE_TIMEOUT_SECONDS = 120
SEGMENTS = {"quarter": "Q", "month": "M", "whole": ""}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data_hydro", help="dataset directory")
    ap.add_argument("--knowledge", default=None,
                    help="memory directory (default: the upload's own, else knowledge_hydro)")
    ap.add_argument("--segments", choices=sorted(SEGMENTS), default="quarter",
                    help="review the record in time order, one segment after another (changeable on the review page)")
    ap.add_argument("--reviewer", default="analyst", help="name recorded against decisions")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--checks", default=None,
                    help="folder of extra checks designed from past missed faults (JSON files)")
    ap.add_argument("--batch-size", type=int, default=30,
                    help="readings asked per review batch (changeable on the review page)")
    ap.add_argument(
        "--llm", choices=sorted(MODELS), default="off",
        help="off: learn from answers only (no API use). sonnet/opus: Claude also "
             "writes the answers up as rules (needs ANTHROPIC_API_KEY)",
    )
    args = ap.parse_args()

    uploaded = (Path(args.data) / "original.csv").exists()
    default_memory = Path(args.data) / "knowledge" if uploaded else Path("knowledge_hydro")
    STATE.use_dataset(Path(args.data), Path(args.knowledge) if args.knowledge else default_memory)
    STATE.walk = SEGMENTS[args.segments]
    STATE.reviewer = args.reviewer
    STATE.batch_size = args.batch_size
    if args.checks:
        from tools.learned_checks import load_checks
        STATE.checks = load_checks(args.checks)
    STATE.llm_model = MODELS[args.llm]
    if STATE.llm_model:
        from llm.registry import make_provider
        # A stalled call must not hold the analyst up: the update carries on
        # without rules, and the answers wait for the next batch.
        STATE.provider = make_provider("anthropic", STATE.llm_model, max_tokens=4000,
                                       extra={"timeout": RULE_TIMEOUT_SECONDS, "max_retries": 0})
    serve(args.host, args.port)


if __name__ == "__main__":
    main()
