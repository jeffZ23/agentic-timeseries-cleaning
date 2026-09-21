"""The cleaning agent: an LLM orchestrates the deterministic tool library.

This is the project's core contribution. An LLM agent receives a corrupted
air-quality panel, reasons about its defects, and decides which cleaning tools
to run and in what order -- it never writes cleaning code itself. The tools do
the math and are deterministic; the agent supplies reasoning and orchestration.

The agent is model-agnostic: the provider (Claude, GPT, a local model, ...) is
chosen at the command line via the `llm` package. The tools and the system
prompt are identical across models, so "which model?" is a clean ablation.

Usage:
    export ANTHROPIC_API_KEY=...
    python src/agent.py --provider anthropic --model claude-opus-4-8
    # or a local / OpenAI-compatible endpoint:
    python src/agent.py --provider openai --model llama-3.3-70b \\
        --base-url http://localhost:11434/v1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from llm import build_tool_specs, make_provider
from review.knowledge import KnowledgeBase
from review.memory import MemoryStore
from tools.session import CleaningSession

SYSTEM_PROMPT = """\
You are a data-quality agent for environmental sensor networks. You are given a \
corrupted panel of air-quality time series from a network of low-cost sensors \
(variables: pm25, pm10, no2, o3, temperature, humidity), and your job is to \
clean it by orchestrating a fixed library of deterministic tools.

You do NOT write cleaning code. You decide which tools to call, with which \
parameters, and in what order, based on evidence from the data. Each tool \
returns a compact JSON summary of what it did; use those summaries to decide \
your next step.

Principles specific to air-quality data -- these are why judgement matters:
- Structure before values. Fix the timeline (dedupe, regular grid, ordering) \
before any value-level cleaning, because outlier/drift/imputation logic assumes \
a regular grid.
- Preserve real pollution episodes. A multi-day regional haze event looks like a \
huge outlier but is genuine signal that must be kept. The outlier tool has an \
episode guard for exactly this; do not try to remove sustained, network-wide \
elevations as if they were spikes.
- Drift is relative. A drifting or miscalibrated sensor produces individually \
plausible readings; the fault only shows up against its neighbours. Correct \
drift conservatively -- a false correction is worse than a missed one.
- Match imputation to gap length. Short gaps interpolate well; multi-day outages \
do not and should use climatology or be left missing.
- Not every fault is a wrong value. Degraded precision shows up as variance, \
not level (detect_noise_bursts, run before the spike filter); a physically \
impossible relation between two channels of one instrument (PM2.5 above PM10) \
shows up only across variables (check_consistency).

Workflow: start by calling profile_data to understand the panel. Reason about \
which defect families are present and how severe. Call the cleaning tools in a \
sensible order, checking each summary before the next call. You may call \
visualize to inspect a specific series. When the data is clean, STOP calling \
tools and write a concise final report: what defects you found, what you did \
about each, and any caveats (e.g. series you could not fully repair). Do not \
fabricate numbers -- cite the tool summaries.\
"""

USER_MESSAGE = (
    "Clean this air-quality panel. Profile it first, then decide which tools to "
    "run. When done, give me your report."
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data")
    parser.add_argument("--provider", default="anthropic", help="anthropic | openai")
    parser.add_argument("--model", default=None, help="model id (provider default if omitted)")
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible endpoint (local models)")
    parser.add_argument("--thinking-budget", type=int, default=0, help="Anthropic extended-thinking tokens (0=off)")
    parser.add_argument("--max-turns", type=int, default=40)
    parser.add_argument("--out", default=None, help="cleaned CSV path (default depends on provider/model)")
    parser.add_argument(
        "--show-last", action="store_true",
        help="print the trace and report of the last run for this provider/model; no API call",
    )
    parser.add_argument(
        "--knowledge", default=None, metavar="DIR",
        help="apply expert memory from this knowledge dir (calibrated thresholds "
             "+ rules as context). Off by default so model ablations stay comparable.",
    )
    args = parser.parse_args()

    data = Path(args.data)
    tag = f"{args.provider}_{(args.model or 'default').replace('/', '-')}"
    if args.show_last:
        _show_last(data / f"agent_run_{tag}.json")
        return

    session = CleaningSession.from_csv(str(data / "dirty.csv"))
    user_message = USER_MESSAGE
    if args.knowledge:
        user_message = _attach_memory(session, Path(args.knowledge))
    tool_specs = build_tool_specs(session)

    provider = make_provider(
        args.provider,
        args.model,
        base_url=args.base_url,
        thinking_budget=args.thinking_budget,
    )

    result = provider.run(
        system=SYSTEM_PROMPT,
        user_message=user_message,
        tools=tool_specs,
        max_turns=args.max_turns,
    )

    out_csv = args.out or str(data / f"cleaned_agent_{tag}.csv")
    session.clean_frame().to_csv(out_csv, index=False)

    provenance = session.history()
    print("=== agent tool-call trace ===")
    for step in provenance:
        print(f"[{step['step']}] {step['tool']}({_fmt_params(step['params'])})")
    print(f"\n=== agent report ===\n{result.final_text}\n")
    print(
        f"=== usage: {result.n_turns} turns, "
        f"{result.total_input_tokens:,} in / {result.total_output_tokens:,} out tokens "
        f"({args.provider}/{args.model or 'default'}) ==="
    )

    run_log = data / f"agent_run_{tag}.json"
    run_log.write_text(
        json.dumps(
            {
                "provider": args.provider,
                "model": args.model,
                "report": result.final_text,
                "provenance": provenance,
                "usage": result.usage,
            },
            indent=2,
        )
    )
    print(f"\nwrote cleaned panel to {out_csv} and run log to {run_log}")


def _attach_memory(session: CleaningSession, knowledge_dir: Path) -> str:
    """Give the agent the same memory the HITL loop uses.

    Two channels, matching hitl.py: calibrated per-series thresholds go to the
    tools through `session.policy` (deterministic, the agent cannot override
    them by accident), and the distilled rules go to the model as context so
    its reasoning and report reflect what the agency's experts have decided.
    """
    from hitl import DETECTOR_DEFAULTS

    kb = KnowledgeBase(knowledge_dir).load()
    memory = MemoryStore(knowledge_dir / "memory.sqlite")
    policy = memory.build_policy(DETECTOR_DEFAULTS, rules=kb.items)
    memory.close()
    session.policy = policy

    parts = [USER_MESSAGE]
    if policy.notes:
        print(f"memory: {len(policy.overrides)} series get adjusted detector thresholds")
        for note in policy.notes[:6]:
            print(f"  - {note}")
        parts.append(
            "Detector thresholds have already been adjusted per series from past "
            "expert review (applied inside the tools automatically):\n"
            + "\n".join(f"- {n}" for n in policy.notes)
        )
    advisory = kb.advisory_context()
    if advisory:
        parts.append(advisory)
    return "\n\n".join(parts)


def _show_last(run_log: Path) -> None:
    """Replay a saved run: the tool order the agent chose and its report."""
    if not run_log.exists():
        raise SystemExit(f"no saved run at {run_log} -- run the agent once first")
    run = json.loads(run_log.read_text())
    print(f"=== agent tool-call trace ({run.get('provider')}/{run.get('model') or 'default'}, saved run) ===")
    for step in run["provenance"]:
        print(f"[{step['step']}] {step['tool']}({_fmt_params(step['params'])})")
    print(f"\n=== agent report ===\n{run['report']}\n")
    u = run.get("usage") or {}
    if u:
        print(f"=== usage: {u} ===")


def _fmt_params(params: dict) -> str:
    return ", ".join(f"{k}={v}" for k, v in params.items() if not k.startswith("arg"))


if __name__ == "__main__":
    main()
