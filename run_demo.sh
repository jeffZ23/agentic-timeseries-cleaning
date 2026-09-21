#!/usr/bin/env bash
# End-to-end demo of the agentic cleaning workflow.
#
#   ./run_demo.sh              full demo (uses the LLM if a key is set)
#   ./run_demo.sh --no-llm     deterministic only, no API calls, no cost
#   ./run_demo.sh --web        also build the expert review page and open it
#
# Safe to re-run: every stage regenerates its own outputs.

set -euo pipefail
cd "$(dirname "$0")"

DATA=data_golden
KNOW=knowledge_demo
USE_LLM=1
OPEN_WEB=0

for arg in "$@"; do
  case "$arg" in
    --no-llm) USE_LLM=0 ;;
    --web)    OPEN_WEB=1 ;;
    *) echo "unknown option: $arg"; exit 1 ;;
  esac
done

if [ -z "${ANTHROPIC_API_KEY:-}" ] && [ "$USE_LLM" = 1 ]; then
  echo "!! ANTHROPIC_API_KEY not set -- running the deterministic path only."
  echo "   (set it, or pass --no-llm to silence this)"
  USE_LLM=0
fi

banner() { printf '\n\033[1m=== %s ===\033[0m\n' "$1"; }

banner "0. dependencies"
python3 - <<'PY'
import importlib.util
import sys
missing = [m for m in ("numpy", "pandas", "matplotlib", "yaml") if not importlib.util.find_spec(m)]
if missing:
    sys.exit(f"missing packages: {missing}\n  fix: pip install -r requirements.txt")
print("  core packages present")
PY

banner "1. generate the golden benchmark (~5% anomalies)"
python3 src/generate.py --out "$DATA" --profile golden --wide | tail -5

banner "2. verify the benchmark is sound"
python3 src/verify.py --data "$DATA" --figures figures_golden | grep -E '\[(PASS|FAIL)\]'

banner "3. deterministic expert pipeline (no LLM)"
python3 src/pipeline.py --data "$DATA" --out "$DATA/cleaned_pipeline.csv" --no-figure | tail -11

if [ "$USE_LLM" = 1 ]; then
  banner "4. LLM agent decides the cleaning plan itself"
  python3 src/agent.py --data "$DATA" --provider anthropic --model claude-opus-4-8 \
    | sed -n '/agent tool-call trace/,/^$/p'

  banner "5. human-in-the-loop review (simulated expert) + knowledge distillation"
  rm -rf "$KNOW"
  python3 src/hitl.py --data "$DATA" --knowledge "$KNOW" \
    --reviewer oracle --provider anthropic --model claude-opus-4-8 --budget 20 | tail -12
else
  banner "4-5. human-in-the-loop review (simulated expert, no LLM)"
  rm -rf "$KNOW"
  python3 src/hitl.py --data "$DATA" --knowledge "$KNOW" \
    --reviewer oracle --no-triage --budget 20 | tail -8
fi

banner "6. results: every method scored against ground truth"
python3 src/evaluate.py --data "$DATA"

if [ "$OPEN_WEB" = 1 ]; then
  banner "7. expert review page"
  python3 src/hitl.py --data "$DATA" --knowledge "$KNOW" \
    --reviewer web --no-triage --budget 12 --review-out review.html --offline | tail -3
  command -v open >/dev/null && open review.html || echo "  open review.html in a browser"
fi

printf '\n\033[1mdone.\033[0m outputs in %s/ , figures in figures_golden/\n' "$DATA"
