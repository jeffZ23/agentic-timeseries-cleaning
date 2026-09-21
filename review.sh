#!/usr/bin/env bash
# One command for an analyst: scan the data, review the flags in the browser,
# and let the agent handle everything else (apply, remember, learn).
#
#   ./review.sh                 review data_golden with the LLM helping explain each flag
#   ./review.sh data_golden2    a different dataset folder
#   ./review.sh --no-llm        free: deterministic explanations, no distillation
#
# Memory accumulates in knowledge/ between runs.

set -euo pipefail
cd "$(dirname "$0")"

DATA=data_golden
EXTRA=()
for arg in "$@"; do
  case "$arg" in
    --no-llm) EXTRA+=(--no-triage) ;;
    -*)       EXTRA+=("$arg") ;;
    *)        DATA="$arg" ;;
  esac
done

if [ ! -f "$DATA/dirty.csv" ]; then
  echo "no data at $DATA/dirty.csv -- generating the golden benchmark first"
  python3 src/generate.py --out "$DATA" --profile golden --wide | tail -2
fi

exec python3 src/hitl.py --data "$DATA" --reviewer web --budget 12 \
  --expert-name "${USER:-expert}" ${EXTRA[@]+"${EXTRA[@]}"}
