#!/usr/bin/env bash
# One command for an analyst: scan the data, review the flags in the browser,
# and let the agent handle everything else (apply, remember, learn).
#
#   ./review.sh                        review data_golden, LLM explains each flag
#   ./review.sh data_golden2           a different dataset folder
#   ./review.sh --budget 6             fewer cards (default 12)
#   ./review.sh --no-llm               free: deterministic explanations, no distillation
#
# Memory accumulates in knowledge/ between runs.

set -euo pipefail
cd "$(dirname "$0")"

DATA=data_golden
BUDGET=12
EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --no-llm)   EXTRA+=(--no-triage); shift ;;
    --budget)   BUDGET="$2"; shift 2 ;;
    --budget=*) BUDGET="${1#*=}"; shift ;;
    --data)     DATA="$2"; shift 2 ;;
    -h|--help)  sed -n '2,10p' "$0"; exit 0 ;;
    -*)         EXTRA+=("$1"); shift ;;
    *)          DATA="$1"; shift ;;
  esac
done

if [ ! -f "$DATA/dirty.csv" ]; then
  echo "no data at $DATA/dirty.csv -- generating the golden benchmark first"
  python3 src/generate.py --out "$DATA" --profile golden --wide | tail -2
fi

exec python3 src/hitl.py --data "$DATA" --reviewer web --budget "$BUDGET" \
  --expert-name "${USER:-expert}" ${EXTRA[@]+"${EXTRA[@]}"}
