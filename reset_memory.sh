#!/usr/bin/env bash
# Forget everything learned so far (ledger + rules). Keeps the README.
# Use before a demo that should start from a blank slate.
set -euo pipefail
cd "$(dirname "$0")"
KNOW="${1:-knowledge}"
rm -f "$KNOW/memory.sqlite" "$KNOW"/rules/*.md "$KNOW"/sensors/*.md
rm -f review.html
echo "memory in $KNOW/ cleared."
