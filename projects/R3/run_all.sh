#!/usr/bin/env bash
# Baseline, r3, and r3_14M for the same number of steps.
# On the 2060 the three runs together are about 4 hours.
# Scalars land in projects/R3/runs/<name>/tb.
# Compare them with: uv run python projects/R3/dashboard.py
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

STEPS="${STEPS:-20000}"
LOG="projects/R3/runs/train_all.log"
mkdir -p projects/R3/runs

run() {
  echo "=== $(date -Is) steps=${STEPS} $* ===" | tee -a "$LOG"
  PYTHONUNBUFFERED=1 uv run python projects/R3/train.py --steps "$STEPS" "$@" 2>&1 | tee -a "$LOG"
}

run --run-name baseline
run --r3 --run-name r3
run --r3-14m --run-name r3_14M

echo "=== $(date -Is) all three finished ===" | tee -a "$LOG"
