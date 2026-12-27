#!/usr/bin/env bash
# v1.6 F10 reproducible CPU-only driver (no GPU).
set -euo pipefail
F="$(cd "$(dirname "$0")/.." && pwd)"
cd "$F"
A="$F/analysis/f10_v16"
mkdir -p "$A"

# Materialise the pre-repair v1.5 copies once (idempotent).
if [ ! -f "$A/winner_changes_pre_repair_v15.csv" ]; then
  cp "$F/winner_changes.csv" "$A/winner_changes_pre_repair_v15.csv"
fi
if [ ! -f "$A/RTF_FULL_384_pre_repair_v15.csv" ]; then
  cp "$F/RTF_FULL_384.csv" "$A/RTF_FULL_384_pre_repair_v15.csv"
fi

python3 scripts/v16_f10_repair_winner_changes.py
python3 scripts/v16_f10_rtf_recompute.py
python3 scripts/v16_independent_recompute.py
python3 tests/test_v16_f10_metrics.py -v 2>&1 | tee "$A/test_v16_f10_metrics.log"
python3 scripts/v16_f10_build_summary.py
