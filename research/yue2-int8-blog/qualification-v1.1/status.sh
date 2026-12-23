#!/usr/bin/env bash
set -euo pipefail
Q="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STATE="${YUE2_QUAL_STATE:-qualification-state}"
echo "Q: ${Q}"
echo "state: ${STATE}"
python3 "${Q}/scripts/update_status.py" --state-root "${STATE}" --print
for d in "${STATE}/mechanism_full/runs" "${STATE}/wsb/candidates"; do
  if [ -d "$d" ]; then
    echo "counts under ${d}:"
    find "$d" -name meta.json -o -name result.json | wc -l
  fi
done
tail -30 "${STATE}/logs/mechanism_full.log" 2>/dev/null || true
tail -30 "${STATE}/logs/wsb.log" 2>/dev/null || true
