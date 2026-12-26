#!/usr/bin/env bash
# Human-readable live status for the full campaign supervisor.
set -euo pipefail
Q="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STATE="${YUE2_QUAL_STATE:?YUE2_QUAL_STATE is required}"
ENV_FILE="${YUE2_ENV_FILE:-${STATE}/env.sh}"
if [ -f "${ENV_FILE}" ]; then
  # shellcheck disable=SC1090
  source "${ENV_FILE}"
fi
export YUE2_QUAL_STATE="${STATE}"
PY="${YUE2_PYTHON:-python3}"
"${PY}" "${Q}/scripts/full_campaign_supervisor.py" --state-root "${STATE}" --status
echo "--- LIVE_PROGRESS.md ---"
sed -n '1,40p' "${Q}/LIVE_PROGRESS.md" 2>/dev/null || true
echo "--- GPU ---"
rocm-smi --showuse --showmemuse 2>/dev/null | grep -E 'GPU use|Memory Allocated' || true
echo "--- supervisor log tail ---"
tail -10 "${STATE}/logs/supervisor.log" 2>/dev/null || true
