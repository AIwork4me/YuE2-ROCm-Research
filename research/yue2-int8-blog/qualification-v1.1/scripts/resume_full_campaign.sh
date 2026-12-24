#!/usr/bin/env bash
# One-command resume after container restart: stale lock is detected via PID,
# persistent ledgers are reused, and the detached supervisor continues from the
# next missing slot without double-counting.
set -euo pipefail
Q="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STATE="${YUE2_QUAL_STATE:?YUE2_QUAL_STATE is required}"
ENV_FILE="${YUE2_ENV_FILE:-${STATE}/env.sh}"
if [ -f "${ENV_FILE}" ]; then
  # shellcheck disable=SC1090
  source "${ENV_FILE}"
fi
# Fixed AFTER env.sh: persistent B-only mode, fail closed on any drift.
mkdir -p "${STATE}/logs" "${STATE}/locks" "${STATE}/runtime"
MODE_FILE="${YUE2_CAMPAIGN_MODE_FILE:-${STATE}/campaign_mode.json}"
if [ ! -f "${MODE_FILE}" ]; then
  cp "${Q}/${YUE2_CAMPAIGN_REL:-execution-v1.2/int8-only}/campaign_mode.json" "${MODE_FILE}"
fi
export YUE2_CAMPAIGN_MODE_FILE="${MODE_FILE}"
export YUE2_ARMS=B
export YUE2_SCORE_METRICS=per,songbench,mulan,allmusiccaps,q3o
PY_BOOT="${YUE2_PYTHON:-python3}"
"${PY_BOOT}" "${Q}/scripts/b_only.py" check --mode-file "${MODE_FILE}" >/dev/null
export YUE2_QUAL_STATE="${STATE}"
PY="${YUE2_PYTHON:-python3}"
STATE_FILE="${STATE}/runtime/supervisor_state.json"
if [ -f "${STATE_FILE}" ]; then
  pid="$("${YUE2_PYTHON:-python3}" -c "import json;print(json.load(open('${STATE_FILE}')).get('pid',''))" 2>/dev/null || true)"
  if [ -n "${pid}" ] && kill -0 "${pid}" 2>/dev/null; then
    state="$(awk '{print $3}' "/proc/${pid}/stat" 2>/dev/null || true)"
    if [ "${state}" != "Z" ]; then
      echo "supervisor already alive pid=${pid}; nothing to resume"
      exit 0
    fi
  fi
fi
# Remove stale PID-style GPU locks only when the recorded PID is not alive.
for lock in "${STATE}/wsb/gpu.lock" "${STATE}/mechanism_full/gpu.lock"; do
  if [ -f "${lock}" ]; then
    pid="$(cat "${lock}" 2>/dev/null || true)"
    if [ -z "${pid}" ] || ! kill -0 "${pid}" 2>/dev/null; then
      rm -f "${lock}"
    fi
  fi
done
exec bash "${Q}/scripts/start_full_campaign.sh" "$@"
