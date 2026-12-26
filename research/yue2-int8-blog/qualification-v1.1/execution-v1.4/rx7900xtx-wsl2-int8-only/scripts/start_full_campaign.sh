#!/usr/bin/env bash
# Detached start of the full-campaign supervisor (single-instance flock).
set -euo pipefail
Q="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STATE="${YUE2_QUAL_STATE:?YUE2_QUAL_STATE is required}"
ENV_FILE="${YUE2_ENV_FILE:-${STATE}/env.sh}"
if [ -f "${ENV_FILE}" ]; then
  # shellcheck disable=SC1090
  source "${ENV_FILE}"
fi
# Execution-v1.2/int8-only is persistently B-only.  Fixed AFTER env.sh so an
# inherited or stale YUE2_ARMS=A,B cannot re-enable A jobs.  The mode file is
# authoritative and validated fail-closed before any scheduler starts.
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
SUP="${Q}/scripts/full_campaign_supervisor.py"
STATE_FILE="${STATE}/runtime/supervisor_state.json"
alive_pid() {
  local pid
  pid="$(${YUE2_PYTHON:-python3} -c "import json,sys;print(json.load(open('${STATE_FILE}')).get('pid',''))" 2>/dev/null || true)"
  if [ -n "${pid}" ] && kill -0 "${pid}" 2>/dev/null; then
    state="$(awk '{print $3}' "/proc/${pid}/stat" 2>/dev/null || true)"
    if [ "${state}" != "Z" ]; then echo "${pid}"; return 0; fi
  fi
  return 1
}
if pid="$(alive_pid)"; then
  echo "supervisor already running pid=${pid}"
  exit 0
fi
if [ "${1:-}" = "--foreground" ]; then
  shift
  exec "${PY}" "${SUP}" --state-root "${STATE}" "$@"
fi
LOG="${STATE}/logs/supervisor.log"
setsid nohup "${PY}" "${SUP}" --state-root "${STATE}" "$@" >> "${LOG}" 2>&1 < /dev/null &
PID=$!
echo "${PID}" > "${STATE}/runtime/supervisor.pid"
for _ in $(seq 1 30); do
  if ! kill -0 "${PID}" 2>/dev/null; then
    echo "supervisor exited early; tail of ${LOG}:" >&2
    tail -30 "${LOG}" >&2 || true
    exit 1
  fi
  if [ -f "${STATE_FILE}" ]; then
    # Only accept a state file written by THIS new PID; a stale heartbeat from
    # a previous run must not make a failed/lock-rejected start look successful.
    hb="$(${YUE2_PYTHON:-python3} -c "import json;d=json.load(open('${STATE_FILE}'));assert int(d.get('pid',-1))==int('${PID}');print(d.get('heartbeat_utc',''))" 2>/dev/null || true)"
    if [ -n "${hb}" ]; then
      echo "supervisor started pid=${PID} heartbeat=${hb} log=${LOG}"
      exit 0
    fi
  fi
  sleep 1
done
echo "supervisor pid=${PID} started but heartbeat not observed yet; check ${LOG}"
