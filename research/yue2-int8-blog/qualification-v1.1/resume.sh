#!/usr/bin/env bash
# Resume-safe wrapper: every stage skips hash-verified completed entries.
set -euo pipefail
Q="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
stage="${1:-all}"
shift || true
# Quarantine stale lock files only when the recorded PID is not alive.
for lock in "${YUE2_QUAL_STATE:-qualification-state}/mechanism_full/gpu.lock" \
            "${YUE2_QUAL_STATE:-qualification-state}/wsb/gpu.lock"; do
  if [ -f "$lock" ]; then
    pid="$(cat "$lock" 2>/dev/null || true)"
    if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then
      rm -f "$lock"
    fi
  fi
done
case "$stage" in
  vae) exec bash "${Q}/run_all.sh" vae "$@" ;;
  mechanism) exec bash "${Q}/run_all.sh" mechanism --resume "$@" ;;
  wsb) exec bash "${Q}/run_all.sh" wsb "$@" ;;
  score) exec bash "${Q}/run_all.sh" score "$@" ;;
  all) exec bash "${Q}/run_all.sh" all "$@" ;;
  *) echo "usage: $0 {vae|mechanism|wsb|score|all}" >&2; exit 2 ;;
esac
