#!/usr/bin/env bash
# Launcher for the isolated audio-tower probe: worker and memory watchdog are SIBLING processes.
# Usage: run_audio_tower_probe.sh <out_dir> [conv_chunksize] [extra runner args...]
#   e.g. run_audio_tower_probe.sh /root/yue2-q3o-16q/F/audio_tower/b020c1_cs500 500 --save-intermediates
# Env overrides: Q3O_SLOT (default B_p020_c1), Q3O_PROBE_REPEAT (3), MIOPEN_FIND_MODE (FAST via activate),
#                WATCHDOG_MAX_WALL_S (3600), WATCHDOG_MIN_AVAIL_MIB (1500), WATCHDOG_MAX_SWAP_GIB (6)
set -uo pipefail
Q3O_SCRIPTS="${Q3O_SCRIPTS:-/root/yue2-q3o-16q/F_scripts}"
# the activation script takes ROOT as $1; pass it explicitly (our own $1 is the out dir)
source "$Q3O_SCRIPTS/activate_q3o_8060s.sh" "${Q3O_ROOT:-/root/yue2-q3o-16q}"
Q3O_SCRIPTS="${Q3O_SCRIPTS:-/root/yue2-q3o-16q/F_scripts}"
OUT="${1:?out dir}"; CS="${2:-500}"; shift 2 || true
SLOT="${Q3O_SLOT:-B_p020_c1}"
mkdir -p "$OUT"
PY="$Q3O_METRICS_PY"
# MIOpen solver log (level 3 = info + selected algorithm) goes to its own file; the actual dispatched
# solver is read from it afterwards, never inferred from env-var names.
export MIOPEN_LOG_LEVEL="${MIOPEN_LOG_LEVEL:-3}"
echo "[launch] $(date -u +%FT%TZ) slot=$SLOT conv_chunksize=$CS MIOPEN_FIND_MODE=$MIOPEN_FIND_MODE MIOPEN_LOG_LEVEL=$MIOPEN_LOG_LEVEL out=$OUT args=$*" | tee -a "$OUT/LAUNCH.log"
setsid "$PY" "${Q3O_SCRIPTS}/q3o_audio_tower_probe.py" tower --wsb-root "$WSB_EVAL_ROOT" \
  --manifest "$Q3O_STATE/scores/B/audio_manifest.jsonl" --slot "$SLOT" --out "$OUT" \
  --conv-chunksize "$CS" --repeat "${Q3O_PROBE_REPEAT:-3}" "$@" > "$OUT/worker_stdout.log" 2> "$OUT/worker_stderr.log" &
WPID=$!
echo "$WPID" > "$OUT/worker.pid"
# the watchdog is an independent process (own session): a GPU/MIOpen block in the worker cannot stall it
setsid "$PY" "${Q3O_SCRIPTS}/q3o_mem_watchdog.py" --pid "$WPID" --stages "$OUT/STAGES.jsonl" --out-dir "$OUT" \
  --interval-s 0.5 --min-avail-mib "${WATCHDOG_MIN_AVAIL_MIB:-1500}" --trip-samples 4 \
  --max-swap-gib "${WATCHDOG_MAX_SWAP_GIB:-6}" --max-rss-anon-gib "${WATCHDOG_MAX_RSS_GIB:-40}" \
  --max-wall-s "${WATCHDOG_MAX_WALL_S:-3600}" --tag "$(date -u +%H%M%S)" > "$OUT/watchdog_stdout.log" 2>&1 &
DPID=$!
wait $WPID; RC=$?
wait $DPID 2>/dev/null
echo "[launch] worker rc=$RC $(date -u +%FT%TZ)" | tee -a "$OUT/LAUNCH.log"
echo "RC=$RC"
exit $RC
