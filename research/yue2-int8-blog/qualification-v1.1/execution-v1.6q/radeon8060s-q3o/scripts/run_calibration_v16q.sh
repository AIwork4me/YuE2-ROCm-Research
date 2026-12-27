#!/usr/bin/env bash
# Full-model Q3O calibration / spot run with the memory watchdog as a SIBLING process.
# Usage: run_calibration_v16q.sh <out_dir> [slots] [repeat] [tag]
# Env: Q3O_RESERVE_GIB (default 8.0 -> 33/15; 12 -> 30/18), Q3O_PLACEMENT_MODE (auto), WATCHDOG_MAX_WALL_S
set -uo pipefail
OUT="${1:?out dir}"; SLOTS="${2:-B_p020_c1}"; REPEAT="${3:-3}"; TAG="${4:-calib}"
Q3O_SCRIPTS="${Q3O_SCRIPTS:-/root/yue2-q3o-16q/F_scripts}"
mkdir -p "$OUT"
exec > "$OUT/LAUNCH.log" 2>&1
# reserve default must be set BEFORE sourcing activate (which exports 4.5)
export Q3O_RESERVE_GIB="${Q3O_RESERVE_GIB:-8.0}"
export Q3O_PLACEMENT_MODE="${Q3O_PLACEMENT_MODE:-auto}"
source "$Q3O_SCRIPTS/activate_q3o_8060s.sh" "${Q3O_ROOT:-/root/yue2-q3o-16q}"
echo "[calib] $(date -u +%FT%TZ) reserve=$Q3O_RESERVE_GIB mode=$Q3O_PLACEMENT_MODE repeat=$REPEAT slots=$SLOTS tag=$TAG"
echo '{"ev":"meta","op":"calibration_start"}' > "$OUT/STAGES.jsonl"
cd "$Q3O_SCRIPTS"
"$Q3O_METRICS_PY" "$Q3O_SCRIPTS/q3o_rocm_runner_v16q.py" single --wsb-root "$WSB_EVAL_ROOT" --manifest "$Q3O_STATE/scores/B/audio_manifest.jsonl" \
  --slots "$SLOTS" --repeat "$REPEAT" --out "$OUT" --tag "$TAG" > "$OUT/worker_stdout.log" 2> "$OUT/worker_stderr.log" &
WP=$!
echo $WP > "$OUT/worker.pid"
"$Q3O_METRICS_PY" "$Q3O_SCRIPTS/q3o_mem_watchdog.py" --pid "$WP" --stages "$OUT/STAGES.jsonl" --out-dir "$OUT/wd" --tag "$(date -u +%H%M%S)" \
  --interval-s 1.0 --min-avail-mib 1500 --trip-samples 5 --max-swap-gib 8 --max-rss-anon-gib 50 --max-wall-s "${WATCHDOG_MAX_WALL_S:-7200}" > "$OUT/watchdog.log" 2>&1 &
wait $WP; RC=$?
wait %2 2>/dev/null
echo "[calib] worker rc=$RC $(date -u +%FT%TZ)"; echo "RC=$RC"
exit $RC
