#!/usr/bin/env bash
# F03 v1.5 VAE runner: one (variant, start) process.  Call through v15_gpu_run.sh.
# Usage: v15_vae_run_one.sh <V0|V1|V2> <start> <reps> [manifest] [out-dir] [tag]
set -uo pipefail
E=/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.5/rx7900xtx-final-qualification
D=/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.4/rx7900xtx-wsl2-int8-only
V="${1:?variant}"; START="${2:?start}"; REPS="${3:?reps}"
MAN="${4:-$E/analysis/f03/latents_manifest.jsonl}"
TAG="${6:-$V}"
OUT="${5:-$E/analysis/f03/runs/$TAG/start$START}"
mkdir -p "$OUT"
source /home/rocm/yue2-int8-blog-1.4/runtime-rocm101/activate_rocm101.sh >/dev/null 2>&1
source "$D/env_v14.sh" >/dev/null 2>&1
export SGLANG_USE_ROCM_CUDNN_BENCHMARK=0
export SGLANG_YUE2_VAE_DIR="$MODEL_ROOT/YuE2-Vae-legacy"
EXTRA=()
case "$V" in
  V0)
    # V0 = original reference implementation: MIOPEN_FIND_MODE unset (default NORMAL find),
    # batch_tiles=False.  Isolated MIOpen find-db/kernel cache so the default-find entries
    # never leak into the production FAST cache used by other v1.5 jobs.
    unset MIOPEN_FIND_MODE
    V0_CACHE="${VAE_V0_CACHE_ROOT:-$E/analysis/f03/miopen_cache_v0}"
    export MIOPEN_USER_DB_PATH="$V0_CACHE/user_db"
    export MIOPEN_CUSTOM_CACHE_DIR="$V0_CACHE/custom"
    mkdir -p "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR"
    ;;
  V1)
    export MIOPEN_FIND_MODE=FAST
    ;;
  V2)
    export MIOPEN_FIND_MODE=FAST
    EXTRA+=(--batch-tiles)
    ;;
  *) echo "unknown variant $V" >&2; exit 2;;
esac
echo "[v15_vae_run_one] variant=$V start=$START reps=$REPS out=$OUT"
echo "[v15_vae_run_one] MIOPEN_FIND_MODE=${MIOPEN_FIND_MODE-<unset>} MIOPEN_USER_DB_PATH=$MIOPEN_USER_DB_PATH MIOPEN_CUSTOM_CACHE_DIR=$MIOPEN_CUSTOM_CACHE_DIR"
date -u +%FT%T.%3NZ > "$OUT/run_start_utc.txt"
WDDM_PID=""
if [ "${VAE_WDDM_SAMPLER:-1}" = "1" ]; then
  WIN_SAMPLER_OUT="$(wslpath -w "$OUT/wddm_sampler.jsonl")"
  /mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe -NoProfile -ExecutionPolicy Bypass \
    -File 'C:\Users\Rocm\Desktop\YuE2\gpu_mem_sampler.ps1' \
    -Out "$WIN_SAMPLER_OUT" -IntervalMs 1000 -MaxSeconds 7200 &
  WDDM_PID=$!
fi
python3 "$E/scripts/v15_vae_worker.py" \
  --vae-dir "$SGLANG_YUE2_VAE_DIR" \
  --manifest "$MAN" \
  --out-dir "$OUT" \
  --reps "$REPS" --core 1024 --halo 16 \
  --variant "$V" --start "$START" \
  --save-outputs "${EXTRA[@]}" \
  2>&1 | tee "$OUT/worker.log"
rc=${PIPESTATUS[0]}
if [ -n "$WDDM_PID" ]; then kill "$WDDM_PID" 2>/dev/null || true; wait "$WDDM_PID" 2>/dev/null || true; fi
date -u +%FT%T.%3NZ > "$OUT/run_end_utc.txt"
echo "[v15_vae_run_one] worker exit=$rc"
exit $rc
