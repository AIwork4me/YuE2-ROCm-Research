#!/usr/bin/env bash
set -uo pipefail
F=/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final
D=/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.4/rx7900xtx-wsl2-int8-only
A=$F/analysis/f04_vae_v16
SNAP=$F/scripts/v16_vae_cache_snapshot.py
W=$F/scripts/v16_vae_worker.py
source /home/rocm/yue2-int8-blog-1.4/runtime-rocm101/activate_rocm101.sh >/dev/null 2>&1
source $D/env_v14.sh >/dev/null 2>&1
export SGLANG_USE_ROCM_CUDNN_BENCHMARK=0
export SGLANG_YUE2_VAE_DIR="$MODEL_ROOT/YuE2-Vae-legacy"
unset MIOPEN_FIND_MODE
export MIOPEN_USER_DB_PATH=$A/miopen_cache_v0/user_db
export MIOPEN_CUSTOM_CACHE_DIR=$A/miopen_cache_v0/custom
OUT=$A/runs/V0
mkdir -p $OUT/start2
date -u +%FT%T.%3NZ > $OUT/start2/run_start_utc.txt
python3 $SNAP --out $OUT/cache_state_s2_before.json --label V0_start2_before
python3 $W --vae-dir "$SGLANG_YUE2_VAE_DIR" --manifest $A/latents_manifest_v0_repeat.jsonl --out-dir $OUT/start2 --reps 1 --core 1024 --halo 16 --variant V0 --start 2 --save-outputs > $OUT/start2/worker.log 2>&1
RC=$?
date -u +%FT%T.%3NZ > $OUT/start2/run_end_utc.txt
python3 $SNAP --out $OUT/cache_state_s2_after.json --label V0_start2_after
echo "V0 start2 rc=$RC"
exit $RC