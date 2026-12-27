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
export MIOPEN_FIND_MODE=FAST
OUT=$A/runs/V1
mkdir -p $OUT/start1 $OUT/start2
date -u +%FT%T.%3NZ > $OUT/run_start_utc.txt
python3 $SNAP --out $OUT/cache_state_start1_before.json --label V1_start1_before
date -u +%FT%T.%3NZ > $OUT/start1/run_start_utc.txt
python3 $W --vae-dir "$SGLANG_YUE2_VAE_DIR" --manifest $A/latents_manifest.jsonl --out-dir $OUT/start1 --reps 3 --core 1024 --halo 16 --variant V1 --start 1 --save-outputs > $OUT/start1/worker.log 2>&1
RC1=$?
date -u +%FT%T.%3NZ > $OUT/start1/run_end_utc.txt
echo "V1 start1 rc=$RC1"
python3 $SNAP --out $OUT/cache_state_start1_after.json --label V1_start1_after
if [ $RC1 -ne 0 ]; then echo 'FAIL V1 start1'; exit $RC1; fi
date -u +%FT%T.%3NZ > $OUT/start2/run_start_utc.txt
python3 $W --vae-dir "$SGLANG_YUE2_VAE_DIR" --manifest $A/latents_manifest.jsonl --out-dir $OUT/start2 --reps 2 --core 1024 --halo 16 --variant V1 --start 2 --save-outputs > $OUT/start2/worker.log 2>&1
RC2=$?
date -u +%FT%T.%3NZ > $OUT/start2/run_end_utc.txt
echo "V1 start2 rc=$RC2"
python3 $SNAP --out $OUT/cache_state_start2_after.json --label V1_start2_after
date -u +%FT%T.%3NZ > $OUT/run_end_utc.txt
if [ $RC2 -ne 0 ]; then echo 'FAIL V1 start2'; exit $RC2; fi
echo 'V1 PAIR DONE'