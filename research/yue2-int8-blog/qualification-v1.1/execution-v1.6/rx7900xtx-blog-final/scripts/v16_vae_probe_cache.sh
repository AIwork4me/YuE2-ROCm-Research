#!/usr/bin/env bash
# F04 probe: does the inherited (copied) v1.5 V0 MIOpen find-db make a known shape's first call cheap?
set -uo pipefail
F=/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final
D=/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.4/rx7900xtx-wsl2-int8-only
OUT=$F/analysis/f04_vae_v16/probe_v0_cache
mkdir -p $OUT
source /home/rocm/yue2-int8-blog-1.4/runtime-rocm101/activate_rocm101.sh >/dev/null 2>&1
source $D/env_v14.sh >/dev/null 2>&1
unset MIOPEN_FIND_MODE
export MIOPEN_USER_DB_PATH=$F/analysis/f04_vae_v16/miopen_cache_v0/user_db
export MIOPEN_CUSTOM_CACHE_DIR=$F/analysis/f04_vae_v16/miopen_cache_v0/custom
export SGLANG_USE_ROCM_CUDNN_BENCHMARK=0
export SGLANG_YUE2_VAE_DIR=$MODEL_ROOT/YuE2-Vae-legacy
echo MIOPEN_FIND_MODE=${MIOPEN_FIND_MODE-<unset>} DB=$MIOPEN_USER_DB_PATH
date -u +%FT%T.%3NZ > $OUT/run_start_utc.txt
python3 $F/scripts/v16_vae_probe_cache.py --out $OUT 2>&1 | tee $OUT/probe.log
rc=${PIPESTATUS[0]}
date -u +%FT%T.%3NZ > $OUT/run_end_utc.txt
echo probe exit=$rc
exit $rc