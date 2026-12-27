#!/usr/bin/env bash
set -uo pipefail
F=/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final
PY=/home/rocm/yue2-int8-blog-1.4/assets/wsb_eval_rocm/.venvs/metrics/bin/python
OUT=$F/analysis/f04_vae_v16/quality/logs; mkdir -p $OUT
date -u +%FT%T.%3NZ > $OUT/fallback_v0_start_utc.txt
export WSB_ROCM_TORCH_OVERRIDE=1 WSB_ROCM_ASR_BATCH=1
export OMP_NUM_THREADS=8
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
$PY $F/scripts/v16_vae_fallback_per.py --mode prep
$PY $F/scripts/v16_vae_fallback_per.py --mode probe > $OUT/fallback_v0_probe.log 2>&1
RC=$?
date -u +%FT%T.%3NZ > $OUT/fallback_v0_end_utc.txt
echo fallback_v0 rc=$RC
tail -5 $OUT/fallback_v0_probe.log | cut -c1-300
exit $RC