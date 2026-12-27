#!/usr/bin/env bash
set -uo pipefail
F=/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final
PY=/home/rocm/yue2-int8-blog-1.4/assets/wsb_eval_rocm/.venvs/metrics/bin/python
OUT=$F/analysis/f04_vae_v16/quality/logs; mkdir -p $OUT
source /home/rocm/yue2-int8-blog-1.4/runtime-rocm101/activate_rocm101.sh >/dev/null 2>&1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
date -u +%FT%T.%3NZ > $OUT/native_v0_start_utc.txt
$PY $F/scripts/v16_vae_native_per.py --phase prepare > $OUT/native_v0_prepare.log 2>&1; echo prepare rc=$?
$PY $F/scripts/v16_vae_native_per.py --phase generate > $OUT/native_v0_generate.log 2>&1; echo generate rc=$?
$PY $F/scripts/v16_vae_native_per.py --phase score > $OUT/native_v0_score.log 2>&1; echo score rc=$?
date -u +%FT%T.%3NZ > $OUT/native_v0_end_utc.txt
tail -3 $OUT/native_v0_prepare.log $OUT/native_v0_generate.log $OUT/native_v0_score.log 2>/dev/null | cut -c1-300