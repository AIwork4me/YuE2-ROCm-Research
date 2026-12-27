#!/usr/bin/env bash
set -uo pipefail
F=/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final
EVAL_PY=/home/rocm/yue2-int8-blog-1.4/assets/wsb_eval_rocm/.venvs/eval/bin/python
METRICS_PY=/home/rocm/yue2-int8-blog-1.4/assets/wsb_eval_rocm/.venvs/metrics/bin/python
OUT=$F/analysis/f04_vae_v16/quality/logs; mkdir -p $OUT
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
date -u +%FT%T.%3NZ > $OUT/metrics_v0_start_utc.txt
$EVAL_PY $F/scripts/v16_vae_metrics_v0.py --metric songbench > $OUT/metrics_v0_songbench.log 2>&1; echo songbench rc=$?
$METRICS_PY $F/scripts/v16_vae_metrics_v0.py --metric mulan > $OUT/metrics_v0_mulan.log 2>&1; echo mulan rc=$?
$METRICS_PY $F/scripts/v16_vae_metrics_v0.py --metric allmusiccaps > $OUT/metrics_v0_allmusiccaps.log 2>&1; echo allmusiccaps rc=$?
date -u +%FT%T.%3NZ > $OUT/metrics_v0_end_utc.txt
ls -la $F/analysis/f04_vae_v16/quality/metrics_v0/