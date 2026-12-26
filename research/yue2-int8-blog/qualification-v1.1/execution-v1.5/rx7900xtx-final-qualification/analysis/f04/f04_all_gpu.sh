#!/usr/bin/env bash
# F04 single-lock chain: diag2 (legacy reference env) -> corrected verify -> extended verify -> forced replay -> compare
set -uo pipefail
source /home/rocm/yue2-int8-blog-1.4/runtime-rocm101/activate_rocm101.sh
D=/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.4/rx7900xtx-wsl2-int8-only
E=/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.5/rx7900xtx-final-qualification
export YUE2_QUAL_STATE=/home/rocm/yue2-int8-blog-1.4/state-v15
source $D/env_v14.sh
echo "=== all_gpu start $(date -u +%FT%TZ) ===" >> $E/logs/f04_all_gpu.log
SGLANG_YUE2_INT8_QUANT_REF=legacy $YUE2_PYTHON $E/analysis/f04/f04_diag2.py >> $E/logs/f04_diag2.log 2>&1
echo "diag2 rc=$? $(date -u +%T)" >> $E/logs/f04_all_gpu.log
bash $E/analysis/f04/f04_post_diag.sh
echo "=== all_gpu done $(date -u +%FT%TZ) ===" >> $E/logs/f04_all_gpu.log