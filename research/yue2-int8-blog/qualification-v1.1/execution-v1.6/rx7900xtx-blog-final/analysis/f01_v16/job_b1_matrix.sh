#!/usr/bin/env bash
set -euo pipefail
source /home/rocm/yue2-int8-blog-1.4/runtime-rocm101/activate_rocm101.sh
export PYTHONPATH=/home/rocm/yue2-int8-blog-1.4/src/sglang/python:/home/rocm/yue2-int8-blog-1.4/src/flash-float
F=/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final
cp /mnt/c/Users/Rocm/Desktop/YuE2/v16ops/f01/b1_synthetic_matrix_verify.py $F/analysis/f01_v16/b1_synthetic_matrix_verify.py
python3 $F/analysis/f01_v16/b1_synthetic_matrix_verify.py
