#!/usr/bin/env bash
set -euo pipefail
source /home/rocm/yue2-int8-blog-1.4/runtime-rocm101/activate_rocm101.sh
export PYTHONPATH=/home/rocm/yue2-int8-blog-1.4/src/sglang/python:/home/rocm/yue2-int8-blog-1.4/src/flash-float
F=/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final
D=$F/analysis/f02_v16/diag_step27
echo "=== f02 diag step27 capture start $(date -u +%FT%TZ) ==="
python3 $D/diag_capture_arm.py --arm R --out-dir $D/out_R --steps 30 --kv-steps 26,27,28,30
echo "=== R done $(date -u +%FT%TZ) ==="
python3 $D/diag_capture_arm.py --arm B0 --out-dir $D/out_B0 --steps 30 --kv-steps 26,27,28,30
echo "=== B0 done $(date -u +%FT%TZ) ==="
python3 $D/diag_capture_arm.py --arm B1 --out-dir $D/out_B1 --steps 30 --kv-steps 26,27,28,30
echo "=== f02 diag step27 capture done $(date -u +%FT%TZ) ==="
