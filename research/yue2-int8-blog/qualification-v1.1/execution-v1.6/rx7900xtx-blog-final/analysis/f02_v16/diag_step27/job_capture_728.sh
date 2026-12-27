#!/usr/bin/env bash
set -euo pipefail
source /home/rocm/yue2-int8-blog-1.4/runtime-rocm101/activate_rocm101.sh
export PYTHONPATH=/home/rocm/yue2-int8-blog-1.4/src/sglang/python:/home/rocm/yue2-int8-blog-1.4/src/flash-float
F=/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final
D=$F/analysis/f02_v16/diag_step27
echo "=== f02 diag 728 capture start $(date -u +%FT%TZ) ==="
python3 $D/diag_capture_728.py --arm R --out-dir $D/out728_R --graph-steps 725 --capture-steps 5
echo "=== R done $(date -u +%FT%TZ) ==="
python3 $D/diag_capture_728.py --arm B0 --out-dir $D/out728_B0 --graph-steps 725 --capture-steps 5
echo "=== f02 diag 728 capture done $(date -u +%FT%TZ) ==="
