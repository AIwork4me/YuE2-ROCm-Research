#!/usr/bin/env bash
set -euo pipefail
source /home/rocm/yue2-int8-blog-1.4/runtime-rocm101/activate_rocm101.sh
export PYTHONPATH=/home/rocm/yue2-int8-blog-1.4/src/sglang/python:/home/rocm/yue2-int8-blog-1.4/src/flash-float
F=/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final
D=$F/analysis/f02_v16/diag_step27
echo "=== f02 diag intervention start $(date -u +%FT%TZ) ==="
python3 $D/diag_intervention.py --arm B0 --inject-from R --trigger-step 27 --trigger-ord 104 --steps 45 --out-dir $D/intervene_B0_fixR
echo "=== B0_fixR done $(date -u +%FT%TZ) ==="
python3 $D/diag_intervention.py --arm R --inject-from B0 --trigger-step 27 --trigger-ord 104 --steps 45 --out-dir $D/intervene_R_injectB0
echo "=== f02 diag intervention done $(date -u +%FT%TZ) ==="
