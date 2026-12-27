#!/usr/bin/env bash
set -euo pipefail
source /home/rocm/yue2-int8-blog-1.4/runtime-rocm101/activate_rocm101.sh
export PYTHONPATH=/home/rocm/yue2-int8-blog-1.4/src/sglang/python:/home/rocm/yue2-int8-blog-1.4/src/flash-float
F=/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final
SLOT=${F02_SLOT:?F02_SLOT}
ARM=${F02_ARM:?F02_ARM}
TRAJ=/home/rocm/yue2-int8-blog-1.4/state-v14/wsb/candidates/B/$SLOT
OUT=$F/analysis/f02_v16/indep/$SLOT/$ARM
BASE=/home/rocm/yue2-int8-blog-1.4/models/YuE2-3B
INT8=/home/rocm/yue2-int8-blog-1.4/models_int8/yue2-3b
VAE=/home/rocm/yue2-int8-blog-1.4/models/YuE2-Vae-legacy
mkdir -p $OUT
echo "=== F02 indep $SLOT $ARM start $(date -u +%FT%TZ) ==="
if [ "$ARM" = "B1" ]; then
  python3 $F/scripts/f01_forced_replay_worker_b1_v16.py --trajectory-dir $TRAJ --out-dir $OUT --base-model $BASE --int8-model $INT8 --vae-dir $VAE --build-kind audit
else
  python3 $F/scripts/forced_replay_worker.py --arm $ARM --trajectory-dir $TRAJ --out-dir $OUT --base-model $BASE --int8-model $INT8 --vae-dir $VAE
fi
echo "=== F02 indep $SLOT $ARM done $(date -u +%FT%TZ) ==="
