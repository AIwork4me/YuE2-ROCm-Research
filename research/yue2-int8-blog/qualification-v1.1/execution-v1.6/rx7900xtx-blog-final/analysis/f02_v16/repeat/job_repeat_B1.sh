#!/usr/bin/env bash
set -euo pipefail
source /home/rocm/yue2-int8-blog-1.4/runtime-rocm101/activate_rocm101.sh
export PYTHONPATH=/home/rocm/yue2-int8-blog-1.4/src/sglang/python:/home/rocm/yue2-int8-blog-1.4/src/flash-float
F=/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final
TRAJ=/home/rocm/yue2-int8-blog-1.4/state-v14/wsb/candidates/B/B_p187_c0
BASE=/home/rocm/yue2-int8-blog-1.4/models/YuE2-3B
INT8=/home/rocm/yue2-int8-blog-1.4/models_int8/yue2-3b
VAE=/home/rocm/yue2-int8-blog-1.4/models/YuE2-Vae-legacy
OUT=$F/analysis/f02_v16/repeat/B1
mkdir -p $OUT
WORKER=f01_forced_replay_worker_b1_v16.py
ARGS=""
EXTRA=" --build-kind audit"
echo "=== F02 repeat start $(date -u +%FT%TZ) ==="
python3 "$F/scripts/$WORKER" $ARGS --trajectory-dir "$TRAJ" --out-dir "$OUT" --base-model "$BASE" --int8-model "$INT8" --vae-dir "$VAE"$EXTRA
echo "=== F02 repeat done $(date -u +%FT%TZ) ==="
