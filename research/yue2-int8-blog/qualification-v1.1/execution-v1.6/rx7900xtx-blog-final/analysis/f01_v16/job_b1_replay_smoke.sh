#!/usr/bin/env bash
set -euo pipefail
source /home/rocm/yue2-int8-blog-1.4/runtime-rocm101/activate_rocm101.sh
export PYTHONPATH=/home/rocm/yue2-int8-blog-1.4/src/sglang/python:/home/rocm/yue2-int8-blog-1.4/src/flash-float
F=/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final
cp /mnt/c/Users/Rocm/Desktop/YuE2/v16ops/f01/f01_forced_replay_worker_b1_v16.py $F/scripts/f01_forced_replay_worker_b1_v16.py
python3 $F/scripts/f01_forced_replay_worker_b1_v16.py --trajectory-dir /home/rocm/yue2-int8-blog-1.4/state-v14/wsb/candidates/B/B_p187_c0 --out-dir $F/analysis/f01_v16/forced_replay/smoke --base-model /home/rocm/yue2-int8-blog-1.4/models/YuE2-3B --int8-model /home/rocm/yue2-int8-blog-1.4/models_int8/yue2-3b --vae-dir /home/rocm/yue2-int8-blog-1.4/models/YuE2-Vae-legacy --max-steps 48 --build-kind audit
