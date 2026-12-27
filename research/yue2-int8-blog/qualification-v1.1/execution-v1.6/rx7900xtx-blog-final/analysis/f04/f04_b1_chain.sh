#!/usr/bin/env bash
# F04 B1 time-boxed chain: extended verify rerun -> B1 verify -> B1 replay -> B1 comparisons
set -uo pipefail
source /home/rocm/yue2-int8-blog-1.4/runtime-rocm101/activate_rocm101.sh
D=/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.4/rx7900xtx-wsl2-int8-only
E=/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.5/rx7900xtx-final-qualification
export YUE2_QUAL_STATE=/home/rocm/yue2-int8-blog-1.4/state-v15
source $D/env_v14.sh
LOG=$E/logs/f04_b1_chain.log
ROOT=$E/analysis/f04/forced_replay
echo "=== b1_chain start $(date -u +%FT%TZ) ===" >> $LOG
$YUE2_PYTHON $E/analysis/f04/f04_extended_verify.py >> $LOG 2>&1
echo "extended_verify rc=$? $(date -u +%T)" >> $LOG
$YUE2_PYTHON $E/analysis/f04/f04_b1_verify.py >> $LOG 2>&1
echo "b1_verify rc=$? $(date -u +%T)" >> $LOG
mkdir -p $ROOT/B1
$YUE2_PYTHON $E/scripts/f04_forced_replay_worker_b1.py --arm B \
  --trajectory-dir /home/rocm/yue2-int8-blog-1.4/state-v14/wsb/candidates/B/B_p187_c0 \
  --out-dir $ROOT/B1 \
  --base-model /home/rocm/yue2-int8-blog-1.4/models/YuE2-3B \
  --int8-model /home/rocm/yue2-int8-blog-1.4/models_int8/yue2-3b \
  --vae-dir /home/rocm/yue2-int8-blog-1.4/models/YuE2-Vae-legacy --max-semantic 0 >> $LOG 2>&1
echo "b1_replay rc=$? $(date -u +%T)" >> $LOG
$YUE2_PYTHON $E/analysis/f04/f04_b1_compare.py >> $LOG 2>&1
echo "b1_compare rc=$? $(date -u +%T)" >> $LOG
echo "=== b1_chain done $(date -u +%FT%TZ) ===" >> $LOG