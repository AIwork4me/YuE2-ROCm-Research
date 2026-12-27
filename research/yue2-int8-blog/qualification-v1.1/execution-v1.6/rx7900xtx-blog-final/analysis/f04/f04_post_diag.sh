#!/usr/bin/env bash
# F04 post-diagnostic chain: corrected verify -> extended verify -> forced replay (B, R, R_old) -> compare
set -uo pipefail
source /home/rocm/yue2-int8-blog-1.4/runtime-rocm101/activate_rocm101.sh
D=/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.4/rx7900xtx-wsl2-int8-only
E=/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.5/rx7900xtx-final-qualification
export YUE2_QUAL_STATE=/home/rocm/yue2-int8-blog-1.4/state-v15
source $D/env_v14.sh
LOG=$E/logs/f04_post_diag.log
ROOT=$E/analysis/f04/forced_replay
echo "=== post_diag start $(date -u +%FT%TZ) ===" >> $LOG

echo "[1] corrected verify $(date -u +%T)" >> $LOG
$YUE2_PYTHON $D/scripts/verify_int8_activation_numerics.py \
  --trajectory-dir /home/rocm/yue2-int8-blog-1.4/state-v14/wsb/candidates/B/B_p187_c0 \
  --out $E/analysis/f04/corrected_reference_verify.json \
  --base-model /home/rocm/yue2-int8-blog-1.4/models/YuE2-3B \
  --int8-model /home/rocm/yue2-int8-blog-1.4/models_int8/yue2-3b \
  --vae-dir /home/rocm/yue2-int8-blog-1.4/models/YuE2-Vae-legacy --steps 8 >> $LOG 2>&1
echo "corrected_verify rc=$? $(date -u +%T)" >> $LOG

echo "[2] extended verify $(date -u +%T)" >> $LOG
$YUE2_PYTHON $E/analysis/f04/f04_extended_verify.py >> $LOG 2>&1
echo "extended_verify rc=$? $(date -u +%T)" >> $LOG

mkdir -p $ROOT/B $ROOT/R $ROOT/R_old
for ARM in B R; do
  echo "[3] forced replay $ARM $(date -u +%T)" >> $LOG
  SGLANG_YUE2_INT8_QUANT_REF=exact $YUE2_PYTHON $E/scripts/forced_replay_worker.py --arm $ARM \
    --trajectory-dir /home/rocm/yue2-int8-blog-1.4/state-v14/wsb/candidates/B/B_p187_c0 \
    --out-dir $ROOT/$ARM \
    --base-model /home/rocm/yue2-int8-blog-1.4/models/YuE2-3B \
    --int8-model /home/rocm/yue2-int8-blog-1.4/models_int8/yue2-3b \
    --vae-dir /home/rocm/yue2-int8-blog-1.4/models/YuE2-Vae-legacy --max-semantic 0 >> $LOG 2>&1
  echo "replay_$ARM rc=$? $(date -u +%T)" >> $LOG
done
echo "[3] forced replay R_old (SGLANG_YUE2_INT8_QUANT_REF=legacy) $(date -u +%T)" >> $LOG
SGLANG_YUE2_INT8_QUANT_REF=legacy $YUE2_PYTHON $E/scripts/forced_replay_worker.py --arm R \
  --trajectory-dir /home/rocm/yue2-int8-blog-1.4/state-v14/wsb/candidates/B/B_p187_c0 \
  --out-dir $ROOT/R_old \
  --base-model /home/rocm/yue2-int8-blog-1.4/models/YuE2-3B \
  --int8-model /home/rocm/yue2-int8-blog-1.4/models_int8/yue2-3b \
  --vae-dir /home/rocm/yue2-int8-blog-1.4/models/YuE2-Vae-legacy --max-semantic 0 >> $LOG 2>&1
echo "replay_R_old rc=$? $(date -u +%T)" >> $LOG

echo "[4] compare $(date -u +%T)" >> $LOG
$YUE2_PYTHON $E/analysis/f04/f04_replay_compare.py >> $LOG 2>&1
echo "compare rc=$? $(date -u +%T)" >> $LOG
echo "=== post_diag done $(date -u +%FT%TZ) ===" >> $LOG