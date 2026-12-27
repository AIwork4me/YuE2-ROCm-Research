#!/usr/bin/env bash
# v1.6 F07 fixed-trajectory replay wrapper: source fixed ROCm 10.1 runtime + v1.4 env template,
# then v1.6 F07 overrides and run the replay runner for one arm / a set of trajectories.
# Usage: v16_f07_run_replay.sh <R_legacy|B> <T01,T02,...> [runner args...]
set -euo pipefail
ARM="\${1:?arm}"
TRAJS="\${2:?trajs}"
shift 2 || true
F=/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final
D=/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.4/rx7900xtx-wsl2-int8-only
source /home/rocm/yue2-int8-blog-1.4/runtime-rocm101/activate_rocm101.sh
source "$D/env_v14.sh"
export YUE2_QUAL_STATE=/home/rocm/yue2-int8-blog-1.4/state-v16/f07
export YUE2_CAMPAIGN_REL=execution-v1.6/rx7900xtx-blog-final
export YUE2_CAMPAIGN_ID=YUE2-INT8-1.6-F07-PERF-RB
export YUE2_CAMPAIGN_MODE_FILE="$YUE2_QUAL_STATE/campaign_mode.json"
export SGLANG_YUE2_VAE_DIR="$MODEL_ROOT/YuE2-Vae-legacy"
mkdir -p "$YUE2_QUAL_STATE"
echo "F07 replay wrapper: arm=$ARM trajs=$TRAJS $(date -u +%FT%TZ)"
exec "$YUE2_PYTHON" "$F/scripts/v16_f07_replay_runner.py" --arm "$ARM" --trajs "$TRAJS" "$@"
