#!/usr/bin/env bash
# v1.6 F07 driver wrapper: source fixed ROCm 10.1 runtime + v1.4 env template, then v1.6 F07 overrides.
# Usage: v16_f07_run_perf.sh <chunk_id> [driver args...]
set -euo pipefail
CHUNK="\${1:?chunk id}"
shift || true
F=/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final
D=/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.4/rx7900xtx-wsl2-int8-only
source /home/rocm/yue2-int8-blog-1.4/runtime-rocm101/activate_rocm101.sh
source "$D/env_v14.sh"
# --- v1.6 F07 campaign overrides (after env_v14 frozen v1.4 defaults) ---
export YUE2_QUAL_STATE=/home/rocm/yue2-int8-blog-1.4/state-v16/f07
export YUE2_CAMPAIGN_REL=execution-v1.6/rx7900xtx-blog-final
export YUE2_CAMPAIGN_ID=YUE2-INT8-1.6-F07-PERF-RB
export YUE2_CAMPAIGN_MODE_FILE="$YUE2_QUAL_STATE/campaign_mode.json"
export SGLANG_YUE2_VAE_DIR="$MODEL_ROOT/YuE2-Vae-legacy"
mkdir -p "$YUE2_QUAL_STATE"
echo "F07 wrapper: campaign=$YUE2_CAMPAIGN_ID state=$YUE2_QUAL_STATE chunk=$CHUNK"
exec "$YUE2_PYTHON" "$F/scripts/v16_f07_ablation_driver.py" --chunk "$CHUNK" "$@"
