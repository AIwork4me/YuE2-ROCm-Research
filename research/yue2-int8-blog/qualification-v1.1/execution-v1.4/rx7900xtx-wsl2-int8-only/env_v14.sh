#!/usr/bin/env bash
# execution-v1.4 / rx7900xtx-wsl2-int8-only — fixed environment template (DRAFT for lead review).
# Source AFTER activating the isolated ROCm 10.1.0 generator venv for this campaign, e.g.:
#   export YUE2_ROCM101_ROOT=/home/rocm/yue2-int8-blog-1.4/runtime-rocm101
#   source "$YUE2_ROCM101_ROOT/activate_rocm101.sh"
#   source .../execution-v1.4/rx7900xtx-wsl2-int8-only/DRAFT_env_v14.sh
# No v1.2/v1.3 state, no /opt/rocm, no /opt/venv is referenced here.
# The fixed protocol values below are assigned unconditionally (an inherited environment
# cannot override them). Preflight/validators must re-assert every value in a child process.

# ---- paths (override before sourcing if the frozen layout differs) ----
: "${YUE2_ROOT:=/home/rocm/yue2-int8-blog-1.4}"
: "${YUE2_ROCM101_ROOT:=$YUE2_ROOT/runtime-rocm101}"
: "${YUE2_QUAL_STATE:=$YUE2_ROOT/state-v14}"
: "${MODEL_ROOT:=$YUE2_ROOT/models}"
: "${SGLANG_REPO:=$YUE2_ROOT/src/sglang}"
: "${FLASH_FLOAT_REPO:=$YUE2_ROOT/src/flash-float}"
: "${WSB_EVAL_ROOT:=$YUE2_ROOT/assets/wsb_eval_rocm}"
: "${INT8_LINK_ROOT:=$YUE2_ROOT/models_int8}"
: "${Q3O_MODEL_DIR:=$MODEL_ROOT/Qwen3-Omni-30B-A3B-Instruct}"
: "${WSB_MANIFEST:=$YUE2_QUAL_STATE/inputs/reproduction_manifest.jsonl}"
: "${YUE2_UPSTREAM_SONG:=$YUE2_QUAL_STATE/inputs/upstream_song.json}"
: "${YUE2_CAMPAIGN_MODE_FILE:=$YUE2_QUAL_STATE/campaign_mode.json}"
export YUE2_ROOT YUE2_ROCM101_ROOT YUE2_QUAL_STATE MODEL_ROOT SGLANG_REPO FLASH_FLOAT_REPO
export WSB_EVAL_ROOT INT8_LINK_ROOT Q3O_MODEL_DIR WSB_MANIFEST YUE2_UPSTREAM_SONG YUE2_CAMPAIGN_MODE_FILE

# ---- v1.4 identity: fixed, not inherited ----
export YUE2_CAMPAIGN_REL=execution-v1.4/rx7900xtx-wsl2-int8-only
export YUE2_CAMPAIGN_ID=YUE2-INT8-1.4-RX7900XTX-WSL2-B
export YUE2_ARMS=B
export YUE2_SCORE_METRICS=per,songbench,mulan,allmusiccaps,q3o
export YUE2_EXPECT_ROCM=rocm10.1.0
export YUE2_PYTHON="$YUE2_ROCM101_ROOT/venv/bin/python3"

# ---- frozen B variant (mission section 5) ----
export USE_INT8=1
export SGLANG_YUE2_INT8=1 SGLANG_YUE2_INT8_SCOPE=all
export SGLANG_YUE2_INT8_LM_HEAD=0
export SGLANG_YUE2_INT8_KEEP_BF16='*.v,17.down,9.down,16.down'
export SGLANG_YUE2_INT8_FUSED_QUANT=1 SGLANG_YUE2_JIT_GEMV=1
export SGLANG_YUE2_FAST_SAMPLER=1 SGLANG_YUE2_STEP_GRAPH=1
export SGLANG_YUE2_EAGER_DECODE=auto SGLANG_YUE2_FAST_NAR=1
export SGLANG_YUE2_SESSION=1 SGLANG_YUE2_NAR_QUERY_CHUNK=auto
export SGLANG_YUE2_VELOCITY_GRAPH=1
export MIOPEN_FIND_MODE=FAST SGLANG_USE_ROCM_CUDNN_BENCHMARK=0
export OMP_WAIT_POLICY=passive GOMP_SPINCOUNT=0 KMP_BLOCKTIME=0

# ---- models: legacy VAE is the only allowed VAE; delta link is verified by preflight ----
export SGLANG_YUE2_BASE_MODEL="$MODEL_ROOT/YuE2-3B"
export SGLANG_YUE2_VAE_DIR="$MODEL_ROOT/YuE2-Vae-legacy"
export INT8_MODEL_PATH="$MODEL_ROOT/YuE2-3B-int8-h128"

# ---- per-campaign cache/state isolation (never reuse v1.3 caches) ----
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$YUE2_ROCM101_ROOT/torch_extensions}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$YUE2_ROCM101_ROOT/triton_cache}"
export MIOPEN_USER_DB_PATH="${MIOPEN_USER_DB_PATH:-$YUE2_ROCM101_ROOT/miopen_cache/user_db}"
export MIOPEN_CUSTOM_CACHE_DIR="${MIOPEN_CUSTOM_CACHE_DIR:-$YUE2_ROCM101_ROOT/miopen_cache/custom}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$YUE2_ROCM101_ROOT/xdg_cache}"
export YUE2_GPU_LOCK="$YUE2_QUAL_STATE/gpu_shared.lock"
export PYTHONPATH="$SGLANG_REPO/python:$FLASH_FLOAT_REPO"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1

# ---- scheduler: one request at a time (BS=1, concurrency=1); initial supervisor batch = 2 ----
export YUE2_BATCH_SIZE=2

# ---- v1.4 24GB source capacity gate (patch 0003), frozen before formal runs ----
export SGLANG_YUE2_CAPACITY_24GB=1
export SGLANG_YUE2_VELOCITY_GRAPH_SHAPES=1
export SGLANG_YUE2_GRAPH_IDLE_SESSIONS=1
export SGLANG_YUE2_CAPACITY_FREE_NAR_FUSED=0
export SGLANG_YUE2_MEMORY_LOG=1

# ---- 24 GB capacity policy: frozen AFTER probes; do not invent values here ----
# export Q3O_PLACEMENT_MODE=layered      # choose from design/CAPACITY_POLICY_24GB.json after probe
# export Q3O_RESERVE_GIB=<measured>       # never inherit the 48 GB values (4.5/4.0)

# ---- fail-closed guards (do not weaken) ----
unset HSA_OVERRIDE_GFX_VERSION MICOS_OLD_ENV_FLAG ROCM_PATH HIP_PATH HIP_CLANG_PATH PYTHONHOME
case "${LD_LIBRARY_PATH:-}" in *'/opt/rocm'*|*'/opt/venv'*) echo "env_v14: old ROCm/venv LD_LIBRARY_PATH refused" >&2; return 1 2>/dev/null || exit 1;; esac
if [ ! -x "$YUE2_PYTHON" ]; then echo "env_v14: missing $YUE2_PYTHON (activate the isolated ROCm 10.1 runtime first)" >&2; return 1 2>/dev/null || exit 1; fi
if [ "$YUE2_CAMPAIGN_REL" != "execution-v1.4/rx7900xtx-wsl2-int8-only" ] || [ "$YUE2_CAMPAIGN_ID" != "YUE2-INT8-1.4-RX7900XTX-WSL2-B" ]; then echo "env_v14: campaign identity mismatch" >&2; return 1 2>/dev/null || exit 1; fi
echo "env_v14 loaded: $YUE2_CAMPAIGN_ID ($YUE2_CAMPAIGN_REL), state=$YUE2_QUAL_STATE"
