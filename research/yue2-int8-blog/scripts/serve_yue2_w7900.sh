#!/usr/bin/env bash
# Launch the pinned YuE2 SGLang server on Radeon PRO W7900 (gfx1100).
# Usage: serve_yue2_w7900.sh {bf16|int8} [extra sglang serve args...]
set -euo pipefail

MODE="${1:-bf16}"
shift || true
PORT="${PORT:-30065}"
OUT_DIR="${OUT_DIR:-/root/work/server_out}"
LOG="${LOG:-/root/work/logs/server_${MODE}.log}"
REPO="${SGLANG_REPO:-/root/work/sglang-yue2}"
FF="${FLASH_FLOAT_REPO:-/root/work/flash-float-jit-kernels}"
MODEL_ROOT="${MODEL_ROOT:-/root/models}"
INT8_LINK_ROOT="${INT8_LINK_ROOT:-/root/models_int8}"

export PATH="/root/work/bin:${PATH}"
export PYTHONPATH="${REPO}/python:${FF}${PYTHONPATH:+:${PYTHONPATH}}"
export FLASH_FLOAT_JIT_ROOT="${FF}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-/root/work/torch_extensions}"
export SGLANG_YUE2_VAE_DIR="${SGLANG_YUE2_VAE_DIR:-${MODEL_ROOT}/YuE2-Vae}"
export SGLANG_YUE2_BASE_MODEL="${SGLANG_YUE2_BASE_MODEL:-${MODEL_ROOT}/YuE2-3B}"
export SGLANG_YUE2_JIT_GEMV="${SGLANG_YUE2_JIT_GEMV:-1}"
export SGLANG_YUE2_FAST_SAMPLER="${SGLANG_YUE2_FAST_SAMPLER:-1}"
export SGLANG_YUE2_EAGER_DECODE="${SGLANG_YUE2_EAGER_DECODE:-auto}"
export SGLANG_YUE2_NAR_QUERY_CHUNK="${SGLANG_YUE2_NAR_QUERY_CHUNK:-auto}"
export SGLANG_YUE2_FAST_NAR="${SGLANG_YUE2_FAST_NAR:-1}"
export SGLANG_YUE2_SESSION="${SGLANG_YUE2_SESSION:-1}"
# MIOpen: heuristic find mode avoids exhaustive per-shape solver search.  The
# PyTorch cudnn.benchmark toggle is slower for YuE2's variable-length 1-D convs.
export MIOPEN_FIND_MODE="${MIOPEN_FIND_MODE:-FAST}"
export SGLANG_USE_ROCM_CUDNN_BENCHMARK="${SGLANG_USE_ROCM_CUDNN_BENCHMARK:-0}"
export OMP_WAIT_POLICY="${OMP_WAIT_POLICY:-passive}"
export GOMP_SPINCOUNT="${GOMP_SPINCOUNT:-0}"
export KMP_BLOCKTIME="${KMP_BLOCKTIME:-0}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

if [ "${MODE}" = "int8" ]; then
  # The registry identifies YuE2 by the model directory basename ("yue2-3b");
  # the INT8 delta lives in a symlink with that canonical basename.
  if [ ! -e "${INT8_LINK_ROOT}/yue2-3b" ]; then
    mkdir -p "${INT8_LINK_ROOT}"
    ln -sfn "${MODEL_ROOT}/YuE2-3B-int8-h128" "${INT8_LINK_ROOT}/yue2-3b"
  fi
  export MODEL_PATH="${INT8_MODEL_PATH:-${INT8_LINK_ROOT}/yue2-3b}"
  export SGLANG_YUE2_INT8=1
  export SGLANG_YUE2_INT8_SCOPE="${SGLANG_YUE2_INT8_SCOPE:-all}"
  export SGLANG_YUE2_INT8_LM_HEAD="${SGLANG_YUE2_INT8_LM_HEAD:-0}"
  export SGLANG_YUE2_INT8_KEEP_BF16="${SGLANG_YUE2_INT8_KEEP_BF16:-*.v,17.down,9.down,16.down}"
  export SGLANG_YUE2_INT8_FUSED_QUANT="${SGLANG_YUE2_INT8_FUSED_QUANT:-1}"
else
  export MODEL_PATH="${BF16_MODEL_PATH:-${MODEL_ROOT}/YuE2-3B}"
  export SGLANG_YUE2_INT8=0
  unset SGLANG_YUE2_INT8_SCOPE SGLANG_YUE2_INT8_LM_HEAD SGLANG_YUE2_INT8_KEEP_BF16 SGLANG_YUE2_INT8_FUSED_QUANT || true
fi

mkdir -p "$(dirname "${LOG}")" "${OUT_DIR}"
cd "${OUT_DIR}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec setsid python3 "${SCRIPT_DIR}/sglang_entry.py" serve \
  --model-path "${MODEL_PATH}" \
  --host 127.0.0.1 --port "${PORT}" \
  --num-gpus 1 --ulysses-degree 1 --ring-degree 1 \
  --warmup-mode off "$@" >"${LOG}" 2>&1
