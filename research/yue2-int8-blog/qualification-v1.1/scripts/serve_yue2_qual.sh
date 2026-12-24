#!/usr/bin/env bash
# Launch one YuE2 SGLang server variant for qualification-v1.1.
# Usage: serve_yue2_qual.sh {A|R|B} [extra sglang serve args...]
# Paths are supplied through environment variables; no machine-local path is
# hard-coded in the published script.
set -euo pipefail

ARM="${1:?arm A/R/B required}"
shift || true
PORT="${PORT:-30065}"
OUT_DIR="${OUT_DIR:?OUT_DIR required}"
LOG="${LOG:?LOG required}"
REPO="${SGLANG_REPO:?SGLANG_REPO required}"
FF="${FLASH_FLOAT_REPO:?FLASH_FLOAT_REPO required}"
MODEL_ROOT="${MODEL_ROOT:?MODEL_ROOT required}"
INT8_LINK_ROOT="${INT8_LINK_ROOT:?INT8_LINK_ROOT required}"
PYTHON_BIN="${YUE2_PYTHON:-python3}"
if [ -n "${YUE2_PYTHON:-}" ]; then
  RUNTIME_BIN="${RUNTIME_BIN:-$(dirname "${YUE2_PYTHON}")}"
else
  RUNTIME_BIN="${RUNTIME_BIN:-${REPO}/../bin}"
fi
WORKER_IDENTITY_FILE="${SGLANG_YUE2_WORKER_IDENTITY_FILE:-${OUT_DIR}/worker_identity_${PORT}.json}"

case "$ARM" in
  A|R|B) ;;
  *) echo "arm must be A, R or B" >&2; exit 2 ;;
esac

export PATH="${RUNTIME_BIN}:${PATH}"
export PYTHONPATH="${REPO}/python:${FF}${PYTHONPATH:+:${PYTHONPATH}}"
export FLASH_FLOAT_JIT_ROOT="${FF}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-${OUT_DIR}/torch_extensions}"
export SGLANG_YUE2_VAE_DIR="${SGLANG_YUE2_VAE_DIR:-${MODEL_ROOT}/YuE2-Vae}"
export SGLANG_YUE2_BASE_MODEL="${SGLANG_YUE2_BASE_MODEL:-${MODEL_ROOT}/YuE2-3B}"
export SGLANG_YUE2_JIT_GEMV="${SGLANG_YUE2_JIT_GEMV:-1}"
export SGLANG_YUE2_FAST_SAMPLER="${SGLANG_YUE2_FAST_SAMPLER:-1}"
export SGLANG_YUE2_EAGER_DECODE="${SGLANG_YUE2_EAGER_DECODE:-auto}"
export SGLANG_YUE2_NAR_QUERY_CHUNK="${SGLANG_YUE2_NAR_QUERY_CHUNK:-auto}"
export SGLANG_YUE2_STEP_GRAPH="${SGLANG_YUE2_STEP_GRAPH:-1}"
export SGLANG_YUE2_FAST_NAR="${SGLANG_YUE2_FAST_NAR:-1}"
export SGLANG_YUE2_SESSION="${SGLANG_YUE2_SESSION:-1}"
export SGLANG_YUE2_WORKER_IDENTITY_FILE="${WORKER_IDENTITY_FILE}"
export MIOPEN_FIND_MODE="${MIOPEN_FIND_MODE:-FAST}"
export SGLANG_USE_ROCM_CUDNN_BENCHMARK="${SGLANG_USE_ROCM_CUDNN_BENCHMARK:-0}"
export OMP_WAIT_POLICY="${OMP_WAIT_POLICY:-passive}"
export GOMP_SPINCOUNT="${GOMP_SPINCOUNT:-0}"
export KMP_BLOCKTIME="${KMP_BLOCKTIME:-0}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

if [ "$ARM" = "A" ]; then
  export MODEL_PATH="${BF16_MODEL_PATH:-${MODEL_ROOT}/YuE2-3B}"
  export SGLANG_YUE2_INT8=0
  unset SGLANG_YUE2_INT8_SCOPE SGLANG_YUE2_INT8_LM_HEAD \
        SGLANG_YUE2_INT8_KEEP_BF16 SGLANG_YUE2_INT8_FUSED_QUANT || true
else
  if [ ! -e "${INT8_LINK_ROOT}/yue2-3b" ]; then
    mkdir -p "${INT8_LINK_ROOT}"
    ln -sfn "${INT8_MODEL_PATH:-${MODEL_ROOT}/YuE2-3B-int8-h128}" "${INT8_LINK_ROOT}/yue2-3b"
  fi
  export MODEL_PATH="${INT8_LINK_ROOT}/yue2-3b"
  export SGLANG_YUE2_INT8=1
  export SGLANG_YUE2_INT8_SCOPE=all
  export SGLANG_YUE2_INT8_LM_HEAD=0
  export SGLANG_YUE2_INT8_KEEP_BF16='*.v,17.down,9.down,16.down'
  if [ "$ARM" = "R" ]; then
    export SGLANG_YUE2_INT8_FUSED_QUANT=0
  else
    export SGLANG_YUE2_INT8_FUSED_QUANT=1
  fi
fi

mkdir -p "$(dirname "${LOG}")" "${OUT_DIR}" "$(dirname "${WORKER_IDENTITY_FILE}")"
rm -f "${WORKER_IDENTITY_FILE}"
cd "${OUT_DIR}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -n "${YUE2_EXPECT_ROCM:-}" ]; then
  "${PYTHON_BIN}" -c 'import os,sys,torch; want=os.environ["YUE2_EXPECT_ROCM"]; have=(torch.__version__.split("+")[-1] if "+" in torch.__version__ else ""); assert have==want, f"runtime {torch.__version__} != required {want}"; assert torch.version.hip and torch.version.hip.startswith("7.16"), torch.version.hip; assert torch.cuda.is_available(); print("ROCM_RUNTIME_OK", torch.__version__, torch.version.hip, torch.cuda.get_device_properties(0).gcnArchName, file=sys.stderr)' >>"${LOG}" 2>&1
fi
exec "${PYTHON_BIN}" "${SCRIPT_DIR}/sglang_entry.py" serve \
  --model-path "${MODEL_PATH}" \
  --host 127.0.0.1 --port "${PORT}" \
  --num-gpus 1 --ulysses-degree 1 --ring-degree 1 \
  --warmup-mode off "$@" >"${LOG}" 2>&1
