#!/usr/bin/env bash
# v1.5 F10 R/B performance ablation server launcher (Windows+WSL2, ROCm 10.1.0, RX 7900 XTX 24GB).
# Adapted from D/scripts/serve_yue2_qual.sh (v1.4 B-only) for v1.5 F10 only.
# Usage: f10_serve_yue2_perf.sh <B|R_legacy|R_exact> [extra sglang serve args...]
set -euo pipefail
ARM="${1:?arm required (B|R_legacy|R_exact)}"
shift || true
case "$ARM" in
  B|R_legacy|R_exact) ;;
  *) echo "f10 perf server: arm '$ARM' not allowed" >&2; exit 2 ;;
esac
: "${PORT:?PORT required}"
: "${OUT_DIR:?OUT_DIR required}"
: "${LOG:?LOG required}"
: "${SGLANG_REPO:?SGLANG_REPO required}"
: "${FLASH_FLOAT_REPO:?FLASH_FLOAT_REPO required}"
: "${MODEL_ROOT:?MODEL_ROOT required}"
: "${INT8_LINK_ROOT:?INT8_LINK_ROOT required}"
: "${YUE2_PYTHON:?YUE2_PYTHON required}"
: "${YUE2_CAMPAIGN_REL:?YUE2_CAMPAIGN_REL required}"
: "${YUE2_CAMPAIGN_ID:?YUE2_CAMPAIGN_ID required}"
: "${INT8_MODEL_PATH:?INT8_MODEL_PATH required}"

[ "$YUE2_CAMPAIGN_REL" = "execution-v1.5/rx7900xtx-final-qualification" ] || { echo "bad campaign_rel" >&2; exit 2; }
[ "$YUE2_CAMPAIGN_ID" = "YUE2-INT8-1.5-PERF-RB" ] || { echo "bad campaign_id" >&2; exit 2; }

# Fixed environment identical to v1.4 B, except the activation quantization implementation switch.
export USE_INT8=1
export SGLANG_YUE2_INT8=1 SGLANG_YUE2_INT8_SCOPE=all
export SGLANG_YUE2_INT8_LM_HEAD=0
export SGLANG_YUE2_INT8_KEEP_BF16='*.v,17.down,9.down,16.down'
export SGLANG_YUE2_JIT_GEMV=1
export SGLANG_YUE2_FAST_SAMPLER=1 SGLANG_YUE2_STEP_GRAPH=1
export SGLANG_YUE2_EAGER_DECODE=auto SGLANG_YUE2_FAST_NAR=1
export SGLANG_YUE2_SESSION=1 SGLANG_YUE2_NAR_QUERY_CHUNK=auto
export SGLANG_YUE2_VELOCITY_GRAPH=1
export MIOPEN_FIND_MODE=FAST SGLANG_USE_ROCM_CUDNN_BENCHMARK=0
export OMP_WAIT_POLICY=passive GOMP_SPINCOUNT=0 KMP_BLOCKTIME=0
export SGLANG_YUE2_VAE_DIR="${MODEL_ROOT}/YuE2-Vae-legacy"
export SGLANG_YUE2_BASE_MODEL="${MODEL_ROOT}/YuE2-3B"
export SGLANG_YUE2_WORKER_IDENTITY_FILE="${SGLANG_YUE2_WORKER_IDENTITY_FILE:-${OUT_DIR}/worker_identity_${PORT}.json}"
export PATH="$(dirname "$YUE2_PYTHON"):${PATH}"
export PYTHONPATH="${SGLANG_REPO}/python:${FLASH_FLOAT_REPO}"
export FLASH_FLOAT_JIT_ROOT="${FLASH_FLOAT_REPO}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

# --- THE ONLY DIFFERENCE BETWEEN ARMS: activation quantization implementation ---
# B           : HIP fused activation quantization (quantize_act_h128; B0 kernel unchanged)
# R_legacy    : author original Python activation quantization (pre-F04: bf16 matmul rotation + scalar division)
# R_exact     : v1.5 F04 corrected exact Python reference (fp64 rotation, corrected fp32 scale division)
case "$ARM" in
  B)
    export SGLANG_YUE2_INT8_FUSED_QUANT=1
    unset SGLANG_YUE2_INT8_QUANT_REF || true
    ;;
  R_legacy)
    export SGLANG_YUE2_INT8_FUSED_QUANT=0
    export SGLANG_YUE2_INT8_QUANT_REF=legacy
    ;;
  R_exact)
    export SGLANG_YUE2_INT8_FUSED_QUANT=0
    export SGLANG_YUE2_INT8_QUANT_REF=exact
    ;;
esac

# B-only server must use the published delta link, never an online-quant fallback.
link="${INT8_LINK_ROOT}/yue2-3b"
if [ ! -L "$link" ]; then
  echo "missing INT8 delta symlink: $link" >&2
  exit 2
fi
real="$(readlink -f "$link")"
want="$(readlink -f "$INT8_MODEL_PATH")"
if [ "$real" != "$want" ] || [ ! -f "$link/ar_int8.safetensors" ] || [ ! -f "$link/quant_config.json" ]; then
  echo "INT8 delta link mismatch: $real != $want" >&2
  exit 2
fi
if [ ! -f "$SGLANG_YUE2_VAE_DIR/config.json" ] || [ ! -f "$SGLANG_YUE2_VAE_DIR/model.safetensors" ]; then
  echo "legacy VAE missing" >&2
  exit 2
fi

mkdir -p "$(dirname "$LOG")" "$OUT_DIR" "$(dirname "$SGLANG_YUE2_WORKER_IDENTITY_FILE")"
rm -f "$SGLANG_YUE2_WORKER_IDENTITY_FILE"
cd "$OUT_DIR"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Cheap guard in a child: exact ROCm 10.1 runtime and real RX 7900 XTX identity.
"$YUE2_PYTHON" - <<'PY' >>"$LOG" 2>&1
import os, platform, sys, torch
assert torch.__version__ == "2.14.0+rocm10.1.0", torch.__version__
assert torch.version.hip and torch.version.hip.startswith("7.16"), torch.version.hip
assert torch.version.cuda is None and torch.cuda.is_available()
p = torch.cuda.get_device_properties(0)
assert p.name == "AMD Radeon RX 7900 XTX", p.name
assert p.gcnArchName.startswith("gfx1100"), p.gcnArchName
assert int(p.total_memory) == 25728102400, p.total_memory
assert "microsoft-standard-wsl2" in platform.release().lower(), platform.release()
assert os.path.exists("/dev/dxg") and not os.path.exists("/dev/kfd")
print("V15_F10_SERVER_RUNTIME_OK", torch.__version__, torch.version.hip, p.name, p.gcnArchName, p.total_memory, file=sys.stderr)
PY

exec "$YUE2_PYTHON" "${SCRIPT_DIR}/f10_sglang_entry.py" serve \
  --model-path "${INT8_LINK_ROOT}/yue2-3b" \
  --host 127.0.0.1 --port "${PORT}" \
  --num-gpus 1 --ulysses-degree 1 --ring-degree 1 \
  --warmup-mode off "$@" >"${LOG}" 2>&1
