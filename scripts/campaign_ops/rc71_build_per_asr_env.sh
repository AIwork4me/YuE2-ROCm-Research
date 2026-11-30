#!/usr/bin/env bash
# rc71_build_per_asr_env.sh — RC7.1 M5.1: vLLM-native Qwen3-ASR PER environment.
#
# Reproduces the RC5.1/RC6.1-validated corrected ASR evaluator stack on this
# host (the official ROCm transformer path is a proven PER inflator — see
# reports/w7900_rc5/rc5_1/07_ASR_SOURCE_LEVEL_RCA.md; vLLM 0.19.1 native
# Qwen3ASRForConditionalGeneration is the corrected engine family):
#   torch 2.10.0+rocm7.14.1 (AMD multi-arch index — vllm 0.19.1 pins torch==2.10.0)
#   torchvision 0.25.0+rocm7.14.1, torchaudio 2.10.0+rocm7.14.1
#   vllm==0.19.1 (PyPI, --no-deps + curated ROCm-safe deps below)
#   qwen-asr==0.0.6 (official chunking/prompt/parse utilities)
#
# CUDA-only packages explicitly EXCLUDED (never installed): flashinfer-python,
# flashinfer-cubin, nvidia-*, cuda-python, triton CUDA wheels.
# Idempotent: refuses a non-conforming existing torch; skips finished steps.
set -euo pipefail

WS="${YUE2_WORKSPACE:-/data/yue2}"
VENV="${YUE2_PER_VENV:-$WS/environments/per-asr-vllm}"
AMD_INDEX="https://repo.amd.com/rocm/whl-multi-arch/"
PIP_EXTRA_INDEX="${YUE2_PIP_EXTRA_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}"
LOGDIR="$WS/logs"
mkdir -p "$VENV" "$LOGDIR"

if [ ! -x "$VENV/bin/python" ]; then
  python3.12 -m venv "$VENV"
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -m pip install --quiet --upgrade pip setuptools wheel

echo "[1/5] Guard: conforming torch (2.10.0+rocm*) or absent"
set +e
python - <<'PY'
import sys
try:
    import torch
except ImportError:
    sys.exit(2)
sys.exit(0 if torch.__version__.startswith("2.10.0+rocm") else 1)
PY
guard_rc=$?
set -e
case $guard_rc in
  0|2) echo "  guard OK" ;;
  *) echo "  FATAL: $VENV has non-conforming torch; refusing overwrite" >&2; exit 1 ;;
esac

echo "[2/5] AMD ROCm torch stack for vllm 0.19.1"
python -m pip install \
  --index-url "$AMD_INDEX" --extra-index-url "$PIP_EXTRA_INDEX" \
  "torch[device-gfx1100]==2.10.0+rocm7.14.1" \
  "torchvision[device-gfx1100]==0.25.0+rocm7.14.1" \
  "torchaudio==2.10.0+rocm7.14.1"

echo "[3/5] vllm 0.19.1 (no-deps) + curated ROCm-safe dependencies"
python -m pip install --no-deps "vllm==0.19.1"
python -m pip install \
  --index-url "$PIP_EXTRA_INDEX" \
  "transformers>=4.56.0" \
  "tokenizers>=0.21.1" \
  "protobuf>=5.29.6" \
  regex cachetools psutil sentencepiece numpy "requests>=2.26.0" tqdm blake3 \
  py-cpuinfo "fastapi>=0.115.0" "aiohttp>=3.13.3" "openai>=2.0.0" "pydantic>=2.12.0" \
  "prometheus_client>=0.18.0" pillow "prometheus-fastapi-instrumentator>=7.0.0" \
  "tiktoken>=0.6.0" lm-format-enforcer==0.11.3 "llguidance>=1.3.0,<1.4.0" \
  outlines_core==0.2.11 diskcache==5.6.3 lark==1.2.2 "xgrammar>=0.1.32,<1.0.0" \
  "typing_extensions>=4.10" "filelock>=3.16.1" partial-json-parser "pyzmq>=25.0.0" \
  msgspec "gguf>=0.17.0" "mistral_common[image]>=1.10.0" \
  opencv-python-headless pyyaml six "setuptools>=77.0.3,<81.0.0" einops \
  compressed-tensors==0.15.0.1 depyf==0.20.0 cloudpickle watchfiles \
  python-json-logger ninja pybase64 cbor2 ijson setproctitle \
  "openai-harmony>=0.0.3" "anthropic>=0.71.0" \
  "model-hosting-container-standards>=0.1.13,<1.0.0" mcp \
  "opentelemetry-sdk>=1.27.0" "opentelemetry-api>=1.27.0" \
  "opentelemetry-exporter-otlp>=1.27.0" \
  "opentelemetry-semantic-conventions-ai>=0.4.1" \
  numba==0.61.2 "nvidia-ml-py" "mistral_common" "python-multipart" uvicorn \
  orjson "pillow" "lz4" "cloudpickle" importlib-metadata

echo "[4/5] qwen-asr 0.0.6 (official audio utils + processor)"
python -m pip install --index-url "$PIP_EXTRA_INDEX" "qwen-asr==0.0.6" "soundfile" "librosa"

echo "[5/5] Engine import proof (vllm RocmPlatform + qwen_asr)"
python - <<'PY'
import torch, vllm, qwen_asr
from qwen_asr.inference.utils import normalize_audios, split_audio_into_chunks, parse_asr_output
from qwen_asr.core.transformers_backend.processing_qwen3_asr import Qwen3ASRProcessor
assert torch.__version__.startswith("2.10.0+rocm"), torch.__version__
assert torch.version.hip is not None
print("PER-ASR env OK:", {"torch": torch.__version__, "vllm": vllm.__version__,
                          "qwen_asr": getattr(qwen_asr, "__version__", "0.0.6")})
PY
echo "PER-ASR venv complete: $VENV"
