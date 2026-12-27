#!/usr/bin/env bash
# Reproducible isolated ROCm 10.1.0 / PyTorch 2.14.0+rocm10.1.0 user-space install
# for Radeon 8060S (gfx1151) under WSL2. Adapted from v1.3 install_rocm101.sh:
# every device wheel is the gfx1151 variant; no HSA_OVERRIDE_GFX_VERSION.
# Usage: install_rocm101_gfx1151.sh <ROOT>
set -euo pipefail
ROOT="${1:?root}"
mkdir -p "$ROOT"/{venv,wheelhouse,sdk,torch_extensions,triton_cache,miopen_cache/user_db,miopen_cache/custom,xdg_cache,logs}
LOG="$ROOT/logs/install.log"
exec > >(tee -a "$LOG") 2>&1
echo "$(date -u +%FT%TZ) INSTALL START root=$ROOT"
PY312="${PYTHON312:-}"
if [ -z "$PY312" ]; then
  # Python 3.12 via uv-managed standalone build (fallback: deadsnakes)
  export UV_PYTHON_INSTALL_DIR="$ROOT/uv-python"
  uv python install 3.12 2>&1 | tail -2 || true
  PY312=$(uv python find 3.12 2>/dev/null || true)
  if [ -z "$PY312" ]; then
    echo "uv python 3.12 unavailable; trying deadsnakes"
    add-apt-repository -y ppa:deadsnakes/ppa >/dev/null 2>&1 || true
    apt-get update -qq && apt-get install -y -qq python3.12 python3.12-venv python3.12-dev
    PY312=/usr/bin/python3.12
  fi
fi
echo "PY312=$PY312"; "$PY312" --version
"$PY312" -m venv "$ROOT/venv"
VPY="$ROOT/venv/bin/python"
"$VPY" -m pip install -q --upgrade pip wheel setuptools -i https://mirrors.aliyun.com/pypi/simple/
"$VPY" -m pip install -q "setuptools>=70" wheel patchelf -i https://mirrors.aliyun.com/pypi/simple/ || true
unset PYTHONPATH LD_LIBRARY_PATH ROCM_HOME ROCM_PATH HIP_PATH HIP_CLANG_PATH PYTHONHOME VIRTUAL_ENV
unset ROCM_SDK_PRELOAD_LIBRARIES ROCM_KPACK_PATH ROCM_KPACK_PATH_PREFIX HSA_OVERRIDE_GFX_VERSION
AMD_INDEX="https://stable.repo.amd.com/rocm/whl-next/"
PYPI_INDEX="${PYPI_INDEX_URL:-https://mirrors.aliyun.com/pypi/simple}"
WHEELS=(
  "rocm[libraries,device-gfx1151]==10.1.0"
  "rocm-sdk-core==10.1.0"
  "rocm-sdk-devel==10.1.0"
  "rocm-sdk-libraries==10.1.0"
  "rocm-sdk-device-gfx1151==10.1.0"
  "rocm-bootstrap==0.3.0"
  "torch[device-gfx1151]==2.14.0+rocm10.1.0"
  "torchvision[device-gfx1151]==0.29.0a0+rocm10.1.0"
  "torchaudio==2.11.0.3+rocm10.1.0"
  "triton==3.8.0+git669b31ac.rocm10.1.0"
  "amd-torch-device-gfx1151==2.14.0+rocm10.1.0"
  "amd-torch-device-gfx115x==2.14.0+rocm10.1.0"
  "amd-torchvision-device-gfx1151==0.29.0a0+rocm10.1.0"
)
for attempt in 1 2 3 4 5; do
  if "$VPY" -m pip install --no-build-isolation --index-url "$AMD_INDEX" --extra-index-url "$PYPI_INDEX" --progress-bar off "${WHEELS[@]}"; then break; fi
  echo "pip attempt $attempt failed; retrying"; sleep 10
done
"$ROOT/venv/bin/rocm-sdk" init
"$VPY" - <<'PY'
import torch, torchvision, torchaudio, importlib.metadata as im
assert torch.__version__ == "2.14.0+rocm10.1.0", torch.__version__
assert torchvision.__version__ == "0.29.0a0+rocm10.1.0", torchvision.__version__
assert torchaudio.__version__ == "2.11.0.3+rocm10.1.0", torchaudio.__version__
assert torch.version.hip and torch.version.hip.startswith("7.16"), torch.version.hip
assert torch.version.cuda is None
print("torch", torch.__version__, "hip", torch.version.hip)
print("cuda_available", torch.cuda.is_available())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print("gpu", p.name, "arch", p.gcnArchName, "mem_GiB", p.total_memory/2**30)
    free, total = torch.cuda.mem_get_info()
    print("mem_get_info free/total GiB", free/2**30, total/2**30)
assert im.version("triton") == "3.8.0+git669b31ac.rocm10.1.0"
print("ROCm 10.1.0 gfx1151 install verification PASS")
PY
echo "$(date -u +%FT%TZ) INSTALL DONE"
echo INSTALL_OK > "$ROOT/logs/install.done"
