#!/usr/bin/env bash
# Reproducible isolated ROCm 10.1.0 / PyTorch 2.14.0+rocm10.1.0 user-space install.
# Usage: install_rocm101.sh [ROOT] [--wheelhouse DIR]
# Default ROOT: ${YUE2_ROCM101_ROOT:-$HOME/yue2-rocm101}
# Requires: Python 3.12 with venv, network access to stable.repo.amd.com and PyPI
# (or a pre-populated wheelhouse with wheel_manifest.json / pypi_wheel_manifest.json).
set -euo pipefail
ROOT="${1:-${YUE2_ROCM101_ROOT:-$HOME/yue2-rocm101}}"
WHEELHOUSE="${YUE2_WHEELHOUSE:-}"
shift || true
while [ $# -gt 0 ]; do
  case "$1" in
    --wheelhouse) WHEELHOUSE="${2:?}"; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
export YUE2_ROCM101_ROOT="$ROOT"
mkdir -p "$ROOT"/{venv,wheelhouse,sdk,src,builds,torch_extensions,triton_cache,miopen_cache/x,miopen_cache/user_db,miopen_cache/custom,xdg_cache,logs,state}
PYTHON="${PYTHON312:-/usr/bin/python3}"
"$PYTHON" -m venv "$ROOT/venv"
VPY="$ROOT/venv/bin/python"
"$VPY" -m pip install --upgrade pip wheel setuptools
# Always clear inherited old ROCm/Python search paths for this install.
unset PYTHONPATH LD_LIBRARY_PATH ROCM_HOME ROCM_PATH HIP_PATH HIP_CLANG_PATH PYTHONHOME VIRTUAL_ENV
unset ROCM_SDK_PRELOAD_LIBRARIES ROCM_KPACK_PATH ROCM_KPACK_PATH_PREFIX HSA_OVERRIDE_GFX_VERSION

AMD_INDEX="https://stable.repo.amd.com/rocm/whl-next/"
PYPI_INDEX="${PYPI_INDEX_URL:-https://pypi.org/simple}"
WHEELS=(
  "rocm[libraries,device-gfx1100]==10.1.0"
  "rocm-sdk-core==10.1.0"
  "rocm-sdk-devel==10.1.0"
  "rocm-sdk-libraries==10.1.0"
  "rocm-sdk-device-gfx1100==10.1.0"
  "rocm-bootstrap==0.3.0"
  "torch[device-gfx1100]==2.14.0+rocm10.1.0"
  "torchvision[device-gfx1100]==0.29.0a0+rocm10.1.0"
  "torchaudio==2.11.0.3+rocm10.1.0"
  "triton==3.8.0+git669b31ac.rocm10.1.0"
  "amd-torch-device-gfx1100==2.14.0+rocm10.1.0"
  "amd-torch-device-gfx110x==2.14.0+rocm10.1.0"
  "amd-torchvision-device-gfx1100==0.29.0a0+rocm10.1.0"
)
if [ -n "$WHEELHOUSE" ] && [ -d "$WHEELHOUSE" ]; then
  "$VPY" -m pip install --no-build-isolation --find-links "$WHEELHOUSE" --find-links "$WHEELHOUSE/pypi" \
    --index-url "$PYPI_INDEX" --progress-bar off "${WHEELS[@]}"
else
  "$VPY" -m pip install --no-build-isolation --index-url "$AMD_INDEX" --extra-index-url "$PYPI_INDEX" \
    --progress-bar off "${WHEELS[@]}"
fi
# Install pinned generator-side pure-Python/runtime deps if a lock file is supplied.
if [ -n "${YUE2_REQUIREMENTS_LOCK:-}" ] && [ -f "$YUE2_REQUIREMENTS_LOCK" ]; then
  grep -vE '^(torch|torchvision|torchaudio|triton|rocm|amd-torch|amd-torchvision|apache-tvm-ffi)==' "$YUE2_REQUIREMENTS_LOCK" \
    > "$ROOT/requirements-extra.lock"
  "$VPY" -m pip install --no-deps --index-url "$PYPI_INDEX" -r "$ROOT/requirements-extra.lock"
fi
# Expand ROCm devel headers/libs and link gfx1100 device files.
"$ROOT/venv/bin/rocm-sdk" init
# Final guard: torch family must remain ROCm 10.1.0 (never CUDA, never 7.2.4).
"$VPY" - <<'PY'
import torch, torchvision, torchaudio, importlib.metadata as im
assert torch.__version__ == "2.14.0+rocm10.1.0", torch.__version__
assert torchvision.__version__ == "0.29.0a0+rocm10.1.0", torchvision.__version__
assert torchaudio.__version__ == "2.11.0.3+rocm10.1.0", torchaudio.__version__
assert torch.version.hip and torch.version.hip.startswith("7.16"), torch.version.hip
assert torch.version.cuda is None and torch.cuda.is_available()
assert torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx1100")
assert im.version("triton") == "3.8.0+git669b31ac.rocm10.1.0"
print("ROCm 10.1.0 install verification PASS", torch.__version__, torch.version.hip)
PY
echo "ROCm 10.1.0 environment ready at $ROOT"
