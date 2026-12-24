#!/usr/bin/env bash
# Activate the isolated ROCm 10.1.0 / PyTorch 2.14.0+rocm10.1.0 user-space.
# Usage: source activate_rocm101.sh
# All inherited old-environment search paths are cleared so ROCm 7.2.4 user
# libraries from /opt/rocm or /opt/venv cannot leak into formal runs.
export YUE2_ROCM101_ROOT="${YUE2_ROCM101_ROOT:-$HOME/yue2-rocm101}"
if [ ! -x "${YUE2_ROCM101_ROOT}/venv/bin/python" ]; then
  echo "ROCm 10.1 environment missing at ${YUE2_ROCM101_ROOT}/venv; run install_rocm101.sh" >&2
  return 1 2>/dev/null || exit 1
fi
# shellcheck disable=SC1091
source "${YUE2_ROCM101_ROOT}/venv/bin/activate"
unset PYTHONPATH LD_LIBRARY_PATH PYTHONHOME VIRTUAL_ENV
unset ROCM_PATH HIP_PATH HIP_CLANG_PATH CMAKE_PREFIX_PATH
unset ROCM_SDK_PRELOAD_LIBRARIES ROCM_KPACK_PATH ROCM_KPACK_PATH_PREFIX
unset HSA_OVERRIDE_GFX_VERSION MICOS_OLD_ENV_FLAG
export VIRTUAL_ENV="${YUE2_ROCM101_ROOT}/venv"
export PATH="${YUE2_ROCM101_ROOT}/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
export ROCM_HOME="${YUE2_ROCM101_ROOT}/venv/lib/python3.12/site-packages/_rocm_sdk_devel"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-${YUE2_ROCM101_ROOT}/torch_extensions}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${YUE2_ROCM101_ROOT}/triton_cache}"
export MIOPEN_USER_DB_PATH="${MIOPEN_USER_DB_PATH:-${YUE2_ROCM101_ROOT}/miopen_cache/user_db}"
export MIOPEN_CUSTOM_CACHE_DIR="${MIOPEN_CUSTOM_CACHE_DIR:-${YUE2_ROCM101_ROOT}/miopen_cache/custom}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${YUE2_ROCM101_ROOT}/xdg_cache}"
export TORCH_BLAS_PREFER_HIPBLASLT="${TORCH_BLAS_PREFER_HIPBLASLT:-0}"
export MIOPEN_FIND_MODE="${MIOPEN_FIND_MODE:-FAST}"
export SGLANG_USE_ROCM_CUDNN_BENCHMARK="${SGLANG_USE_ROCM_CUDNN_BENCHMARK:-0}"
mkdir -p "$TORCH_EXTENSIONS_DIR" "$TRITON_CACHE_DIR" "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR" "$XDG_CACHE_HOME"
