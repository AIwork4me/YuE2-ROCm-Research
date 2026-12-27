#!/usr/bin/env bash
# Activation script for the Radeon 8060S (gfx1151) Q3O evaluation environment under WSL2.
# Source AFTER the ROCm/evaluator installs (F/scripts/setup_rocm101_gfx1151.sh + rebuild_evaluator_rocm.sh
# + setup_evaluator_env_v16q.sh). Clears inherited search paths so nothing from the abandoned ROCm 7.x
# trees (/opt/rocm, ~/yue2-research/environments/*) can leak into the formal run. No arch override.
# Usage: source activate_q3o_8060s.sh [ROOT]   (default ROOT=/root/yue2-q3o-16q)
export Q3O_ROOT="${1:-${Q3O_ROOT:-/root/yue2-q3o-16q}}"
export ROCM101_ROOT="$Q3O_ROOT/rocm101"
export WSB_EVAL_ROOT="$Q3O_ROOT/wsb_eval_rocm"
export Q3O_STATE="$Q3O_ROOT/state"
export Q3O_SCRIPTS="${Q3O_SCRIPTS:-$Q3O_ROOT/F_scripts}"
if [ ! -x "$ROCM101_ROOT/venv/bin/python" ] || [ ! -x "$WSB_EVAL_ROOT/.venvs/metrics/bin/python" ]; then
  echo "Q3O 8060S environment missing under $Q3O_ROOT" >&2; return 1 2>/dev/null || exit 1
fi
unset PYTHONPATH LD_LIBRARY_PATH PYTHONHOME VIRTUAL_ENV
unset ROCM_PATH HIP_PATH HIP_CLANG_PATH CMAKE_PREFIX_PATH ROCM_HOME
unset ROCM_SDK_PRELOAD_LIBRARIES ROCM_KPACK_PATH ROCM_KPACK_PATH_PREFIX
unset HSA_OVERRIDE_GFX_VERSION MICOS_OLD_ENV_FLAG
export VIRTUAL_ENV="$ROCM101_ROOT/venv"
export ROCM_HOME="$ROCM101_ROOT/venv/lib/python3.12/site-packages/_rocm_sdk_devel"
export Q3O_METRICS_PY="$WSB_EVAL_ROOT/.venvs/metrics/bin/python"
export Q3O_KEY_PY="$WSB_EVAL_ROOT/.venvs/key/bin/python"
export TORCH_EXTENSIONS_DIR="$ROCM101_ROOT/torch_extensions"
export TRITON_CACHE_DIR="$ROCM101_ROOT/triton_cache"
export XDG_CACHE_HOME="$ROCM101_ROOT/xdg_cache"
# WSL2/dxg + ROCm 10.1: expandable_segments (HIP VMM / hipMemMap) fails with hipErrorInvalidValue on this
# path; the default caching allocator allocates and releases a single 60 GiB block cleanly (verified in
# GPU_PREFLIGHT / mem probe). The allocator backend has no numerical effect. Pre-setting the variable also
# keeps the frozen engine's os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True") inert.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:False}"
export FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE
export WSB_ROCM_TORCH_OVERRIDE=1
export WSB_KEY_PYTHON="$Q3O_KEY_PY"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export Q3O_PLACEMENT_MODE="${Q3O_PLACEMENT_MODE:-auto}"
# Reserve for the unified-memory planner. ONE value drives every mode: 8 GiB -> 33 resident / 15 streamed
# layers on the measured 50 GiB pool (12 -> 30/18, 4.5 -> 36/12). The supervisor passes --reserve-gib
# explicitly; this default only applies to ad-hoc runner invocations.
export Q3O_RESERVE_GIB="${Q3O_RESERVE_GIB:-8.0}"
# Measured usable GPU pool on this APU under WSL2 (context collapses at 56 GiB committed).
export Q3O_USABLE_POOL_GIB="${Q3O_USABLE_POOL_GIB:-50}"
mkdir -p "$TORCH_EXTENSIONS_DIR" "$TRITON_CACHE_DIR" "$XDG_CACHE_HOME"
export TORCH_BLAS_PREFER_HIPBLASLT="${TORCH_BLAS_PREFER_HIPBLASLT:-0}"
# Historical v1.3 setting (activate_rocm101.sh). Under WSL2 MIOpen's default find mode benchmarks
# solvers (EvaluateInvokers) and the HIP event timing returns elapsed<=0, so every solver is rejected
# ("No suitable algorithm") for the audio-tower convolutions. FAST selects by heuristics without
# benchmarking; verified on the exact conv shapes (L=12000 / 36000) in the conv probe.
# MIOpen bf16 convolutions are numerically WRONG on gfx1151 (rel_l2 0.56 vs CPU fp32; the aten native path
# is correct at 0.0017, see GFX1151_PLATFORM_VERDICT.md); the gfx1151 cast fix disables MIOpen process-wide.
# FAST is kept only for the historical record. (HSA_ENABLE_SDMA=0 was tried and removed: no effect measured.)
export MIOPEN_FIND_MODE="${MIOPEN_FIND_MODE:-FAST}"
export MIOPEN_USER_DB_PATH="${MIOPEN_USER_DB_PATH:-$ROCM101_ROOT/miopen_cache/user_db}"
export MIOPEN_CUSTOM_CACHE_DIR="${MIOPEN_CUSTOM_CACHE_DIR:-$ROCM101_ROOT/miopen_cache/custom}"
mkdir -p "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR"
