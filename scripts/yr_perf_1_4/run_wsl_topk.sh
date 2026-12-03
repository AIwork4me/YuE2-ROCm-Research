#!/usr/bin/env bash
set -euo pipefail
research=$(realpath "$1")
env_root=$(realpath "$2")
project=$(realpath "$3")
wrapper=$(realpath "$4")
out=$(realpath "$5")
sdk="$env_root/rocm-7.14.1-gfx1151/combined-sdk"
sysroot="$env_root/jammy-sysroot/root"
torch="$env_root/torch-7.14.1-gfx1151"
gcc_dir="$sysroot/usr/lib/gcc/x86_64-linux-gnu/11"
libraries="$torch/site/_rocm_sdk_libraries/lib"
export PYTHONPATH="$research:$torch/site:$torch/benchmark-deps:$torch/tvm-ffi:$env_root/build-tools:$project"
export PATH="$env_root/build-tools/bin:$sdk/bin:$sdk/lib/llvm/bin:$PATH"
export LD_LIBRARY_PATH="$env_root/rocdxg-1.2.1/opt/rocm/lib:$torch/site/_rocm_sdk_core/lib:$libraries:$env_root/jammy-user-deps/usr/lib/x86_64-linux-gnu:/usr/lib/wsl/lib"
export HSA_ENABLE_DXG=1 ROCM_HOME="$sdk" ROCM_PATH="$sdk" FLASH_FLOAT_ROCM_DEV_INCLUDE="$sdk/include"
export FLASH_FLOAT_HIP_SDK_ROOT="$env_root/rocm-7.14.1-gfx1151/core/_rocm_sdk_core"
export FLASH_FLOAT_JIT_ROOT="$project"
export FLASH_FLOAT_TOPK_USE_TVM_FFI=1 TVM_FFI_GPU_BACKEND=hip TVM_FFI_ROCM_ARCH_LIST=gfx1151
export TVM_FFI_CACHE_DIR="$out/yr14-topk-build" PYTORCH_ROCM_ARCH=gfx1151 MAX_JOBS=4
export HIPCC_COMPILE_FLAGS_APPEND="--sysroot=$sysroot --gcc-install-dir=$gcc_dir --rocm-device-lib-path=$sdk/lib/llvm/amdgcn/bitcode"
export HIPCC_LINK_FLAGS_APPEND="$HIPCC_COMPILE_FLAGS_APPEND"
cat > "$out/yr14-cxx" <<EOF
#!/bin/bash
exec "$sdk/lib/llvm/bin/clang++" --sysroot="$sysroot" --gcc-install-dir="$gcc_dir" "\$@"
EOF
chmod +x "$out/yr14-cxx"
export CXX="$out/yr14-cxx"
cd "$project"
exec timeout 240 "$torch/bin/python" -m scripts.yr_perf_1_4.topk_control "$wrapper"
