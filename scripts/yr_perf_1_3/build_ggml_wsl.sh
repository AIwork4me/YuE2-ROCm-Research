#!/usr/bin/env bash
set -euo pipefail

engine=$(realpath "$1")
ggml=$(realpath "$2")
sdk=$(realpath "$3")
out=$(realpath -m "$4")
mkdir -p "$(dirname "$out")"
mkdir "$out"
cp -a "$engine" "$out/engine"
if [[ -d "$out/engine/ggml" ]]; then
    rmdir "$out/engine/ggml"
fi
cp -a "$ggml" "$out/engine/ggml"

export ROCM_PATH="$sdk"
export PATH="$sdk/bin:$sdk/lib/llvm/bin:$PATH"
compiler="$sdk/lib/llvm/bin/clang++"
sysroot_flags=()
if [[ $# -ge 5 ]]; then
    sysroot=$(realpath "$5")
    gcc_path="$sysroot/usr/lib/gcc/x86_64-linux-gnu/11"
    sysroot_flags=(
        "-DCMAKE_SYSROOT=$sysroot"
        "-DCMAKE_C_FLAGS_INIT=--gcc-install-dir=$gcc_path"
        "-DCMAKE_CXX_FLAGS_INIT=--gcc-install-dir=$gcc_path"
        "-DCMAKE_HIP_FLAGS_INIT=--sysroot=$sysroot --gcc-install-dir=$gcc_path --rocm-device-lib-path=$sdk/lib/llvm/amdgcn/bitcode"
    )
fi
cmake -S "$out/engine" -B "$out/build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER="$sdk/lib/llvm/bin/clang" \
    -DCMAKE_CXX_COMPILER="$compiler" -DCMAKE_HIP_COMPILER="$compiler" \
    -DCMAKE_PREFIX_PATH="$sdk" -DCMAKE_HIP_ARCHITECTURES=gfx1151 \
    -DCMAKE_HIP_COMPILER_ROCM_ROOT="$sdk" "${sysroot_flags[@]}" \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DGGML_HIP=ON -DGGML_CUDA=OFF \
    -DGGML_VULKAN=OFF -DGGML_NATIVE=OFF -DGGML_HIP_RCCL=OFF \
    -DGGML_BACKEND_DL=ON -DGGML_HIP_GRAPHS=ON
cmake --build "$out/build" --target yue-synth -j 8
find "$out/build" -type f \( -name yue-synth -o -name 'libggml-hip.so*' \) -exec sha256sum {} +
