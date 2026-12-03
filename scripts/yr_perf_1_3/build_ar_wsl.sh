#!/usr/bin/env bash
set -euo pipefail

build=$(realpath "$1")
sdk=$(realpath "$2")
sysroot=$(realpath "$3")
output=$(realpath -m "$4")
source_file=$(realpath "$(dirname "$0")/ar_context_scaling.cpp")
engine="$build/../engine"
mkdir "$output"
"$sdk/lib/llvm/bin/clang++" --sysroot="$sysroot" \
    --gcc-install-dir="$sysroot/usr/lib/gcc/x86_64-linux-gnu/11" \
    -std=c++17 -O2 -DGGML_SHARED -I"$engine/src" -I"$engine" -I"$engine/ggml/include" \
    -I"$engine/vendor/yyjson" "$source_file" -L"$build" \
    -Wl,-rpath,"$build" -lggml -lggml-base -lyyjson -o "$output/ar_context_scaling"
sha256sum "$source_file" "$output/ar_context_scaling"
