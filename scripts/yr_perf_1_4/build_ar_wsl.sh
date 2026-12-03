#!/usr/bin/env bash
set -euo pipefail
research=$(realpath "$1")
src=$(realpath "$2")
build=$(realpath "$3")
environments=$(realpath "$4")
out=$(realpath "$5")
sdk="$environments/rocm-7.14.1-gfx1151/combined-sdk"
sysroot="$environments/jammy-sysroot/root"
python3 "$research/scripts/yr_perf_1_4/instrument_ar.py" "$src"
"$sdk/lib/llvm/bin/clang++" --sysroot="$sysroot" \
    --gcc-install-dir="$sysroot/usr/lib/gcc/x86_64-linux-gnu/11" \
    -std=c++17 -O3 -DNDEBUG -DGGML_SHARED -DGGML_BACKEND_DL -DGGML_MAX_NAME=128 \
    -I"$src/src" -I"$src" -I"$src/vendor/yyjson" -I"$build/../engine/ggml/include" -I"$build" \
    "$src/tools/yue-synth.cpp" "$src/src/request.cpp" "$src/src/model-store.cpp" \
    -L"$build" -Wl,-rpath,"$build" -lggml -lggml-base -lyyjson -o "$out"
sha256sum "$out"
