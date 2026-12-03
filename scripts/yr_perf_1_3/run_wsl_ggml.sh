#!/usr/bin/env bash
set -euo pipefail

research="$1"
environment="$2"
engine="$3"
model="$4"
vae="$5"
request="$6"
output="$7"
slot="$8"
sdk="$environment/rocm-7.14.1-gfx1151"
libraries="$environment/torch-7.14.1-gfx1151/site/_rocm_sdk_libraries/lib"
export ROCBLAS_TENSILE_LIBPATH="$libraries/rocblas/library/gfx1151"
test -f "$ROCBLAS_TENSILE_LIBPATH/TensileLibrary_lazy_gfx1151.dat"
export LD_LIBRARY_PATH="$(dirname "$engine"):$environment/rocdxg-1.2.1/opt/rocm/lib:$sdk/core/_rocm_sdk_core/lib:$libraries:$sdk/combined-sdk/lib:$environment/jammy-user-deps/usr/lib/x86_64-linux-gnu:/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HSA_ENABLE_DXG=1
cd "$research"
exec python3 -m scripts.yr_perf_1_3.cold_baseline_compat --engine "$engine" --model "$model" \
    --vae "$vae" --request "$request" --output-root "$output" --slot "$slot" --timeout 900
