#!/usr/bin/env bash
set -euo pipefail
research=$(realpath "$1")
engine=$(realpath "$2")
models=$(realpath "$3")
request=$(realpath "$4")
teacher=$(realpath "$5")
output=$(realpath "$6")
base=$(realpath "$7")

# GGML searches the engine directory for backends. The comparator has its own
# directory, so load the same physical HIP module as the frozen engine.
for library in "$base"/libggml-hip.so "$base"/libggml-cpu*.so; do
    link="$(dirname "$engine")/$(basename "$library")"
    if [[ ! -e "$link" ]]; then
        ln -s -- "$library" "$link"
    fi
done
: "${LD_LIBRARY_PATH:?Export the frozen WSL runtime library path before this script}"
: "${ROCBLAS_TENSILE_LIBPATH:?Export the gfx1151 rocBLAS device library path}"
test "${HSA_ENABLE_DXG:-}" = 1
failed=0
for arm in natural teacher natural_restore; do
    mkdir "$output/$arm"
    export YR14_AR_TRACE="$output/$arm/ar.csv"
    unset YR14_AR_TEACHER
    if [[ "$arm" == teacher ]]; then
        export YR14_AR_TEACHER="$teacher"
    fi
    python3 "$research/scripts/yr_perf_1_4/run_ar_arm.py" "$engine" "$models" "$request" "$output/$arm" > "$output/$arm/exit.txt" || failed=1
done
unset YR14_AR_TRACE YR14_AR_TEACHER GGML_BACKEND_PATH

# This trace uses the uninstrumented binary, under a separate timing arm.
private_root=$(dirname "$(dirname "$(dirname "$base")")")
profiler="$private_root/environments/rocm-7.14.1-gfx1151/core/_rocm_sdk_core/bin/rocprofv3"
if [[ ! -x "$profiler" ]]; then
    profiler=$(command -v rocprofv3 || true)
fi
if [[ ! -c /dev/kfd ]]; then
    printf 'KFD_DEVICE_UNAVAILABLE\n' > "$output/trace-status.txt"
elif [[ -n "$profiler" ]]; then
    trace="$output/full-trace"
    mkdir "$trace"
    status=0
    timeout --kill-after=10s 210 "$profiler" --runtime-trace -d "$trace" -f csv pftrace -- "$base/yue-synth" \
        --device ROCm0 --model "$models/YuE2-3B-Q8_0.gguf" --vae "$models/YuE2-Vae-F32.gguf" \
        --request "$request" --out "$trace/song.wav" > "$trace/engine.log" 2>&1 || status=$?
    printf '%s\n' "$status" > "$trace/exit.txt"
else
    printf 'PROFILER_NOT_FOUND\n' > "$output/trace-status.txt"
fi
exit "$failed"
