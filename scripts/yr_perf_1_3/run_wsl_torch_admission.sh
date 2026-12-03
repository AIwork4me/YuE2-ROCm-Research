#!/usr/bin/env bash
set -euo pipefail
profile=$(realpath "$1")
rocdxg=$(realpath "$2")
fixture=$(realpath "$3")
repo=$(realpath "$4")
export PYTHONPATH="$profile/site:$repo"
export LD_LIBRARY_PATH="$rocdxg/opt/rocm/lib:$profile/site/_rocm_sdk_core/lib:$profile/site/_rocm_sdk_libraries/lib:/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if [[ -n ${YUE2_WSL_USER_LIBS:-} ]]; then
    export LD_LIBRARY_PATH="$YUE2_WSL_USER_LIBS:$LD_LIBRARY_PATH"
fi
export HSA_ENABLE_DXG=1
cd "$repo"
exec "$profile/bin/python" -m scripts.yr_perf_1_3.wsl_torch_admission "$fixture"
