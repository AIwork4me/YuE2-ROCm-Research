#!/usr/bin/env bash
set -euo pipefail
if [[ ${HSA_OVERRIDE_GFX_VERSION+x} ]]; then
    echo "Architecture override is present" >&2
    exit 2
fi

sdk=$(realpath "$1")
rocdxg=$(realpath "$2")
output=$(realpath -m "$3")
source_file=$(realpath "$(dirname "$0")/hip_admission.hip")
mkdir -p "$(dirname "$output")"
mkdir "$output"
export ROCM_PATH="$sdk"
export PATH="$sdk/bin:$sdk/lib/llvm/bin:$PATH"
export LD_LIBRARY_PATH="$rocdxg/opt/rocm/lib:$sdk/lib:/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HSA_ENABLE_DXG=1
ldconfig -p | grep -E 'libdrm|libelf' || true
hipcc --version
hipcc -O2 -std=c++17 --offload-arch=gfx1151 "$source_file" -o "$output/hip-admission"
sha256sum "$source_file" "$output/hip-admission"
ldd "$output/hip-admission"
"$output/hip-admission"
