#!/usr/bin/env bash
set -euo pipefail

profile=${1:-"$HOME/yue2-research/environments/rocm-7.14.1-gfx1151"}
mkdir -p "$profile"
cd "$profile"
base=https://repo.amd.com/rocm/whl-multi-arch
wheel=rocm_sdk_core-7.14.1-py3-none-linux_x86_64.whl
if [[ ! -f core.whl ]]; then
    curl -fsSL --connect-timeout 15 --max-time 300 --retry 1 \
        --output core.whl.partial "$base/$wheel"
    mv core.whl.partial core.whl
fi
sha256sum core.whl
python3 - <<'PY'
from pathlib import Path
from zipfile import ZipFile

with ZipFile("core.whl") as archive:
    for member in archive.infolist():
        path = Path(archive.extract(member, "core"))
        mode = (member.external_attr >> 16) & 0o777
        if mode:
            path.chmod(mode)
PY
sdk="$profile/core/_rocm_sdk_core"
printf '%s\n' "$sdk"
find "$sdk" \( -name rocminfo -o -name hipcc -o -name amdclang++ \) -print
