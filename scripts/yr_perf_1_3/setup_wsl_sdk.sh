#!/usr/bin/env bash
set -euo pipefail

profile=${1:-"$HOME/yue2-research/environments/rocm-7.14.1-gfx1151"}
url=https://repo.amd.com/rocm/tarball-multi-arch/therock-dist-linux-gfx1151-7.14.1.tar.gz
mkdir -p "$profile"
cd "$profile"
if [[ ! -f sdk.tar.gz ]]; then
    curl -fsSL --retry 2 --connect-timeout 15 --max-time 900 \
        --continue-at - --output sdk.tar.gz.partial "$url"
    mv sdk.tar.gz.partial sdk.tar.gz
fi
sha256sum sdk.tar.gz
if [[ ! -f sdk/.extraction-complete ]]; then
    mkdir -p sdk
    tar -xzf sdk.tar.gz -C sdk
    touch sdk/.extraction-complete
fi
find sdk -type f \( -name rocminfo -o -name hipcc -o -name amdclang++ \)
