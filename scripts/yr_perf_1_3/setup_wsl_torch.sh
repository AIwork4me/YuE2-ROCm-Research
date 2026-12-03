#!/usr/bin/env bash
set -euo pipefail
profile=${1:-"$HOME/yue2-research/environments/torch-7.14.1"}
python3 -m venv --without-pip "$profile"
python3 -m pip install --timeout 20 --retries 2 --target "$profile/site" \
    --index-url https://repo.amd.com/rocm/whl-multi-arch/ \
    --extra-index-url https://pypi.org/simple \
    'torch[device-gfx1151]==2.12.0+rocm7.14.1' 'rocm[libraries,device-gfx1151]==7.14.1'
python3 -m pip list --path "$profile/site" --format=freeze
