#!/usr/bin/env bash
# Recreate the ROCm evaluator venvs for the frozen 2026.09.09.2 bundle.
# Usage: setup_evaluator_env_rocm.sh <evaluator_root> <python3.12.11_bin> <pypi_index>
# Requires system ROCm torch/torchaudio/torchvision/triton (exposed by pth file)
# and WSB_ROCM_TORCH_OVERRIDE=1 for the disclosed 4-package environment override.
set -euo pipefail
ROOT="${1:?evaluator root (rebuilt wsb_eval_rocm)}"
PY="${2:?python 3.12.11 executable}"
INDEX="${3:-https://mirrors.aliyun.com/pypi/simple}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$(mktemp -d)}"
export UV_LINK_MODE=copy
export UV_INDEX_URL="$INDEX"
export UV_HTTP_TIMEOUT=60
export UV_CONCURRENT_DOWNLOADS=16
mkdir -p "$ROOT/.venvs"
for role in eval metrics; do
  "$ROOT/bin/uv" venv --python "$PY" --allow-existing "$ROOT/.venvs/$role"
  SP="$ROOT/.venvs/$role/lib/python3.12/site-packages"
  echo '/usr/local/lib/python3.12/dist-packages' > "$SP/_system_site.pth"
  grep -vE '^(torch|torchaudio|torchvision|triton|flash-attn)==' \
    "$ROOT/configs/${role}.installed.lock.txt" > "$SP/../filtered.lock"
done
"$ROOT/bin/uv" pip install --python "$ROOT/.venvs/metrics/bin/python" --no-deps \
  -r "$ROOT/.venvs/metrics/lib/python3.12/filtered.lock"
"$ROOT/bin/uv" pip install --python "$ROOT/.venvs/metrics/bin/python" --no-deps \
  "$ROOT/vendor/wheels/flash_attn-2.8.3-cp312-cp312-linux_x86_64.whl"
"$ROOT/bin/uv" pip install --python "$ROOT/.venvs/eval/bin/python" --no-deps \
  -r "$ROOT/.venvs/eval/lib/python3.12/filtered.lock"
echo "VENVS-READY $ROOT"
