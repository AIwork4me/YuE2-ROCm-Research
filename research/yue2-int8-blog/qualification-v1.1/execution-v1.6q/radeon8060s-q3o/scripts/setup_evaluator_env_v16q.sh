#!/usr/bin/env bash
# Recreate the ROCm evaluator venvs for the frozen 2026.09.09.2 bundle (8060S / gfx1151).
# Verbatim logic of D/scripts/setup_evaluator_env_rocm.sh (v1.4) with the frozen
# bundle's own uv and the pinned standalone Pythons; only the ROCm torch-family
# site-packages path differs (gfx1151 build).
# Usage: setup_evaluator_env_v16q.sh <evaluator_root> <python3.12.11_bin> <pypi_index> <rocm101_site_packages> [<python3.10.18_bin>]
set -euo pipefail
ROOT="${1:?evaluator root (rebuilt wsb_eval_rocm)}"
PY="${2:?python 3.12.11 executable}"
INDEX="${3:-https://mirrors.aliyun.com/pypi/simple}"
ROCM_SITE="${4:-${WSB_ROCM_TORCH_SITE_PACKAGES:?rocm101 site-packages path required}}"
PYKEY="${5:-}"
if [ ! -d "$ROCM_SITE/torch" ]; then
  echo "FATAL: ROCm 10.1 torch-family site-packages missing torch/: $ROCM_SITE" >&2
  exit 2
fi
export UV_CACHE_DIR="${UV_CACHE_DIR:-$ROOT/.cache/uv}"
export UV_PYTHON_INSTALL_DIR="$ROOT/.runtime/python"
export UV_LINK_MODE=copy
export UV_INDEX_URL="$INDEX"
export UV_HTTP_TIMEOUT=600
export UV_CONCURRENT_DOWNLOADS=16
mkdir -p "$ROOT/.venvs"
LOG="$ROOT/.venvs/setup_metrics.log"
exec > >(tee -a "$LOG") 2>&1
echo "$(date -u +%FT%TZ) metrics venv: $PY"
"$ROOT/bin/uv" venv --python "$PY" --allow-existing "$ROOT/.venvs/metrics"
SP="$ROOT/.venvs/metrics/lib/python3.12/site-packages"
printf '%s\n' "$ROCM_SITE" > "$SP/_system_site.pth"
grep -vE '^(torch|torchaudio|torchvision|triton|flash-attn)==' \
  "$ROOT/configs/metrics.installed.lock.txt" > "$SP/../filtered.lock"
"$ROOT/bin/uv" pip install --python "$ROOT/.venvs/metrics/bin/python" --no-deps \
  -r "$ROOT/.venvs/metrics/lib/python3.12/filtered.lock"
"$ROOT/bin/uv" pip install --python "$ROOT/.venvs/metrics/bin/python" --no-deps \
  "$ROOT/vendor/wheels/flash_attn-2.8.3-cp312-cp312-linux_x86_64.whl"
echo "METRICS-READY"
if [ -n "$PYKEY" ]; then
  echo "$(date -u +%FT%TZ) key venv: $PYKEY"
  uv="$ROOT/bin/uv"
  python="$ROOT/.venvs/key/bin/python"
  if [ ! -x "$python" ]; then
    "$uv" venv --python "$PYKEY" --allow-existing "$ROOT/.venvs/key"
  fi
  requirements="$ROOT/.cache/key-requirements.txt"
  mkdir -p "$ROOT/.cache"
  grep -v '^madmom==' "$ROOT/configs/key.installed.lock.txt" > "$requirements"
  "$uv" pip install --python "$python" -r "$requirements"
  source="$ROOT/.cache/key-source"
  if [ -e "$source" ]; then rm -rf "$source"; fi
  cp -r "$ROOT/vendor/madmom_source" "$source"
  "$uv" pip install --python "$python" --no-build-isolation --no-deps "$source"
  echo "KEY-READY"
fi
echo "VENVS-READY $ROOT"
