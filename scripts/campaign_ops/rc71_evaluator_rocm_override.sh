#!/usr/bin/env bash
# rc71_evaluator_rocm_override.sh — RC7.1 M5: ROCm torch override for the
# frozen wsb_metrics venvs (RC5/RC6.1 precedent "rocm_torch_override":
# torch, torchaudio, torchvision, triton).
#
# The frozen evaluator locks pin CUDA torch builds (eval: 2.7.0,
# metrics: 2.9.1). This host is gfx1100-only, so the CPU path would be the
# default; the RC6.1-validated approach overrides torch with the AMD ROCm
# build of the SAME major family used by the RC6.1 evaluator receipts
# (2.10.0+rocm7.12.0 then; 2.10.0+rocm7.14.1 now — the closest available on
# the AMD multi-arch index, disclosed as a substitution: the ROCm judge path
# is NOT claimed numerically equivalent to the official CUDA evaluator).
#
# Idempotent; refuses a non-conforming partial override.
set -euo pipefail

ROOT="${1:?usage: rc71_evaluator_rocm_override.sh <wsb_metrics root>}"
VENV="$ROOT/.venvs/metrics"
VENV_EVAL="$ROOT/.venvs/eval"
AMD_INDEX="https://repo.amd.com/rocm/whl-multi-arch/"
PIP_EXTRA_INDEX="${YUE2_PIP_EXTRA_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}"
WHEELS=("torch[device-gfx1100]==2.10.0+rocm7.14.1" \
        "torchvision[device-gfx1100]==0.25.0+rocm7.14.1" \
        "torchaudio==2.10.0+rocm7.14.1")

for V in "$VENV" "$VENV_EVAL"; do
  [ -x "$V/bin/python" ] || { echo "SKIP (no venv): $V"; continue; }
  # shellcheck disable=SC1091
  source "$V/bin/activate"
  echo "=== override: $V ==="
  python - <<'PY'
import sys
try:
    import torch
    ok = torch.__version__.startswith("2.10.0+rocm")
except Exception:
    ok = False
sys.exit(0 if ok else 1)
PY
  if [ $? -eq 0 ]; then
    echo "  already overridden (2.10.0+rocm*)"
    deactivate || true
    continue
  fi
  python -m pip install --index-url "$AMD_INDEX" --extra-index-url "$PIP_EXTRA_INDEX" "${WHEELS[@]}"
  python - <<'PY'
import torch
assert torch.__version__.startswith("2.10.0+rocm"), torch.__version__
assert torch.version.hip is not None and torch.cuda.is_available()
print(f"  override OK: {torch.__version__} on {torch.cuda.get_device_name(0)}")
PY
  deactivate || true
done
echo "ROCm override complete."
