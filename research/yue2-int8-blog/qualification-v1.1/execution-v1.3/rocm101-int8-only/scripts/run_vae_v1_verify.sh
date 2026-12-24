#!/usr/bin/env bash
# Fixed-latent replay of production legacy VAE V1 FAST (FP32 core=1024 halo=16).
set -euo pipefail
Q="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
STATE="${YUE2_QUAL_STATE:?}"
OUT="${STATE}/vae_audit/out_v1"
mkdir -p "$OUT"
export MIOPEN_FIND_MODE=FAST
export SGLANG_USE_ROCM_CUDNN_BENCHMARK=0
export SGLANG_YUE2_VAE_DIR="${MODEL_ROOT}/YuE2-Vae-legacy"
PYTHONPATH="${PYTHONPATH}:${Q}/scripts" python "${Q}/scripts/vae_bench_worker.py" \
  --vae-dir "${MODEL_ROOT}/YuE2-Vae-legacy" \
  --manifest "${STATE}/vae_audit/latents_manifest.jsonl" \
  --out-dir "$OUT" --reps 1 --core 1024 --halo 16 --save-outputs --write-audio
