#!/usr/bin/env bash
# RC7.4-Y soak runner: server on S3 profile + run_wsb atomic lifecycle.
set -euo pipefail
MODE="${1:?basic|extended}"
PORT="${PORT:-31002}"
WS=/workspace/rc74y_ws
VENV=/data/yue2/environments/yue2-gfx1100
TAG="${RC74Y_SOAK_TAG:-v1}"
RUNS="$WS/runs/rc74y_soak_${MODE}_${TAG}"
LOG=/data/yue2/logs/soak_${MODE}_server.log
source "$VENV/bin/activate"
export SGLANG_YUE2_JIT_GEMV=1 SGLANG_YUE2_JIT_GEMV_ROWS1=1 SGLANG_YUE2_FUSED_GEMV=1
export SGLANG_YUE2_STEP_GRAPH=0 SGLANG_YUE2_FAST_SAMPLER=0 SGLANG_YUE2_FAST_NAR=0 SGLANG_YUE2_FA3=0
export SGLANG_YUE2_BATCHED_AR=0 SGLANG_YUE2_SESSION=1 SGLANG_YUE2_GRAPH_POOL=0 SGLANG_YUE2_FUSED_DECODE=0
export SGLANG_YUE2_VAE_DIR=/data/yue2/models/YuE2-Vae-legacy MIOPEN_FIND_MODE=2 CPATH=/opt/rocm/include
export TORCH_EXTENSIONS_DIR=/data/yue2/jit-cache FLASHINFER_DISABLE_VERSION_CHECK=1
mkdir -p "$RUNS" /data/yue2/runs/soak_wav
sglang serve --model-path /data/yue2/models/YuE2-3B --host 127.0.0.1 --port "$PORT" \
  --num-gpus 1 --ulysses-degree 1 --ring-degree 1 --warmup-mode off >"$LOG" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT
for i in $(seq 1 120); do curl -s -m 2 -o /dev/null "http://127.0.0.1:$PORT/health" && break; sleep 2; done
if [ "$MODE" = basic ]; then
  INDICES="31 20 185 120 76 115"
else
  INDICES=$(seq -s ' ' 0 49)
fi
YUE2_WORKSPACE=$WS YUE2_MIN_FREE_GB=2 \
  "$VENV/bin/python" /workspace/YuE2-SGLang-ROCm/scripts/run_wsb.py \
  --runs "$RUNS" --indices $INDICES --server "http://127.0.0.1:$PORT" \
  --run-id "rc74y_soak_${MODE}_${TAG}_$(date -u +%Y%m%dT%H%M%SZ)" \
  --wav-archive /data/yue2/runs/soak_wav --timeout 1800
