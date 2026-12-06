#!/usr/bin/env bash
# RC7.4-PERF.3-SAFE runtime profiles.
# Usage: source scripts/rc74safe_profile.sh S0|S1|S2|S3
# S0 = frozen B3 layout (rows4, unfused); S1 = rows1; S2 = fused; S3 = B4-Safe.
set -euo pipefail
PROFILE="${1:?usage: source rc74safe_profile.sh S0|S1|S2|S3}"

# Common contract: official weights, cot=full, ODE32, natural EOS, reference
# sampler. Step graph / fast sampler / fast NAR are explicitly disabled.
export SGLANG_YUE2_JIT_GEMV=1
export SGLANG_YUE2_STEP_GRAPH=0
export SGLANG_YUE2_FAST_SAMPLER=0
export SGLANG_YUE2_FAST_NAR=0
export SGLANG_YUE2_FA3=0
export SGLANG_YUE2_BATCHED_AR=0
export SGLANG_YUE2_SESSION=1
export SGLANG_YUE2_GRAPH_POOL=0
export SGLANG_YUE2_FUSED_DECODE=0
export MIOPEN_FIND_MODE=2
export SGLANG_YUE2_CAPTURE_LOGITS=0
export CPATH=/opt/rocm/include

case "$PROFILE" in
  S0) export SGLANG_YUE2_JIT_GEMV_ROWS1=0; export SGLANG_YUE2_FUSED_GEMV=0 ;;
  S1) export SGLANG_YUE2_JIT_GEMV_ROWS1=1; export SGLANG_YUE2_FUSED_GEMV=0 ;;
  S2) export SGLANG_YUE2_JIT_GEMV_ROWS1=0; export SGLANG_YUE2_FUSED_GEMV=1 ;;
  S3) export SGLANG_YUE2_JIT_GEMV_ROWS1=1; export SGLANG_YUE2_FUSED_GEMV=1 ;;
  *) echo "unknown profile $PROFILE" >&2; return 1 2>/dev/null || exit 1 ;;
esac

echo "RC74SAFE_PROFILE=$PROFILE rows1=$SGLANG_YUE2_JIT_GEMV_ROWS1 fused=$SGLANG_YUE2_FUSED_GEMV step_graph=$SGLANG_YUE2_STEP_GRAPH"
