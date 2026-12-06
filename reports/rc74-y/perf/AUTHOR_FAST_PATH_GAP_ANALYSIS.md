# Author Fast-Path Gap Analysis

Reviewed sources (latest relevant work):
`AMD-sglang-benchmark-fork` PR #5, `flash-float-jit-kernels` PR #38,
`sgl-project/sglang` PR #42106 (as referenced by the mission).

| optimization | state in this repository | gfx1100 applicability |
|---|---|---|
| rows=1 GEMV | implemented and qualified (B4-Safe) | works; 397 bf16 linears patched |
| fused QKV / gate-up projections | implemented and qualified (B4-Safe) | works; bitwise identical |
| in-graph logits observation | implemented opt-in, research only | buffer observable in eager/patch; step graph not |
| step graph / DeepSelect top-k | NOT adopted | DeepSelect/fast_topk_amdgpu unsupported on gfx1100 |
| fused decode (`sgl_kernel`) | NOT adopted | `sgl_kernel` absent on ROCm |
| fast NAR | NOT adopted | requires sgl_kernel fused NAR |
| FA3 | NOT adopted | shared FA wrapper resolves to ATen SDPA on ROCm |
| true GPU batching | NOT adopted for AR | graph/batched sampler depends on DeepSelect |

The author's published speed multipliers are not inherited as this project's
results. Only rows1+fused projections were measured here, in a matched
S0/S3 A/B on identical audio.
