# RC7.4-X PERF — Fast NAR A/B and Graph-safe Sampling (PERF-04/05/06/07)

## PERF-05/07 — ROCm Fast NAR (arm N1): honest negative E2E result

**Question**: the upstream fast NAR (`nar_fast.py`, gated on `sgl_kernel`)
is disabled in B3 (`SGLANG_YUE2_FAST_NAR=0 "fused NAR needs sgl_kernel"`).
Can a torch-op port (borrowed AR session KV + the model's own modules in
the reference op order + a velocity HIP graph, `nar_rocm.py`) deliver a
real NAR speedup on gfx1100?

**Implementation** (research tree `/data/yue2/upstream/sglang-rc74x` +
venv `generation-rc74x`): `sglang/srt/models/yue2/nar_rocm.py` —
`RocmSessionNAR` (borrowed KV, reference velocity op order),
`_RocmVelocityGraph` (HIP-graph capture with state/shifted input buffers,
the upstream capture pattern), `RocmVelocityGraphPool`; pipeline stage
dispatch under `SGLANG_YUE2_FAST_NAR_ROCM=1` with the same ValueError
fallback contract as upstream.

**Gate 2 (fixed-input replay, in-process, frozen weights, one real AR
decode)**: short song, 1122 ABC + 3057 semantic tokens (AR 99.1s):

| arm | seconds | latent diff vs N0 |
|---|---:|---|
| N0 reference CachedNAR (B3's path) | 23.30 | — |
| N1 ROCm fast (first, incl. graph capture) | 23.11 | mean abs 0.0085 (ref scale 0.79), max abs 1.03 |

**Verdict: N1 speedup = 1.008× — NO material E2E gain.** The full-song
NAR on W7900 is **GPU-compute-bound** (the 64 velocity evaluations run
large batched GEMMs — visible in the kernel trace as the 128×128×16 GEMM
family, 13.8% of the request's GPU time — plus long-KV attention), not
launch- or prefill-bound. The fast path's structural savings (skip the
AR-prefix prefill ≈ sub-second; graph-replay launch removal) are
negligible at this workload scale. The author's H800 gains must come
from the fused CUDA kernels themselves (sgl_kernel rmsnorm/varlen/silu),
which do not exist for gfx1100.

Negative-result value: this closes the "Fast NAR on W7900 via porting"
question with receipts; the remaining NAR lever would be kernel-level
(batched GEMM tuning / attention backend), not architecture.

Numerics: N1 latents are NOT bit-identical to N0 (KV produced by the
decode-path GEMV vs the reference prefill GEMM — the same legal
floating-point divergence class as F02; mean 1.1% of scale, isolated max
outliers). Audio-level qualification was not run since the arm showed no
performance value.

## PERF-06 — author source follow-up (D01 closure)

Re-verified against the trees: the author's `sgl_kernel`-dependent fast
path is structurally present but unusable on ROCm (`sgl_kernel` is a
CUDA-only pip package; `import` fails in every venv on this host). The
`_flash_varlen`/fused-op calls have no gfx1100 equivalents. Exact author
reproduction is IMPOSSIBLE on this host (blocked on CUDA-only kernels) —
recorded as the reason; the equivalent-target port (N1 above) is the
closest legitimate experiment.

## PERF-04 — graph-safe sampling (source audit; not implemented tonight)

The `GraphSampler`/`FastSampler` are hard-gated on a topk kernel backend
(`fastpath.py`: "GraphSampler requires the DeepSelect backend"). The B3
pinned-off flags (`SGLANG_YUE2_STEP_GRAPH=0` etc.) trace to that gate,
not to a measured graph-capture failure of torch.topk. A torch.topk-based
graph-safe sampler is a *plausible* unlock for the fused step graph (the
launch-gap analysis shows up to ~9.8 ms/token in gaps), but given C04a's
negative precedent (fast_topk_v3) and the remaining budget, this is
documented as the top follow-up candidate with the trace evidence
attached, not attempted blindly tonight.

## Wall-clock A/B note (PERF-03 kernel evidence)

The profiled E2E A/B (A0 247.6s vs B3 184.0s, identical profiler) is
confounded by trajectory length divergence (6360 vs 5314 tokens — the
chaotic sampling amplification again); the kernel-level per-call GEMV vs
GEMM comparison (2.7×) plus the per-token GEMV stream time (8.39 vs
9.4 ms/token) is the clean AR A/B evidence for tonight.
