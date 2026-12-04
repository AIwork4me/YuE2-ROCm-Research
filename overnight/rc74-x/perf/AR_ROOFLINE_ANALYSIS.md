# RC7.4-X PERF — AR Roofline Analysis (PERF-02)

## Model structure (verified from the frozen config — NOT assumed)

YuE2-3B is a **dense** model (no MoE — earlier reports' "MoE/GEMV stream"
wording is corrected here): 28 layers, hidden 2048, GQA 16/8 heads ×
head_dim 128, intermediate 6144, vocab 184,704, untied lm_head.

## Decode weight traffic per token (exact)

Per layer: q 2048×2048, k/v 2048×1024 each, o 2048×2048,
gate/up 2048×6144 each, down 6144×2048 → 50.3M params/layer.
× 28 layers = 1.409B + lm_head 378M = **1.788B params read per decode
token = 3.58 GB (bf16)**. (The embedding is a lookup, not a full read.)

## Measured vs theoretical (W7900, 864 GB/s peak)

| quantity | value |
|---|---:|
| weight-read floor per token | **4.14 ms** |
| B3 JIT GEMV stream measured | 8.39 ms/token (44.6s / 5314 tokens) → **0.43 TB/s effective = 49% of peak** |
| A0 rocBLAS GEMM stream measured | ~9.4 ms/token → 0.38 TB/s (44%) |
| per-call comparison | gemv_bf16 mean 45.1µs vs GEMM mean 120.5µs (2.7×) |

## Verdict on the historical "6× roofline headroom" claim

**REFUTED by measurement.** The 6× figure traces to the author's H800
analysis (D01 audit: 2.8 GB @ 3.3 TB/s ≈ 0.85ms) — a different GPU, a
different bandwidth, and a weights-bytes count that also omitted the
lm_head/embedding traffic. On W7900:

- realistic GEMV kernel ceiling (85% of peak bandwidth): 1.7× on the GEMV
  stream alone;
- perfect GEMV would save ~3.5 ms/token of GPU time on the B3 profile —
  bounded E2E AR gain ≈ 10–15%.

## Where the AR wall actually goes (B3 trace, 180.1s request window)

- GPU kernel time 118.1s (65.6% busy): GEMV 44.6s + attention 30.2s +
  NAR/VAE big GEMMs 16.3s + elementwise/reduction soup ~14s + misc.
- Inter-kernel gaps 52.1s (~9.8 ms/token over ~1900 dispatches/token —
  the launch-bound component: mean gap 5µs over 10.1M gaps).
- The remaining ~10s: CPU orchestration outside dispatch windows.

**Classification: the B3 AR decode is memory-bandwidth-bound at ~49%
kernel efficiency, with a secondary launch-bound component (~29% of
wall).** The path to 1.5× AR would need BOTH a near-peak GEMV AND
launch-gap elimination (fused step graph / persistent decode kernel);
neither is reachable tonight with correctness-preserving changes, and the
bandwidth part is physically capped at ~1.7× on the GEMV stream.

## Ranked optimization candidates (from the real trace)

| candidate | evidence | ceiling (E2E AR) | cost/risk |
|---|---|---:|---|
| GEMV kernel to ≥80% peak (tune gemv_amdgpu) | 45.1µs vs ~26µs floor | ~10–15% | medium (kernel tuning, numerics gate) |
| launch-gap removal (fused step graph) | 9.8 ms/token in gaps | up to ~25% | high (graph capture + graph-safe sampler; C04a negative precedent) |
| attention decode kernel | 5.7 ms/token incl. NAR | ~5% | medium |
| elementwise fusion (RMSNorm/sampling chain) | ~2.6 ms/token in tiny kernels | ~5% | medium |
