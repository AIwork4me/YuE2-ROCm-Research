# D01 — Author optimization source audit (RC7.4.2)

Status: COMPLETE (read-only audit of the three author-side sources).

## Sources audited

1. **sgl-project/sglang PR #42106 "Add yue2"** (OPEN, +7150 lines, author
   yiakwy-xpu-ml-framework-team): adds YuE2 to SGLang Omni —
   `srt/models/yue2/{modeling_yue2, modeling_vae}.py`,
   `multimodal_gen/runtime/pipelines/yue2_pipeline.py`, distributed scheme,
   fastpath with deepselect topk, `nar_fast` with sgl-kernels 0.4.7 +
   flashinfer 0.7.0.post. Supported platforms: H800 SuperPod, DGX Spark,
   W7900/AIMAX 395 ROCm 7.2.
2. **AMD-sglang-benchmark-fork PR #5 "optimize amd performance"** (OPEN):
   removes DeepSelect in favor of the Flash Float JIT topk — **4.25x
   acceleration of torch.topk at the kernel level on AMD**; AMD GEMV jit
   kernel **1.4-1.8x**; MIOpen solver configuration for the VAE stage
   (default solver settings leak memory and do redundant planning).
3. **flash-float-jit-kernels PR #38 "Add amd support (ROCM7.2/gfx1151)"**
   (OPEN): `fast_topk_v3` + `strix_halo` topk benchmarks on gfx1151
   (Radeon 8060S, torch 2.13.0+rocm7.2); correctness PASS across
   bs=1 seq 65536/131072 k=512, several distributions.

## Claims vs our measured baseline — what maps to W7900 workloads

- The 4.25x topk number is a **kernel-level** speedup of the top-k
  selection itself. In our frozen B3 profile the full-vocab `aten::topk`
  costs only 0.63 s of a ~150 s AR stage (5900 calls) — so replacing
  torch.topk alone bounds the direct E2E gain at well under 1%.
  **The kernel's real value on our tree is enabling the FastSampler and the
  fused decode+sample step graph** (both gated on a topk kernel backend),
  which attacks the actual measured bottleneck (147 launches/token +
  per-step H2D sync) — see C02.
- The author's 2.5x/2.9x/3.7x "sglang YuE2 vs YuE2" wall-clock numbers are
  **H800 batch-1 short-task measurements** (full_song 9.41 s p50), not
  W7900 full-song numbers, and are a different claim from kernel speedups.
  Their per-step roofline analysis (2.8 GB weights @ 3.3 TB/s ≈ 0.85 ms/step
  vs ~2 ms measured) is H800-specific; on W7900 (~0.86 TB/s) the same
  weights read costs ~3.3 ms/step floor.
- The author's GEMV work maps to our existing B3 `yue2_gemv_amdgpu` JIT
  kernel (already enabled and verified: gfx1100 code object + numerics).
- The MIOpen VAE solver point maps to our B3 `MIOPEN_FIND_MODE=2` and the
  rc7 fork's fast VAE (measured tonight: B3 VAE 2.2 s vs reference 91.2 s —
  the fast-VAE delta is already banked in the B3 profile).

## Local tree relationship

- `/data/yue2/upstream/sglang-rc7` = the frozen RC7.1 runtime (upstream
  e14af062 + 7-patch series) — contains the guarded fast_topk_amdgpu
  integration (patch 0003 fixed the historical span>255 silent-wrong-result
  bug; the guard is mandatory in any re-enable).
- `/data/yue2/upstream/flash-float-jit` = the author's kernel source tree
  (jit_kernel package) — NOT installed into the frozen B3 venv (import
  fails); this is exactly the C04-a experiment lever.

## Verdict

- The author's kernel claims are real kernel-level claims with public
  benchmarks; the E2E claims are H800 workload-specific. Neither reproduces
  "4x YuE2 inference on W7900" tonight; the actionable W7900 lever is
  using their topk kernel to UNLOCK the fused fast paths (C04-a), with the
  span>255 safety guard preserved, plus the memory-side C04-b fix from our
  own profiling.
- Windows transferability (D05): the kernel PR targets gfx1151/ROCm7.2
  (Strix Halo); our W7900D is gfx1100 — DIRECTLY_PORTABLE is NOT
  established; classify PORTABLE_WITH_ADAPTATION pending a gfx1100
  correctness + dispatch verification (C04-a).
