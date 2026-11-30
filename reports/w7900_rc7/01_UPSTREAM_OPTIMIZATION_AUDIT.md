# RC7 M1 — Upstream Source-Level Audit

Audited objects (frozen SHAs, all OPEN/unmerged — snapshot provenance, not
official releases):

- **SGLang author perf PR #5** `yiakwy-xpu-ml-framework-team/AMD-sglang-benchmark-fork`
  `3ec259fc297582d343d5791060aa64b9441e6c51` (branch `impr_amd_perf`, ONE
  commit on base `add_yue2` = `c67d541a` — the same base RC6.1 serves).
  10 files, +558/−46.
- **Flash Float JIT Kernel PR #38** `yiakwy-xpu-ml-framework-team/flash-float-jit-kernels`
  `f475f82c27c120d11f1f58e0123a5bce030246e7` (branch `add_amd_support`).
  11 files, +1313/−40 vs `main`.

Every line of both diffs was read. This report answers the mission's audit
questions and freezes the porting plan.

## 1. What PR #5 actually changes (file by file)

| File | Change | Category |
|---|---|---|
| `python/sglang/kernels/ops/fast_topk_amdgpu.py` | NEW: DeepSelect-compatible wrapper over `jit_kernel.topk_indexer.fast_topk_v3`; k padded to {512,1024,2048}; shift-only normalization (hi−255 shift + clamp [0,255]); preallocated per-shape `_BUFFERS`; sorted via `torch.sort` on gathered raw values | AMD TopK (ROCm only) |
| `python/sglang/srt/models/yue2/sampling.py` | `SGLANG_YUE2_STEP_LOG` per-step wall timing + timing dump | diagnostics only |
| `python/sglang/srt/models/yue2/cuda_graph.py` | ROCm attention backend pinned to `sdpa`; `SGLANG_YUE2_EAGER_DECODE` (0/1/auto, auto=eager on HIP+sdpa); `_decode_used() = prefix_length + steps + 1`; `_sdpa_decode` length-sliced SDPA (equal-length fast path + per-branch loop for unequal CFG prefixes); `step()`/`step_eager()` pass `used`; reopen() tracks `prefix_lengths` | AR attention (ROCm only) |
| `python/sglang/srt/models/yue2/gemv_amdgpu.py` | NEW: bf16 batch-1 GEMV JIT (torch cpp_extension, `--offload-arch=<actual gcnArchName>`), `GEMVLinear` subclass, `patch_linear_modules` swaps plain `nn.Linear` bf16 | GEMV (ROCm only, opt-in env) |
| `python/sglang/srt/models/yue2/csrc/gemv_amdgpu.cu` | NEW: 128 thr/blk, 4 rows/warp, 16 B vector loads, fp32 acc, warp shuffle reduce, smem-staged x | GEMV kernel |
| `python/sglang/srt/models/yue2/fastpath.py` | On HIP, topk backend = `fast_topk_amdgpu` (replaces DeepSelect, which only builds for SM 9/10/10.3 CUDA); CUDA preference order unchanged | dispatch (ROCm only) |
| `python/sglang/srt/models/yue2/song.py` | step-graph path additionally requires `not session.eager_decode`; STEP_LOG session receipt log | dispatch + diagnostics |
| `python/sglang/srt/model_loader/yue2_loader.py` | `patch_linear_modules(model)` at load when `SGLANG_YUE2_JIT_GEMV=1` | GEMV integration |
| `python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/yue2/ar.py` | `SGLANG_YUE2_PROFILE` torch-profiler chrome trace of the AR stage | diagnostics only |
| `python/sglang/multimodal_gen/runtime/platforms/__init__.py` | amdsmi failure → torch HIP probe fallback (WSL GPU-PV `/dev/dxg`) | **WSL platform compat, not W7900 perf** |

## 2. What PR #38 actually changes

| File | Change | Category |
|---|---|---|
| `jit_kernel/csrc/topk_indexer/strix_halo/topk_fb_harnessed.cuh` | NEW 484-line AMDGPU TopK pipeline `amdgpu::fast_topk_split_kv`: 3-stage no-cooperative-launch (P1 histogram→threshold, P2 compact/emit + boundary candidates, P3 3×8-bit residual refine), global scratch workspace (grow-only, process-global), `split_count=min(SMs, ceil(L/4096))` (dynamic SM count), env knobs `FLASH_FLOAT_TOPK_AMDGPU_SPLITS` / `_SINGLE_HIST` / `_CUDA_FALLBACK` | the actual AMD kernel |
| `jit_kernel/csrc/topk_indexer/strix_halo/hip_compat.cuh` | NEW CUDA→HIP spelling layer (stream/error/attr/cooperative macros). Explicitly: no clusters, no NoC DSMEM, no cooperative launch on gfx1151 | HIP port layer |
| `jit_kernel/csrc/topk_indexer/topk_indexer_radix.cu` | `__HIP_PLATFORM_AMD__`: includes harness, `ENABLE_HOPPER=0`, `TOPK_MAX_CANDIDATES=2048` (gfx1151 64 KiB LDS comment), `FULL_MASK=0xffffffffull`, dynamic `device_sm_count()`, both entrypoints route to `amdgpu::fast_topk_split_kv` on HIP | kernel dispatch |
| `jit_kernel/topk_indexer.py` | HIP build paths: TVM-FFI (`TVM_FFI_GPU_BACKEND=hip`, `-lamdhip64`) with automatic fallback to torch cpp_extension `topk_indexer_radix_hip`; WSL stale-`.hip` cleanup + mtime cache invalidation + `FLASH_FLOAT_TOPK_FORCE_BUILD`; `fast_topk_v3(..., out=)` persistent output buffer for graph capture; stream passed explicitly | build + API |
| `jit_kernel/helper_rocm.py` | `rocminfo` probe keeps stderr out of the pipe (WSL rocdxg banners) | WSL compat |
| `jit_kernel/csrc/topk_indexer/top_small_k.cuh` | `red.shared` PTX → `atomicAdd` on HIP; `__shfl_down_sync` mask type widened to `ull` | HIP compile fix |
| `jit_kernel/csrc/sched/strix_halo/batch_ring.cuh` + `jit_kernel/sched/strix_halo.py` | NEW `BatchedTopk`: capture N topk calls into one HIP graph replay (WSL submission-overhead fix; measured useful only for B=1 bursts on gfx1151) | WSL submission batching |
| `benchmark/bench_strix_halo_topk.py`, `benchmark/bench_amdgpu_harness.py` | Author microbenchmarks (bs/seq/k/dist sweeps, splits/hist A/B workers) | benchmarks |

## 3. Optimization dependency graph (as authored)

```
SGLang PR #5
├── fast_topk_amdgpu.topk ──requires──> flash-float-jit PR #38
│     (FLASH_FLOAT_JIT_ROOT; k∈{512,1024,2048} padding; f32 [B,L] stride-1 input)
├── fastpath._load_topk_backend: HIP → fast_topk_amdgpu (probe = compile only)
├── GEMV (gemv_amdgpu.py + .cu): independent of PR #38, opt-in env,
│     patches plain nn.Linear bf16 only (fused-projection paths bypass)
├── Sliced-KV eager SDPA (cuda_graph.py): independent of both kernels;
│     changes attention numerics order (mask→slice), teacher-forced A/B needed
└── MIOpen VAE solver tuning: NOT IN CODE — PR text claim only
      → AUTHOR_CONFIG_NOT_ESTABLISHED (independent M5 experiments)
```

## 4. Mission audit questions

1. **gfx1151-specific?** `topk_fb_harnessed.cuh` stage split exists because
   gfx1151 has no cooperative launch and no clusters; gfx1100 (W7900) also has
   neither → the design ports as-is. `TOPK_MAX_CANDIDATES=2048` sized for
   "gfx1151's 64 KiB LDS"; gfx1100 RDNA3 also has 64 KiB LDS/workgroup — must
   verify by real compile+run (M2). `BatchedTopk` graph batching targets WSL
   GPU-PV submission overhead — irrelevant on bare-metal W7900 (still
   benchmarked in M2 as a data point, not a claimed win). hip_compat's
   `hipLaunchCooperativeKernel` macro is dead code on the AMDGPU path.
   Dynamic `device_sm_count()` (96 CUs here vs 132 SMs hardcoded) is
   already generic. **Nothing in PR #38 hardcodes gfx1151 in the build**:
   `helper_rocm.get_hipcc_flags()` reads the arch from `rocminfo` (gfx1100
   will be targeted natively; no `HSA_OVERRIDE_GFX_VERSION` tricks allowed).
2. **Directly usable on gfx1100?** All HIP paths (wrapper, GEMV, sliced SDPA,
   dispatcher changes, diagnostics). Build flags target the live arch.
   GEMV: 32-lane warp + 16 B vector loads are RDNA-generic (gfx1100 = 32-lane
   wave64-capable, but 32-lane warps are valid; W7900 8.6? No — theoretical
   peak ~864 GB/s (gfx1100 memory bandwidth). Author claims 180 GB/s on
   gfx1151 lm_head vs rocBLAS 117 GB/s — gfx1100 must be re-measured.
3. **Wave32 / LDS / cooperative / HIP-version deps?** The AMDGPU TopK path
   uses NO cooperative launch (explicit 3 launches), LDS via static shared
   (s_hist arrays ≤ 1 KiB + small) — well within 64 KiB; `__shfl_down_sync`
   with `0xffffffffull` mask; `atomicAdd` shared (RDNA ds_add). GEMV kernel:
   32-lane warp assumed in `warp_sum` shuffle chain — valid on gfx1100.
   Runtime HIP API used: hipMalloc/hipFree/hipMemsetAsync + stream launch —
   available in both host 7.2.4 and venv 7.14 userspaces.
4. **FP execution-order changes?**
   - TopK: **selection identity is order-exact for distinct f32 values**
     (8-bit integer key + 3×8-bit residual = 32-bit total key; values
     gathered from the raw logits), but **tie order is non-deterministic**
     (atomic cursor order within a bucket; final "ties after 32 bits:
     arbitrary"). Wrapper sort (`torch.sort`, non-stable) keeps ties
     arbitrary — same class as reference torch.topk on GPU.
   - GEMV: fp32 accumulation in a different order than rocBLAS → "within one
     bf16 ulp" claim — must be re-proven on gfx1100 with real layer shapes
     (M4.2).
   - Sliced SDPA vs masked SDPA: mathematically identical attention; FP
     reduction set differs (masked zeros vs sliced rows) — tiny differences
     possible; M3.3 teacher-forced comparison quantifies this.
5. **Can AR sampling output change?** Yes, three ways: (a) tie-order in
   topk → different token among exact ties (probability-0 in continuous
   logits, but possible after EOS masking/penalties); (b) GEMV ulp
   differences → different logits → occasionally different argmax/topk set;
   (c) sliced-SDPA FP differences → divergent trajectories over long AR
   runs. Any of these changes generated audio but NOT its statistical
   quality — that is why M7 runs paired quality regression, and byte-identity
   is only required for the A0 reference arm.
6. **JIT compilation?** TopK: TVM-FFI inline build (preferred) with fallback
   to torch cpp_extension `topk_indexer_radix_hip`; GEMV: torch
   cpp_extension. Both must build BEFORE any graph capture; probe must run
   before serving (M2/M4 verify no compile-in-request).
7. **WSL-only, not W7900?** `platforms/__init__.py` amdsmi fallback,
   `helper_rocm.py` stderr silence, `BatchedTopk` graph batching (WSL
   submission), the WSL stale-`.hip` cache cleanup logic, and the
   hipMallocAsync WSL cost comment. These are harmless on W7900 but
   contribute no perf here.
8. **Wrong telemetry labels (mission-predicted, CONFIRMED in source):**
   - `song.py:232` `execution, attention = "cuda_graph", ...` — labels the
     looped path `cuda_graph` even when ROCm runs sliced **eager** SDPA.
   - `sampling.py:130` `"sampler": "deepselect" if sampler is not None ...`
     — labels the AMDGPU radix topk as `deepselect`.
   Both are fixed on the RC7 branch (M3 telemetry receipts), so performance
     evidence never mislabels dispatch.

## 5. Suspicious spots found in audit (test-first list for M2/M4)

TopK wrapper `fast_topk_amdgpu.py`:
1. `_BUFFERS` keyed by (rows, width, k_pad, device): **returned tensors are
   views into shared buffers** — a second call with the same shape
   overwrites the first call's results; concurrent requests same shape =
   data race (mission M2.4 buffer isolation).
2. `k` padded to 512 then `torch.gather(input, 1, idx64)` runs over the FULL
   padded width: any `-1` (unfilled) slot → gather with −1 index = illegal
   access or garbage. Happens when valid (non-masked) tokens < 512 in a row
   (heavy EOS masking) or `len < k_pad` (not the YuE2 vocab case).
3. All-`-inf` row: `hi=-inf` → `norm = input − (−inf) + 255 = +inf − …` →
   NaN/Inf spread; kernel key8 clamps NaN→0 (fmaxf(NaN,0)=0) — undefined
   selection, no crash necessarily. NaN input propagates similarly.
4. `is_deepselect_supported()` **builds and imports but never RUNS the
   kernel** — compile-only capability probe (mission-predicted).
5. Shift-only normalization clamps at 255: values equal to hi map to exactly
   255.0 (bucket 255, residual 0) — fine; but any RAW use > 255 in bucket
   255 would order by fraction only (wrapper protects; kernel standalone
   does not — documented for upstream handoff).
6. `abort_when_nan_found` accepted but unimplemented.

TopK kernel `topk_fb_harnessed.cuh`:
7. Process-global grow-only scratch (`workspace()`): documented
   "Callers must not run two topk launches concurrently on different
   streams" — multi-stream isolation impossible as authored.
8. `cand_v = (v − floor(v)) * 256` residual: boundary-bucket ordering exact
   only for v in [0,256); boundary bucket 255 with raw v>255 misorders
   (wrapper-clamped inputs are safe).
9. Overflow guards `if (pos < topk)` silently drop overflows — by
   construction the threshold logic prevents holes for k≤2048 (cap
   = max(8192, 4·topk) ≥ 4·topk), but this invariant is only proven for
   well-formed inputs; adversarial distributions tested in M2.4.
10. `hipMemsetAsync(cand_n, 0, …)` is the only per-call reset — cursor/hist
    fully rewritten by kernels; refine reads only entries written this call
    (n = min(cand_n, cap)) — no stale read found in normal flow; verified by
    tests anyway.

GEMV:
11. `GEMVLinear.forward` flattens ANY x with `numel == shape[-1]` (e.g.
    [1,1,H]) — fine; falls back for real batches. Requires bias=None,
    contiguous, K%8==0 — else F.linear (correct fail-safe, but dispatch
    counters must prove which path actually serves lm_head).
12. `patch_linear_modules` swaps only `type(module) is torch.nn.Linear` —
    fused QKV/gate-up (when `fuse_projections=True`) bypass GEMV entirely;
    need per-kernel dispatch counters to quantify real coverage (M4.3).
13. GEMV build duplicates `--offload-arch` with torch's own arch flags —
    double-arch risk at compile; verified at M4 build.

Sliced SDPA:
14. `used = prefix_length + steps + 1` — audit of the code says positions
    and slots agree; the M3.3 teacher-forced test proves it (no future-KV
    read, no stale KV after reopen, unequal CFG prefixes covered by the
    per-branch loop).
15. `step_eager()`/NAR tail feed: both call sites pass `used=self._decode_used()`
    — the NAR tail (after MUSIC_END) slices too; the A/B switch
    `SGLANG_YUE2_EAGER_DECODE=0` still leaves `_decode(used=...)` slicing ON
    (only capture changes) → **the env var alone does NOT fully disable KV
    slicing** (mission-predicted; RC7 adds an explicit independent switch
    `SGLANG_YUE2_SDPA_SLICE=0` for a true capacity-wide control arm).

## 6. Author's MIOpen claim — status

PR #5 text: "improved MIOpen configuration for VAE decoding stage, more
specific the solver for convolutions; default settings for solvers will
cause leakage of memory and redundant planning". **No file in the diff, no
env var, no script, no screenshot of the config.** Marked
`AUTHOR_CONFIG_NOT_ESTABLISHED`. M5 derives a reproducible solver/cache/
workspace experiment matrix from this host's actual MIOpen (venv 7.14
userspace) and official docs; nothing is copied from blog posts.

## 7. Author performance claims vs. what must be re-measured

| Claim (author, gfx1151/WSL) | RC7 re-measurement (gfx1100/W7900) |
|---|---|
| TopK 4.25× (B1/65536/K512: torch 0.4010 ms → JIT 0.0944 ms) | M2.2 exact protocol + all shapes, honest report |
| BF16 GEMV 1.4–1.8× (~180 vs 117 GB/s on 184704×2048) | M4.1 real layer shapes + dispatch proof |
| e2e 500 s → 70–80 s for ~40 s music | M6 Fixed-Budget + Complete Song, RTF defined client-side |
| MIOpen solver tuning fixes VAE leaks/replanning | M5 latent-replay lab, 20-decode stability |

## 8. Port plan into the RC7 branch

1. Vendor PR #38 kernel tree as a frozen snapshot import (no GitHub
   submodule; provenance by SHA) into the RC7 workspace, build natively for
   gfx1100 with host hipcc 7.2.4 against the venv torch 2.12 ABI (M2.1).
2. Port PR #5's five functional files onto the RC6.1 SGLang tree
   (identical base `c67d541a` → clean apply expected), keeping author
   attribution headers, with RC7 fixes: real `FLASH_FLOAT_JIT_ROOT`,
   telemetry corrections (§4.8), independent slicing switch (§5.15),
   buffer-lifetime + probe-run hardening as needed after tests.
3. GEMV + MIOpen experiments run inside the RC7 workspace under the physical
   GPU lock, one variable at a time, receipts per M6 field contract.
