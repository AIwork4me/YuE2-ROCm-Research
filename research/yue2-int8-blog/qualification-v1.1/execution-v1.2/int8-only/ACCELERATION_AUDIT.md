# Acceleration & Numerical Audit — B-only

This audit separates (1) historical BF16 B4-Safe work, (2) the current-container
INT8 H128 path, (3) VAE selection, (4) runtime scheduler/attention/NAR fallbacks,
and (5) numerical-losslessness verdict. Nothing in this file is inferred solely
from an environment variable, extension filename, or old-container trace.

## Summary Table

| Item | Verdict | Applicable scope | Actual call/evidence | Notes |
|---|---|---|---|---|
| INT8 GEMV DOT4 kernel | **VERIFIED (static + current real HTTP dispatch)** | 165 AR INT8 modules (330 weight+scale tensors) | `evidence/isa_current/`, current code object `62a7b509…`, 16 `v_dot4_i32_iu8`, 0 WMMA; current host `.so` `6da0ab8c…`; `evidence/current/trace_B_summary.json`: **16,335** dispatched `gemv_int8_block_kernel` launches in 96 formal decode steps | Current compiler emits `v_dot4_i32_iu8` with `neg_lo:[1,1,0]` for the signed `amd_mixed_dot(char4,char4,int32,false)` path. Old-container `fb5f8fbf…` is historical and not used as current identity. |
| Fused HIP activation quantization (`quantize_act_h128`) | **VERIFIED (runtime dispatch identity + current trace)** | All 165 INT8 modules; shared per-input quantization cache | Current B server identities: `mode=fused`, `fused=true`, symbol `quantize_act_h128`, extension `yue2_int8_block_gemv_12c4e7fc6b19df56`; current B records runtime digest `e2c0e318…`; current trace **10,791** fused-quant kernel launches | Separate kernel, 249 static instructions, 0 DOT4/0 WMMA. It is not counted as merged projection GEMV. |
| Shared input quantization vs merged projection GEMV | **PARTIAL: shared quant verified by code; merged INT8 QKV/gate-up GEMV NOT implemented** | Q/K/V (Q,K INT8; V BF16/FP32 kept) and gate/up INT8 | `Int8H128Linear._quantized_input` caches `(weakref(x), data_ptr, dispatch_mode)`; separate `gemv_int8_block` launches remain for q,k,o,gate,up,down | A naive concatenation of `.weight` would bypass `_qw/_sw` and violate the published INT8 path; not enabled. |
| B4-Safe `rows=1` GEMV | **NOT APPLIED / NOT PORTED** | Historical BF16 `gemv_bf16` path (rows=4 → rows=1) | Current fork `gemv_amdgpu.py`/`gemv.cu` use `kRowsPerWarp=4`; `SGLANG_YUE2_JIT_GEMV_ROWS1` has no reader in current fork (`grep` 0 hits) | Old PR #44/#54 B4-Safe evidence is BF16-only; it cannot be claimed for INT8 B. |
| B4-Safe fused projections (QKV, gate/up) | **NOT APPLIED / INVALID AS-IS FOR INT8 B** | Historical BF16 projections | `SGLANG_YUE2_FUSED_GEMV` has no reader in current fork; `cuda_graph.py` fused-weight construction concatenates `.weight` (BF16), which bypasses `_qw/_sw` | For B, Q/K are INT8 H128, V remains BF16; equivalent split or INT8-preserving fused kernel would be a new implementation, not the old BF16 patch. |
| VAE V1 | **VERIFIED historical selection + current bit-exact replay** | Legacy VAE, all B candidates | `evidence/vae/vae_selection.json` selects V1 for legacy; current `evidence/current/vae_v1_current.json`: same legacy SHA `b6d28362…`, FP32 core/halo 1024/16, `MIOPEN_FIND_MODE=FAST`, benchmark 0; re-decoded `B_p187_c1` latent gives **bit-exact PCM24** (`pcm24_bit_equal=true`, max abs 0 LSB), decode GPU median 2.894 s (first call 3.762 s, 251.20 s audio) | No VAE replacement or tolerance loosening. |
| AR attention / graph replay | **DEGRADED FALLBACK DISCLOSED; NOT FIXED** | AR ABC/semantic decode | Current B records: `attention=flash_sliced`, `sampler=deepselect`, `execution` label says `cuda_graph` but `eager_decode=auto` makes `GraphAR.capture=False` for `flash_sliced` | ROCm PyTorch 2.10 rejects non-null `seqused_k` (`mha_varlen_fwd: seqused_k must be nullopt`); current path slices visible KV eagerly. The `execution=cuda_graph` string is **not** proof of graph replay. |
| Fast sampler / DeepSelect | **FALLBACK ACTIVE (eager `deepselect`)** | AR decode | `SGLANG_YUE2_FAST_SAMPLER=1`; `deepselect` in current B timing; `deepselect_step_graph` requires captured step graph and is not active here | ROCm uses `fast_topk_amdgpu`; no step-graph replay in current fallback. |
| Fast NAR / sgl_kernel | **FALLBACK ACTIVE** | NAR 32-step ODE | `SGLANG_YUE2_FAST_NAR=1`; `sgl_kernel` absent -> `_TorchNARKernels` Triton/torch fallback; `SGLANG_YUE2_NAR_QUERY_CHUNK=auto` | No unsupported AOT kernel forced. |
| Numerical losslessness of INT8/fused quant | **FAIL (current + historical thresholds)** | B vs R same quantized input / activation quantization | Current `activation_numerics_current.json`: 6,164,480 activation codes, **736** mismatches, scale max rel diff `1.06e-7`, max dequant relative L2 **`0.0016755` > `0.0001`**, same-quantized-input GEMV exact agreement 1.0/165 modules; current short R/B forced replay: top-1 **`0.96939` < `0.99`**, relative L2 max **`0.05745` > `0.01`**; historical 1,154-step R/B also fails (`0.9489`, `0.0735`) | Frozen thresholds unchanged. Do not claim lossless. Current `code_agreement=0.999881` (>=0.999), `code_max_abs_diff=1`, scale/code/GEMV sub-checks pass. |

## Current-Container Static Evidence

- GPU: AMD Radeon PRO W7900D / gfx1100, 48 GB; ROCm 7.2.4; HIP 7.2.53211; PyTorch 2.10.0+rocm7.2.4.
- Host extension B: `yue2_int8_block_gemv_12c4e7fc6b19df56.so`, bytes 388,472, SHA-256 `6da0ab8c3151709f4ba9f09e90b088334bd5cf0079320d9f9bb5e15ba0151e38`.
- Extracted gfx1100 code object: SHA-256 `62a7b5096b8ae08120126f00303112316a7e413110f27e5a65cdc9f2cc40faa6`, 12,264 bytes; rebuilt deterministically from source via the container cache.
- `B_int8_gemv`: symbol `_ZN12_GLOBAL__N_122gemv_int8_block_kernelEPKaS1_PKfS3_P14__hip_bfloat16ii`; 16 `v_dot4_i32_iu8`; 0 `v_wmma*`; disassembly SHA-256 `e84624401ec7e51f819c76b705cce174a667d92f3cb97931c39046f218f8a5ef`.
- `B_fused_quant`: symbol `_ZN12_GLOBAL__N_124quantize_act_h128_kernelEPK14__hip_bfloat16PaPfif`; 249 instructions; 0 DOT4; 0 WMMA.
- BF16 control `A_bf16_gemv` code object `d9d10480…`: static DOT4/ WMMA count 0 (preserved as control only; no A job was run).
- Source SHA-256: `block_int8_gemv.cu` `07270eb5…`; current hipified `block_int8_gemv.hip` `f6db22c2…`; `gemv.cu` `a8a1d04d…`; `hip_compat.h` `b49f2d37…`.
- Files under `evidence/isa_current/`.

## Historical B4-Safe Scope (Not Applicable As-Is to INT8 B)

- Old frozen scope (`rc74-safe` B4-Safe): BF16 rows=1 GEMV + fused QKV + fused gate/up projections; fixed trajectory 96 steps ×2 bitwise equal, 8/8 paired FLAC byte-identical, historical client RTF 0.97799 / realtime 1.022×; no quantization, no step graph, no RNG change.
- Current fork audit: `SGLANG_YUE2_JIT_GEMV_ROWS1` and `SGLANG_YUE2_FUSED_GEMV` are absent from code; `gemv.cu` hardcodes `kRowsPerWarp=4`; `cuda_graph.py` fused weights use BF16 `.weight` and would bypass INT8 `_qw/_sw`; Q/K are quantized while V is not. Therefore the old BF16 optimization is not silently marked active or ported. B executes on the verified H128 INT8 GEMV + fused activation quantization path.

## VAE V1

- Selection evidence: `../../evidence/vae/vae_selection.json` selects `V1` for both default and legacy VAEs; old selection had V0 anchor parity within `environment/vae_tolerance.json` and two process starts.
- B execution environment: `MIOPEN_FIND_MODE=FAST`, `SGLANG_USE_ROCM_CUDNN_BENCHMARK=0`, legacy VAE SHA `b6d283628913bb41145ba99e2314eef613905ee95f690eb70e8212d5f4965044`, FP32, core/halo 1024/16.
- No VAE replacement, ODE reduction, song trimming, or evaluator-input downgrade is used.

## Current-Container Dynamic Trace / Numerics / VAE Recheck

Completed on the same B build on 2026-12-24 (evidence under `evidence/current/`):

- **Dynamic trace:** `run_kernel_trace_rocprof.py --arms B` produced 244,692
  formal-window GPU events (reconciliation sum equals exported rows), 105 unique
  kernel names, 96 reported decode steps (32 ABC + 64 semantic) in 7.416 s.
  Dispatched launches: `gemv_int8_block_kernel` **16,335** (533,868 µs total),
  `quantize_act_h128_kernel` **10,791** (30,464 µs total), BF16 GEMV control
  3,169 (LM-head/kept-BF16 layers), and `attn_fwd` 4,592. The live HTTP identity
  binds runtime source digest `e2c0e318…`, worker `mode=fused`, `patched_modules=165`,
  extension `yue2_int8_block_gemv_12c4e7fc6b19df56`, matching the static host `.so`
  and gfx1100 code-object hashes above. The LD_PRELOAD `__hipRegister*` symbol
  probe itself crashed at startup on ROCm 7.2 (`SIGSEGV`) and was **not** used;
  dispatch names come from rocprofv3 and are cross-checked against the exact
  symbol strings in the current disassembly.
- **Activation numerics (legacy VAE, pinned int8 verification trajectory):**
  captured 2,310 linear calls across all 165 INT8 modules; 6,164,480 activation
  codes, 736 mismatches, code exact agreement `0.9998806`, max abs code diff 1,
  scale max relative diff `1.0587e-7`; max dequant relative L2 **`0.0016755`**,
  exceeding frozen `0.0001`. Same-quantized-input GEMV reference matched all
  165 modules exactly (min/mean agreement 1.0, max relative L2 0). Thresholds:
  scale/code/GEMV pass; dequant L2 **FAIL**.
- **Forced replay R/B (current container, no A):** pinned 98-step trajectory
  (32 ABC + 2 transition + 64 semantic), sequence/prefix hashes equal; top-1
  match rate **`0.96939` < `0.99`**, max relative L2 **`0.05745` > `0.01`**,
  first divergence at semantic step 51. Historical full 1,154-step R/B also
  failed (`0.9489`, `0.0735`). Thresholds **FAIL**.
- **VAE V1 current replay:** exact `B_p187_c1` NAR latent (6,280 frames,
  251.20 s audio) decoded with legacy VAE FP32 core/halo 1024/16 and
  `MIOPEN_FIND_MODE=FAST`; output PCM24 samples are **bit-identical** to the
  candidate `audio.flac` (PCM24 hash
  `415e76364deb6483b33c7f9e7639c8a0b4678e5e8bb08101e618f1c797fd63c4`,
  max abs 0 LSB). Steady GPU decode median 2.894 s (CPU path 2.931 s); first
  call 3.762 s.

Completion of more candidate scores never upgrades these numerical failures.

## Generation Efficiency (Measured B Records Only)

From completed local B records (n=5, no A/B pairing or historical speedup inference):

| Slot | Client wall s | Audio s | RTF | Peak VRAM GiB | ABC s | Semantic s | NAR s | VAE decode s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B_p004_c0 | 339.733 | 244.759 | 1.388 | 42.74 | 34.715 | 228.518 | 107.722 | 3.451 |
| B_p175_c0 | 406.719 | 262.359 | 1.550 | 32.30 | 47.224 | 271.713 | 131.512 | 3.457 |
| B_p175_c1 | 377.763 | 252.999 | 1.493 | 38.70 | 42.825 | 254.793 | 118.951 | 3.979 |
| B_p187_c0 | 526.583 | 316.879 | 1.662 | 38.98 | 55.304 | 349.114 | 172.596 | 4.826 |
| B_p187_c1 | 354.926 | 251.199 | 1.413 | 29.66 | 33.343 | 235.419 | 116.135 | 3.337 |

- Sum client wall: 2,005.723 s; sum audio: 1,328.193 s; overall RTF = 1.5101; realtime multiplier = 0.662×.
- Stage timings are nested inside `client_wall_s` (server inference + VAE/write/HTTP overhead); do not sum ABC+semantic+NAR+VAE again with total wall.
- These absolute B numbers are this-container fallback performance only. They are not a speedup claim versus BF16 or historical B4-Safe.
