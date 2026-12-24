# BLOG_CLAIMS — execution-v1.3 (living document; only measured claims)

Status: **full coverage still in progress**; claims below are limited to executed evidence. Final Blog readiness remains blocked until 384/384 and all 1,920 metrics are complete and remotely verified.

| Claim | Measured value / evidence | Verdict |
|---|---|---|
| ROCm 10.1.0 userspace restored | `verify_rocm101_runtime.py` 8/8 PASS; PyTorch `2.14.0+rocm10.1.0`, HIP `7.16.26385`, gfx1100, Triton `3.8.0+git669b31ac.rocm10.1.0` | PASS |
| ROCm 7.2.4 userspace contamination | `/proc/self/maps` audit: 0 `/opt/rocm*` or `/opt/venv` libraries; 101 libraries from isolated ROCm 10.1 root | ZERO |
| Native ATen FlashAttention with non-null `seqused_k` | correctness max abs diff 0.004307 (bf16 vs manual ref), tail-poison leak 0.0; formal responses `attention=flash` | PASS |
| Real HIP graph capture + replay | GraphAR `capture=True`, `eager_decode=False`, `step_mode=True`; audit request: 1,154 GraphAR replays = 128 ABC + 1024 semantic + 2 transition, + 64 NAR graph replays | PASS |
| Fast sampler DeepSelect step graph | `sglang.kernels.ops.fast_topk_amdgpu` loaded (`deepselect_runnable=True`), sampling inside captured graph, ABC + semantic both `deepselect_step_graph` | PASS |
| AMD INT8 hardware multiply-add | 165 patched modules, 165 weight + 165 scale tensors, fused dispatch `quantize_act_h128`; gfx1100 device code contains 16 × `v_dot4_i32_i8` in `gemv_int8_block_kernel` | PASS |
| Fused HIP activation quantization | `valid` per-candidate runtime identity requires `mode=fused`, `fused=true`, `symbol=quantize_act_h128`, 165 modules | PASS |
| Fast NAR | session-fast NAR, 32-step midpoint; `triton_fallback` (author AOT `setup_rocm.py` rejects gfx1100; no historical sgl_kernel) | PASS (disclosed fallback) |
| Legacy VAE V1 FAST | FP32 core=1024 halo=16 MIOpen FAST benchmark=0; fixed real latent worker FLAC and PCM24 bit-identical to formal `B_p059_c0/audio.flac`; steady decode 2.79 s | PASS |
| Historical 4-slot RTF recovery | New RTF **1.022771** vs historical **1.016318** (+0.63%, ≤1.05 target); 4/4 FLAC + PCM24 hashes bit-identical; AR 0.7254→0.7309, NAR 0.2755→0.2770, VAE 0.0153→0.0148 | PASS |
| Fresh restored-runtime INT8 activation numerics | `evidence/performance/activation_numerics.json`: 165 modules, 2,310 real decode linear calls, hardware GEMV bit-exact 1.0 across all modules; scales contract PASS; quantized-code agreement 0.999882; dequant rel L2 max 0.002320 > 1e-4 threshold | PASS for hardware GEMV; lossless FAIL disclosed |
| Partial remote publication verification | clean-checkout `validate_public_B.py --mode PARTIAL` + `recompute_public_B.py --mode PARTIAL` + fixed-SHA readback PASS on commit `89853b3c…` (93 files, 0 errors) | PASS (partial) |
| Five-metric scoring | 4 candidates × 5 metrics = 20/1920; ASR real repeats 16/1536 (`transformers-rocm-fallback`, native vLLM not qualified) | IN PROGRESS |
| Selected 192 | 2/192 prompts complete five metrics; 10/960 selected values | IN PROGRESS |
| Native vLLM PER | not qualified on this host; frozen evaluator Transformers ROCm engine is explicitly disclosed as fallback | NOT CLAIMED |
| Numerical losslessness | not claimed; documented historical numerical tolerance exceedances / forced-replay divergence remain disclosed; restored run reproduces 4/4 historical audio hashes exactly | NOT CLAIMED |
| A/B speedup or non-inferiority | no A jobs in v1.3 (new A/R jobs = 0) | NOT CLAIMED |

Never claim: W7900 (must be W7900D), NVIDIA/CUDA equivalence, A/B speedup, native vLLM when fallback used, lossless INT8 without thresholds passing, incomplete denominators as final.
