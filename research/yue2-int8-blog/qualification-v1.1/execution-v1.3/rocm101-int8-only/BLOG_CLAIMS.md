# BLOG_CLAIMS — execution-v1.3 (FINAL, only measured claims)

**Status: execution complete (384/384 candidates, five metrics complete, FINAL fixed-SHA verification PASS); `BLOG_READY=BLOCKED` because `NUMERICS=FAIL` and `NATIVE_PER=FAIL` remain honestly unqualified.** Only arm B was run; new A/R/mechanism jobs = 0.

| Claim | Measured value / evidence | Verdict |
|---|---|---|
| ROCm 10.1.0 userspace restored | `verify_rocm101_runtime.py` 8/8 PASS; PyTorch `2.14.0+rocm10.1.0`, HIP `7.16.26385`, gfx1100, Triton `3.8.0+git669b31ac.rocm10.1.0`; runtime fingerprint `efe96c396605831c5c555abedf1e58117f71838bb93904e2390095ebad77a21b` | PASS |
| ROCm 7.2.4 userspace contamination | `/proc/self/maps` audit: 0 `/opt/rocm*` or `/opt/venv` libraries; independent venv + fresh JIT/MIOpen caches | ZERO |
| Native ATen FlashAttention with non-null `seqused_k` | correctness max abs diff 0.004307 (bf16 vs manual ref), tail-poison leak 0.0; formal responses `attention=flash` | PASS |
| Real HIP graph capture + replay | GraphAR `capture=True`, `eager_decode=False`, `step_mode=True`; audit request: 1,154 GraphAR replays = 128 ABC + 1024 semantic + 2 transition, + 64 NAR graph replays | PASS |
| Fast sampler DeepSelect step graph | `sglang.kernels.ops.fast_topk_amdgpu` loaded (`deepselect_runnable=True`), sampling inside captured graph, ABC + semantic both `deepselect_step_graph` | PASS |
| AMD INT8 hardware multiply-add | 165 patched modules, 165 weight + 165 scale tensors, fused dispatch `quantize_act_h128`; gfx1100 device code contains 16 × `v_dot4_i32_i8` in `gemv_int8_block_kernel` | PASS |
| Fused HIP activation quantization | per-candidate runtime identity requires `mode=fused`, `fused=true`, `symbol=quantize_act_h128`, 165 modules for every valid B candidate | PASS |
| Fast NAR | session-fast NAR, 32-step midpoint; `triton_fallback` (author AOT `setup_rocm.py` rejects gfx1100; no historical sgl_kernel) | PASS (disclosed fallback) |
| Legacy VAE V1 FAST | FP32 core=1024 halo=16 MIOpen FAST benchmark=0; fixed real latent worker FLAC and PCM24 bit-identical to formal `B_p059_c0/audio.flac`; steady decode 2.79 s | PASS |
| Historical 4-slot RTF recovery | New RTF **1.022771** vs historical **1.016318** (+0.63%, ≤1.05 target); 4/4 FLAC + PCM24 hashes bit-identical; AR 0.7254→0.7309, NAR 0.2755→0.2770, VAE 0.0153→0.0148 | PASS |
| Full INT8 B generation | **384/384** unique formal B candidates; 192 prompts × 2; seeds `831001+i`/`831019+i`; `<0.001%` no trimming; all valid PCM24 FLAC; new A/R jobs 0 (`GEN_FULL=PASS`) | PASS |
| ASR real repeats | **1,536/1,536** = 384 candidates × 4 real calls; every backend label is `transformers-rocm-fallback`; native vLLM was NOT qualified (`ASR_FULL=PASS`, `NATIVE_PER=FAIL`) | COMPLETE with disclosed fallback; native NOT CLAIMED |
| Five-metric coverage | **1,920/1,920** candidate metric values (PER, SongBench, MuQ-MuLan, AllMusicCaps, Q3O each 384); failures=0 (`EXTENDED_EVAL=PASS`) | PASS |
| Selected 192 | **192/192** selected rows, all five metrics complete **192/192**, **960/960** selected values (`STANDARD_EVAL=PASS`) | PASS |
| Final B-only scores (Selected 192) | PER micro **17.043279%** (26,436 edits / 155,111 ref phonemes); SongBench **6.709322**; MuQ-MuLan **0.511163**; AllMusicCaps **0.412424**; Q3O **4.683389** | REPORTABLE (no A/B claim) |
| Final B-only scores (All 384 candidates) | PER micro **35.881401%** (111,312 / 310,222); SongBench **6.708498**; MuQ-MuLan **0.504284**; AllMusicCaps **0.409287**; Q3O **4.690017** | REPORTABLE (no A/B claim) |
| Fresh restored-runtime INT8 activation numerics | `evidence/performance/activation_numerics.json`: 165 modules, 2,310 real decode calls, hardware GEMV bit-exact 1.0; scales contract PASS; quantized-code agreement 0.999882; dequant rel L2 max **0.002320 > 1e-4** | GEMV exact; lossless threshold FAIL |
| Numerical losslessness / forced replay | not claimed; historical forced replay top-1 0.9489 < 0.99 and relative L2 max 0.0735 > 0.01; `NUMERICS=FAIL`; 4/4 historical audio hashes reproduced exactly is a functional reproduction result, not losslessness | FORBIDDEN / NOT CLAIMED |
| Native ROCm vLLM PER | not qualified on this host; frozen evaluator Transformers ROCm engine used and explicitly disclosed as `transformers-rocm-fallback`; `NATIVE_PER=FAIL`; never call it native vLLM | FORBIDDEN / NOT CLAIMED |
| Final GitHub fixed-SHA verification | `verify_remote_B.py --mode FINAL` clean checkout at data commit `ab8b5fca607dee81ec44c141856606844950c734`: 147 files, validation PASS, independent recompute PASS, `all_files_match=true`, 0 errors, receipt SHA-256 `46f367342350a3d8ec4aca2f72bbf891ffad3fdec6813318947eaf805f1a4cc8` (`REMOTE_VERIFIED=PASS`) | PASS |
| A/B speedup or non-inferiority | no A jobs in v1.3 (new A/R jobs = 0) | NOT CLAIMED |
| Blog ready | GEN/ASR/EVAL/ACCEL/REMOTE PASS, but NUMERICS FAIL and NATIVE_PER FAIL | **BLOCKED (honest)** |

Never claim: W7900 (must be W7900D), NVIDIA/CUDA equivalence, A/B speedup, native vLLM when fallback used, lossless INT8 without thresholds passing, or complete results from partial denominators. `BLOG_READY` may only become PASS if every gate honestly passes; it does not.
