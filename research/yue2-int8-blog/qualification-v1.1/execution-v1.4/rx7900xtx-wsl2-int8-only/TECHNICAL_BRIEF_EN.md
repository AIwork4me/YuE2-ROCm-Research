# TECHNICAL BRIEF (EN) — YuE2 INT8 H128 on RX 7900 XTX 24 GB, Windows 11 + WSL2

> **LATEST SCORING SNAPSHOT 2026-12-26T20:55Z (384/384):** 4/5 metrics complete and independently recomputed for 384 formal candidates: 1536 ASR repeats, 1536 candidate metric values, 192 selected prompts; Q3O missing. Selected-192 descriptive aggregates: micro PER **17.4069%**, mean SongBench **6.716364**, MuQ-MuLan **0.504464**, AllMusicCaps **0.410076** (n=192, not extrapolated). Full table: SCORING_RESULTS_LATEST.md. ASR truncations: B_p012_c0 and B_p012_c1 and B_p021_c1 and B_p042_c0 and B_p045_c0 and B_p053_c0 and B_p056_c1 and B_p066_c0 and B_p088_c1 and B_p090_c0 and B_p090_c1 and B_p101_c1 and B_p103_c1 and B_p105_c0 and B_p105_c1 and B_p124_c0 and B_p151_c1 and B_p164_c0 and B_p173_c0 and B_p187_c1 (4/4 each, 4096-token cap, retained) — disclose, not a technical bad row. Remaining 0 candidates and Q3O pending.


> **UPDATE 2026-12-25T01:45Z:** The body of this draft is the 01:13Z snapshot (4/384). The supervisor has since completed B_p175_c0/c1: formal B records are now **6/384** (all EOS/EOS; wall 304.69 / 232.85 s; audio 302.36 / 249.88 s; cumulative wall 1560.80 s / audio 1618.11 s, aggregate offline RTF **0.9646**; torch peak 23,334 / 25,196 MiB; Windows shared 3.14 / 5.87 GiB). A **non-WSB original listening probe** (listening1) stalled in NAR for >9 min and was aborted (INCIDENTS.md / INC-001; excluded from every distribution/denominator). The supervisor is paused; all PENDING statuses are unchanged; see `STATUS.json` and `generation_runs_B.jsonl`.

**Campaign:** `YUE2-INT8-1.4-RX7900XTX-WSL2-B` · **status: review snapshot 2026-12-25T01:12Z · NOT FINAL ACCEPTANCE**
**Read first:** this is an evidence-led interim brief. At snapshot: 4/384 formal generations valid; scoring/evaluation incomplete; Q3O placement pending; no final quality claim.

## 1. Four questions, short answers

1. **Can a developer generate complete 48 kHz stereo songs on Windows via WSL2 + ROCm + one RX 7900 XTX 24 GB?** Yes for the evidence obtained: an isolated ROCm 10.1.0 environment was rebuilt on WSL2; four formal B candidates (two prompt pairs) completed with natural EOS/EOS: 279.92 s, 309.56 s, 236.88 s and 239.52 s of audio in 275.4, 339.3, 199.0 and 209.6 s client wall time. This is not yet a 384-song statement. The first pair required WDDM shared-memory spill for its second song (torch max reserved 25,790 MiB; Windows shared 5.89 GiB; committed 28.66 GiB), so “pure 24 GB residency” is **not** claimed.
2. **Who did what?** The published INT8 H128 delta quantizes 165 AR-decode linear layers (we counted 165 weight_int8 + 165 weight_scale); prefill, lm_head, V/down exceptions, NAR and VAE remain BF16/FP32. The author’s H128 activation reuse is distinct from the research patch’s fused `quantize_act_h128` + `gemv_int8_block_kernel` (16 `v_dot4_i32_i8` on gfx1100). Our v1.4 adds a 24 GB pool-control patch and a WSL2 SONAME-link fix. H’s B4-Safe “rows=1 INT8 GEMV already active” statement is **not supported** by the locked source (rows-per-warp is 4); see `B4_SAFE_REVIEW.md`.
3. **Efficiency / quality?** Four-candidate aggregate offline RTF is 0.9600 (1.0416× realtime) — descriptive only, no BF16 denominator. p187 c0 spends 145.8 s in semantic and 82.9 s in NAR. Fresh numerics show dequant relative L2 max **0.00151846 > 1e-4 → NUMERICS FAIL**; same-quant-input GEMV is 165/165 bit-exact. Final PER/SongBench/MuQ-MuLan/AllMusicCaps/Q3O tables are not yet complete; no quality claim is made.
4. **What is review-ready / what must wait?** Review-ready: WSL2 ROCm 10.1 environment and verification, WSL SONAME fix, 24 GB pool analysis/patches, fresh numeric result, B4-Safe correction, claim ledger and author questions. Must wait: full 384 generation, 1,536 ASR repeats, 1,920 candidate metric values, 192-prompt selection, Q3O full-length placement and independent remote readback.

## 2. Measured environment

| | |
|---|---|
| Host | Windows 11 Pro 26300, i7-13700K, 32 GiB RAM; WSL2 Ubuntu 24.04, WSL 3.0.5.0, kernel 6.18.58.1-microsoft-standard-WSL2 |
| GPU | AMD Radeon RX 7900 XTX, gfx1100, 25,728,102,400 B (23.96 GiB), 48 CU, driver 32.0.32029.2010 |
| Interface | `/dev/dxg` + DXCore only, no `/dev/kfd`; WDDM dedicated/shared counters sampled independently at 1 Hz |
| Runtime | isolated ROCm 10.1.0 / HIP 7.16.26385 / torch 2.14.0+rocm10.1.0 / Triton 3.8.0+git669b31ac / Transformers 5.17.0 |
| Verification | 8/8 runtime checks PASS (identity, library provenance, matmul, fresh hipcc, HIP graph, Triton, MIOpen, native flash seqused_k); preflight PASS |

**Key WSL detail:** the SDK lacks unversioned `librocdxg.so`; the loader fell back to `/opt/rocm/lib/librocdxg.so` (ROCm 7.2.4) and crashed on missing `hsaKmtSetPersistingCacheSize`. Fix: SONAME links in `runtime-rocm101/sdk_links` first on `LD_LIBRARY_PATH`. No old ROCm library appears in `/proc/self/maps`.

## 3. Capacity: pool fix, tests, and the honest negative result

Patch 0003 (env gate `SGLANG_YUE2_CAPACITY_24GB=1`): keep one active NAR velocity graph (sync→close→GC→empty_cache→recapture on shape change); globally idle AR sessions ≤1 across buckets; honour `query_chunk_size` in fallback. P0 (non-formal, 40.96 s): 4 same-shape requests bounded at 18.1 GB torch max reserved; 4 shape-switch requests: 4 captures, 3 evictions, `shape_count=1`, 0 busy fallbacks, all success. Formal pair B_p187: c0 23,170 MiB torch max reserved (Windows dedicated 23.42 GiB, shared 2.54 GiB); c1 **25,790 MiB** (shared 5.88 GiB, committed 28.66 GiB, host free 8.5 MB). Handoff after server exit returned dedicated to ~1.33 GiB baseline. The second long song **depends on WDDM shared spill**; do not call this pure 24 GB residency.

## 4. Acceleration and correctness evidence

- 165 modules; 330 delta tensors; fused dispatch in real server identity; extension sha256 `37dacb4b…`; object sha256 `7289797e…`; device code sha `62b4d39c…`.
- gfx1100 device ISA: 16 × `v_dot4_i32_i8`, both gemv and activation kernel present.
- Native ATen flash attention with non-null GPU `seqused_k`: max abs diff 0.004307, mean 0.000723; tail-poison leak 0.0. P0/formal timing fields: `attention=flash`, `execution=cuda_graph`, `sampler=deepselect_step_graph`.
- Fast NAR: session-fast logs, query tile 1024 for long shapes, backend `triton_fallback` (no gfx1100 AOT sgl_kernel). NAR velocity pool counters: 64 replays per P0 request; captures/evictions behave as designed.
- Not yet re-verified on v1.4: independent AR replay hook counts, fresh VAE tolerance, full sampler kernel trace. Don’t claim “all optimisations verified”.
- New numerics: dequant rel L2 max 0.00151846 → **FAIL** (threshold 1e-4); quant-code agreement 0.99989164; scale rel 1.06e-7; same-quant-input GEMV 165/165 exact 1.0. H’s old forced-replay result is not inherited (no new R arm).
- Cross-check (calibration only): v1.4 p059 c0/c1 FLAC/PCM24/frames/tokens equal H’s old records bit-for-bit; wall 199.0/209.6 s vs 230.8/234.8 s. Not a controlled speed claim.

## 5. Required before a joint release

Complete 384 generation; 1,536 ASR repeats with one frozen backend; all five metrics/full-length Q3O; 192 selection; recompute and remote readback; fresh VAE tolerance; AR replay hook counts; resolve WDDM capacity policy for all songs. Evidence map: `EVIDENCE_INDEX.md`; claims: `BLOG_CLAIMS.md`; author questions: `AUTHOR_REVIEW.md`; draft blog: `BLOG_EN.md` / `BLOG_ZH.md`.

*No AMD endorsement, no author approval, no upstream merge, no publication has occurred.*


## Q3O 24 GB capacity probe (2026-12-27)

Measured free VRAM 23.26 / 23.96 GiB (torch.cuda.mem_get_info). The frozen planner chooses 13 resident / 35 streamed layers in both layered and hybrid modes; streamed expert weights are 39.38 GiB, above host MemTotal 23.47 GiB, MemAvailable 22.4 GiB and 64 MiB memlock. **Q3O 24GB placement is NOT FEASIBLE with the frozen engine**; Q3O stays 0/PENDING (not zero-filled). 1536/1920 candidate metric values (4 of 5); 192 selected prompts use four metrics only. Details: analysis/Q3O_24GB_CAPACITY_PROBE.md and analysis/q3o_capacity_probe_24gb.json.
