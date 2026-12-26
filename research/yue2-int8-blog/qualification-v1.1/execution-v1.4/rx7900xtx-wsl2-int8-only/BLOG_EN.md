# Full-Song Generation on a 24 GB Radeon GPU: YuE2 on WSL2 with ROCm 10.1 and INT8 H128

> **LATEST SCORING SNAPSHOT 2026-12-26T20:55Z (384/384):** 4/5 metrics complete and independently recomputed for 384 formal candidates: 1536 ASR repeats, 1536 candidate metric values, 192 selected prompts; Q3O missing. Selected-192 descriptive aggregates: micro PER **17.4069%**, mean SongBench **6.716364**, MuQ-MuLan **0.504464**, AllMusicCaps **0.410076** (n=192, not extrapolated). Full table: SCORING_RESULTS_LATEST.md. ASR truncations: B_p012_c0 and B_p012_c1 and B_p021_c1 and B_p042_c0 and B_p045_c0 and B_p053_c0 and B_p056_c1 and B_p066_c0 and B_p088_c1 and B_p090_c0 and B_p090_c1 and B_p101_c1 and B_p103_c1 and B_p105_c0 and B_p105_c1 and B_p124_c0 and B_p151_c1 and B_p164_c0 and B_p173_c0 and B_p187_c1 (4/4 each, 4096-token cap, retained) — disclose, not a technical bad row. Remaining 0 candidates and Q3O pending.


> **UPDATE 2026-12-25T01:45Z:** The body of this draft is the 01:13Z snapshot (4/384). The supervisor has since completed B_p175_c0/c1: formal B records are now **6/384** (all EOS/EOS; wall 304.69 / 232.85 s; audio 302.36 / 249.88 s; cumulative wall 1560.80 s / audio 1618.11 s, aggregate offline RTF **0.9646**; torch peak 23,334 / 25,196 MiB; Windows shared 3.14 / 5.87 GiB). A **non-WSB original listening probe** (listening1) stalled in NAR for >9 min and was aborted (INCIDENTS.md / INC-001; excluded from every distribution/denominator). The supervisor is paused; all PENDING statuses are unchanged; see `STATUS.json` and `generation_runs_B.jsonl`.

**Review draft — 2026-12-25 snapshot. Not a published post, not an AMD or YuE2-author endorsement.**  
At this snapshot, 4/384 formal B candidates have completed (all end in EOS/EOS); the 1,536 ASR repeats, 1,920 candidate metric values and 192-prompt selection are not complete, and the Q3O 24 GB placement is PENDING. This draft therefore makes no full-benchmark quality claim, no cross-machine speed-up claim and no real-time streaming claim. Counts and artefacts are live in `STATUS.json` and `EVIDENCE_INDEX.md`.

## From lyrics to an entire song on Windows

On a Windows 11 host, inside WSL2, on an **AMD Radeon RX 7900 XTX 24 GB**, YuE2 completed the real path: style + lyrics → ABC tokens → semantic codec tokens at 25 Hz → NAR flow matching (32 midpoint steps) → legacy VAE (FP32, core 1024 / halo 16) → 48 kHz stereo FLOAT WAV → PCM24 FLAC using the official clamp order.

Our first formal candidate `B_p187_c0` (seed 831188) produced **279.92 s of audio in 275.40 s client wall time**: 2,435 ABC tokens and 6,998 semantic tokens, both natural EOS; NAR 82.85 s, VAE decode 9.86 s. `B_p187_c1` produced 309.56 s of audio in 339.25 s, also EOS/EOS. These are real requests to a real model on a real GPU, not a trimmed example or a reduced-ODE demo.

## The machine and the WSL traps

| Item | Measured |
|---|---|
| Host | Windows 11 Pro build 26300, i7-13700K, 32 GiB RAM |
| WSL2 | Ubuntu 24.04, WSL 3.0.5.0, kernel 6.18.58.1-microsoft-standard-WSL2, 23.47 GiB RAM + 16 GiB swap |
| GPU | **RX 7900 XTX, gfx1100, 25,728,102,400 B (23.96 GiB), 48 CU**, Windows driver 32.0.32029.2010 |
| GPU interface | `/dev/dxg` + DXCore only; no `/dev/kfd`, no amdgpu sysfs/rocm-smi; WDDM shared-memory spill possible |
| User space | isolated ROCm 10.1.0 / HIP 7.16.26385 / torch 2.14.0+rocm10.1.0 / Triton 3.8.0+git669b31ac / Transformers 5.17.0 |

One WSL-specific fix was essential. The SDK ships `librocdxg.so.1` but not the unversioned `librocdxg.so`; the loader silently fell back to `/opt/rocm/lib/librocdxg.so` from ROCm 7.2.4 and crashed on missing `hsaKmtSetPersistingCacheSize`. Creating SONAME links inside the isolated runtime and putting them first on `LD_LIBRARY_PATH` fixed it. All 8 runtime checks then passed; 0 old ROCm libraries appear in `/proc/self/maps`.

## What is actually INT8 — and what is not

The published `YuE2-3B-INT8-H128` is a **delta**. It quantizes **165 linear layers used by AR decode**; we counted 165 `weight_int8` + 165 `weight_scale` tensors directly in the delta. It does **not** quantize prefill, `lm_head`, V projections, the down projections of layers 9/16/17, NAR or the VAE: those remain BF16/FP32. `lm_head` is BF16 and the legacy VAE is FP32.

Each quantized decode linear applies a normalized Hadamard-128 rotation, then INT8 with per-output-row weight scale and per-token per-128-channel activation scale; the scale contract is `max(amax, 1e-8) / 127`. Research patch 0001 adds `quantize_act_h128` fused activation quantization and `gemv_int8_block_kernel`. Our gfx1100 disassembly contains **16 `v_dot4_i32_i8`** instructions (not WMMA masking as evidence). Server identity independently reports `patched_modules=165`, `quant_dispatch={mode:"fused", fused:true, symbol:"quantize_act_h128"}` and `extension_symbols={linear:true, quantize_act_h128:true}` — not merely an env variable.

## The 24 GB story is a memory-pool story

In H (W7900D 48 GB), torch peak grew from 22.3 GB to 45.6 GB over 76 records. Source accounting pointed to two pools: `VelocityGraphPool` retained up to 8 NAR captured graphs (1.1–1.6 GiB of KV per graph) and `GraphSessionPool` retained up to 4 AR sessions per capacity bucket with no global cap. All 76 H records had distinct NAR shape keys.

Patch 0003 changes capacity policy, not model math. It limits NAR active velocity shapes to **1** and, on a shape switch, synchronises → closes → GC → `empty_cache` → recaptures; it caps globally idle AR sessions to **1**, evicting other-bucket idle sessions before allocating a new GraphAR; it also fixes the pool-full fallback that dropped `query_chunk_size` (actual long-song tile 1024). The gates are frozen env values, recorded in server identity and the runtime fingerprint.

The paths are actually exercised. In a P0 probe (40.96 s audio, ABC≤128 / semantic≤1024, excluded from WSB), four same-shape requests had `shape_count=1`, 1 capture, hits 0→3, 64 replays per request and no fallback; four shape-switch requests (semantic 1024→768→1024→512) produced 4 captures, 3 evictions, 0 busy fallbacks and all succeeded. P0 peak settled around 18.1 GB torch max reserved; the independent Windows 1 Hz counter peaked at 19.77 GiB dedicated and 1.14 GiB shared.

**The boundary we must state clearly:** the formal B_p187 pair succeeded, but c0 reached **23,170 MiB torch max reserved** (Windows 23.42 GiB dedicated, 2.54 GiB shared) and c1 reached **25,790 MiB**, Windows 28.66 GiB committed and **5.88 GiB shared**, with as little as ~8.5 MB of free Windows physical RAM. The second long song relies on **WDDM shared-memory spill**. It is not pure 24 GB residency, and we cannot yet say all 384 songs will finish on spilling alone. This is the central capacity result for author/AMD review.

## Speed: offline RTF 0.96, not a streaming claim

Across the four formal candidates so far, total client wall time was 1023.26 s for 1065.87 s of audio: **aggregate RTF 0.9600** (1.0416× realtime). Per-slot RTF: 0.9839 (p187 c0), 1.0959 (p187 c1), 0.8400 (p059 c0), 0.8752 (p059 c1). This is offline generation throughput, not time-to-first-audio or streaming.

Where the time goes (p187 c0): ABC 36.2 s, semantic 145.8 s, NAR 82.9 s, VAE 9.9 s. Semantic is longest; NAR (32 steps with 1024 query tiles) is second. NAR currently runs the disclosed `triton_fallback`, not a gfx1100 AOT `sgl_kernel`. Cold server load (30–77 s after build caches exist) and the 26 s warmup also count in the user experience, though not in the 384 denominator. Four samples imply about 14 songs/hour or 62 audio-minutes/hour, excluding load/retries — an estimate, not an SLA.

A useful migration probe: v1.4's p059_c0/c1 match H's old records in **FLAC, PCM24, frame count and ABC/semantic token counts bit-for-bit**, while wall time fell from 230.8/234.8 s to 199.0/209.6 s. That shows determinism and local overhead differences, not a controlled speed-up and not an INT8-vs-BF16 claim.

## Numerics: same-quant-input GEMV exactness is not losslessness

Fresh activation captures (165 modules, 2,310 decode calls, K=2048/6144) gave scale max relative difference 1.06e-7 and quant-code agreement 0.99989164 (max code difference 1), but **dequant relative L2 max 0.00151846, above the pre-registered 1e-4 threshold**. The `NUMERICS` gate therefore remains **FAIL**. Same-quantized-input GEMV is bit-exact on 165/165 modules (agreement 1.0, rel L2 0.0): that verifies kernel arithmetic only, not accuracy against BF16.

## What is missing; what we will not claim yet

- Full 384 generation, 1,536 ASR repeats, 1,920 metric values, 192-prompt selection and the Q3O 24 GB placement are incomplete. This draft reports no final PER/SongBench/MuQ-MuLan/AllMusicCaps/Q3O scores and no quality comparison.
- No same-machine BF16 baseline; no same-machine speed-up or non-inferiority claim.
- No native ROCm vLLM result; the ASR backend is `transformers-rocm-fallback` (when scoring proceeds).
- No independent AR replay-hook counts yet; we report real response `cuda_graph`/`deepselect_step_graph` fields and component graph-capture PASS separately.
- No pure 24 GB residency claim; capacity depends on WDDM shared spill for the second long candidate in a pair.
- No upstream merge, no AMD certification, no author sign-off. H's old B4-Safe "rows=1" wording does not apply to the locked INT8 kernel (both kernels are rows-per-warp 4).

## Questions for the YuE2 authors and AMD

1. Do the H128 quantizer details and the BF16 exceptions (`*.v`, 9/16/17 down, prefill) match the intended reference implementation?
2. How should we attribute the research `quantize_act_h128` fused path separately from the authors' activation reuse?
3. Please confirm/correct the B4-Safe rows=1 statement and whether retained-BF16 linears (locked BF16 rows=4) deserve a separate dispatch measurement.
4. Is WDDM shared-memory spilling acceptable for a 24 GB RX 7900 XTX, and are there preferred staged offload policies for long songs?
5. A complete 384/1536/1920 evaluation and Q3O full-length capacity plan are still required before a joint release claim.

## Reproduce and licence

The shortest path, model SHA-256s, commands and resume steps are in `README.md` / `QUICKSTART_WSL2.md`; claim-level evidence is in `EVIDENCE_INDEX.md`. YuE2 weights are CC BY-NC 4.0 per the model card; SGLang, Flash Float, WildSongBench and evaluator assets retain their own licences/attribution. Our local listening package uses separately written original prompts and is excluded from WSB; no restricted dataset lyrics, ASR transcripts or raw audio are published. This is a review draft; nothing has been published, submitted or merged.
