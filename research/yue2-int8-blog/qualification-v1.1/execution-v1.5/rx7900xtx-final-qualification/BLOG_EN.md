# Bringing Near-Real-Time Music Generation to AMD Radeon: Optimizing YuE2 with ROCm and INT8 Quantization

> **Review draft — v1.5 evidence snapshot, 2026-12-27T03:00Z (F03 VAE supplementary executed: VAE_NUMERICS_PASS=FAIL; Q3O cancelled by user; F10 complete; native-PER switch; F02/F05/F12 retained; 2026-12-27 11:00 CST).**  
> Prepared as a candidate joint technical blog for review by the YuE2 authors and AMD. This is **not** an AMD-endorsed publication, not an author-approved post, and not evidence of an upstream merge or AMD certification. Every number below carries a claim ID from `BLOG_CLAIMS.md`; the file-by-file evidence map is `EVIDENCE_INDEX.md`. Paths are relative to the v1.5 evidence root `execution-v1.5/rx7900xtx-final-qualification/` unless prefixed `D/` (v1.4) or `H/` (v1.3).

**At a glance.** On one AMD Radeon RX 7900 XTX 24 GB under Windows 11 + WSL2 + ROCm 10.1.0, YuE2-3B with the published INT8 H128 delta completed **384/384** formal candidate songs for 192 WildSongBench prompts (2 candidates each) — a full-song pipeline from lyrics and style to 48 kHz stereo FLAC. Across those 384 requests the **offline weighted RTF was 0.93815195** (1.066× realtime), with 308/384 requests below RTF 1. [V15-GEN-01, V15-GEN-03] Four of the five WildSongBench metrics are complete: **1536 ASR repeats**, **1536/1920 candidate metric values**, 192 selected prompts, **768/960 selected values**. For the selected 192 (a four-metric selection) the descriptive means are micro PER **8.410751%**, SongBench **6.720979**, MuQ-MuLan **0.503760**, AllMusicCaps **0.409897**; Q3O is **0/384, CANCELLED_BY_USER** (user decision after the 24 GB capacity audit: insufficient VRAM; evidence archived; no zero-fill; no further Q3O work). [V15-Q3O-01] The same native-vLLM PER protocol gives all-384 micro PER **17.755349%** (55,081 / 310,222). [V15-WSB-02, V15-WSB-03, V15-WSB-04]

**Four boundaries belong in the headline, not in a footnote.** (1) The INT8 numeric gate is **FAIL** under its original thresholds: the inherited dequant relative-L2 max is 0.00151846 > 1e-4 and the forced-replay check fails (top-1 0.96174 < 0.99; relative L2 max 0.05973 > 0.01). [V15-NUM-01, V15-NUM-04, V15-NUM-08] (2) **The final PER is a new native-vLLM protocol, not the v1.4 fallback evaluator.** vLLM 0.36.0+rocm101 (not the specified 0.19.1) produced **1536/1536** native ASR repeats, 0 errors, all-4-identical 384/384 → `NATIVE_PER_PASS` = PASS; native transcripts are NOT transcript-identical to the v1.4 fallback (text exact 4/384; native better 360, worse 17, equal 7), so the lower native PER (17.755349% all-384) versus fallback (37.616932%) is a backend/protocol change, not a quality gain. [V15-VLLM-01, V15-VLLM-02, V15-VLLM-03, V15-NATIVE-01] (3) **Q3O is missing and the Q3O workstream is CANCELLED_BY_USER**: 0/384, after a measured 24 GB capacity limit showed insufficient VRAM; user decision, evidence archived, no zero-fill, no further Q3O work. `WSB_1920_PASS` and `SELECTED_960_PASS` remain FAIL. [V15-Q3O-01, V15-WSB-02] (4) **RTF 0.93815 is offline request-to-response throughput**, not streaming, not time-to-first-audio and not full-duplex. [V15-GEN-06]

## 1. The problem: a full song on one 24 GB Windows GPU

YuE2-3B generates songs as a chain: text and lyrics → ABC symbolic plan → semantic acoustic tokens at 25 Hz → NAR flow matching (32 midpoint steps) → legacy VAE (FP32, core 1024, halo 16) → 48 kHz stereo FLOAT WAV → PCM24 FLAC. The base model, the legacy VAE and the INT8 H128 delta are pinned by revision in `AUTHOR_REVIEW.md` §2 and `D/RUNTIME_FINGERPRINT.json`. [V15-CREDIT-01]

This article is about making that pipeline run on a consumer AMD Radeon card in a Windows environment, and about measuring it honestly. The machine is a Radeon RX 7900 XTX (gfx1100, 48 CU, 25,728,102,400 B VRAM) in WSL2 Ubuntu 24.04, with an isolated ROCm 10.1.0 stack; the only GPU interface is `/dev/dxg` + DXCore — there is no `/dev/kfd`. [V15-ENV-01] The stack is not a vendor turn-key setup: it is a pinned PyTorch 2.14.0+rocm10.1.0, HIP 7.16.26385, Triton 3.8.0+git669b31ac and Python 3.12.3 environment, re-verified by 8/8 runtime checks in v1.5 with zero old-ROCm libraries in `/proc/self/maps`. [V15-ENV-02]

None of this is an AMD-certified configuration. It is an independent reproduction environment built around the published model and the `yiakwy-xpu-ml-framework-team` SGLang fork; the contribution boundary — what came from the YuE2 authors, from the fork, and from this qualification effort — is in `AUTHOR_REVIEW.md`.

## 2. What is actually INT8 — and what is not

The `YuE2-3B-INT8-H128` checkpoint is a **delta**, not a standalone model. It quantizes **165 linear layers used by AR decode**: 165 `weight_int8` + 165 `weight_scale` tensors (330 keys in total), with a normalized Hadamard-128 rotation, per-output-row weight scales and per-token per-128-channel activation scales. It does **not** quantize prefill, `lm_head`, V projections, the down projections of layers 9/16/17, NAR or the VAE; those remain BF16/FP32. [V15-CREDIT-01; D `ACCELERATION_AUDIT.md` §1]

The execution path matters as much as the checkpoint. The frozen B path uses the research patches from this qualification line: patch 0001 adds the fused `quantize_act_h128` activation quantization and `gemv_int8_block_kernel`; the real server identity reports `patched_modules=165`, `quant_dispatch.mode=fused`, `symbol=quantize_act_h128`, extension `yue2_int8_block_gemv_12c4e7fc6b19df56`, and `extension_symbols={linear:true, quantize_act_h128:true}`. [D `ACCELERATION_AUDIT.md` §2.1; V15-NUM-06]

The gfx1100 device code contains **16 `v_dot4_i32_i8` instructions**, with both the GEMV and activation-quantization kernels present (device code sha256 `62b4d39c…`, object `7289797e…`, `.so` `37dacb4b…`). That is the INT8 hardware evidence — not WMMA. [V15-NUM-06] One correction to earlier drafts: this INT8 GEMV is **`kRowsPerWarp=4`**. The "rows=1" result called B4-Safe was a BF16-only kernel from a different runtime and was never the active INT8 path; it must not be cited as INT8 acceleration evidence. [V15-CREDIT-01; D `B4_SAFE_REVIEW.md`]

## 3. What we ran, and how the denominator is defined

The v1.5 campaign does **not** re-run generation. It re-audits and independently recomputes the inherited v1.4 B0 ledger, adding new verification experiments (INT8 numerics, graph hooks, VAE, R/B attribution, ASR reproducibility, native vLLM, Q3O). [V15-ENV-04] The 384-slot ledger is 192 prompts × 2 candidates — 94 Chinese and 98 English prompts — with `status=success` and `attempts_used=1` for every slot. [V15-GEN-01]

The protocol is frozen: cot=full, CFG=1.0, ODE32 midpoint, ABC ≤ 4096 tokens, semantic ≤ 9000 tokens, seeds reset per phase. No prompt was dropped, no seed deduplicated, no truncation deleted, no quality-based filtering. [D `SCOPE.md`; `PREREGISTRATION_V15.json`]

**Graph execution is real, not just a label.** In a separate 19-request audit (after the 384 ledger), an env-gated hook in the same worker counted **43,701 AR main-graph replays** against 43,701 expected (9,814 abc + 53 transition + 33,834 semantic), 1,216 NAR velocity replays, 8/8 AR captures and 0 eager fallbacks; 19/19 requests reconciled. The DeepSelect-compatible step-graph branch ran for all 19 requests, with 51/51 top-k calls on the fused small-k AMDGPU path. Token arrays, latents and audio sample data were bit-identical to an uninstrumented session. This is hook-level evidence (no device-side top-k count). [V15-GRAPH-01, V15-DS-01]

One correction we made while auditing: **not every song ends in natural EOS**. 376/384 ABC sequences and 378/384 semantic sequences ended with EOS; 10 candidates hit at least one generation cap (8 ABC, 6 semantic, 4 both); after the native-PER re-selection 2 of those are selected (B_p113_c1, B_p164_c1; 3 under the old fallback selection). [V15-GEN-02] They stay in the ledger. Any text saying "all 384 ended EOS/EOS" is wrong and is removed.

### Offline throughput

| statistic (all 384 candidates) | value |
|---|---:|
| weighted RTF = Σ client_wall_s / Σ audio_seconds | **0.93815195** |
| mean RTF | 0.921264 |
| P50 RTF | 0.910882 |
| P95 RTF | 1.106166 |
| min / max RTF | 0.726559 / 1.223540 |
| RTF < 1 | **308 / 384** (80.2%) |
| Σ client_wall_s | 81,364.538 s (22.60 h) |
| Σ audio_seconds | 86,728.528 s (24.09 h) |

[V15-GEN-03] The language split is in `WSB_FULL_RESULTS.md` §5; it is descriptive and not a claim of equivalence.

Where the time goes (device-reported seconds over all 384): ABC 11,815.1 s (14.5% of the stage total), semantic 42,853.4 s (52.7%), NAR 23,494.8 s (28.9%), VAE decode 3,068.0 s (3.8%), VAE write 56.6 s. VAE decode is 3.77% of the 81,365 s client wall, so an isolated VAE speed-up can move whole-song RTF only within that share. [V15-GEN-04] Semantic decoding is the largest stage; NAR is next.

This is a single-campaign **offline** result. The successful 384 requests cost 81,364.5 s of client wall; the full supervised campaign spanned 157,255.0 s (43.68 h; 35.92 h excluding a 7.24 h pause), with 35 supervisor starts, 245 batch starts / 248 batch records, 17 blocked-slot events and 2 quarantined partial runs. Batch-wall sums are larger because every batch restarts the server with load and capture. These are development-campaign wall clocks, not a steady-state throughput promise. [V15-GEN-05]

### What the fused activation quantization itself saves — the F10 paired R/B ablation

The 384-song RTF above is for the fused path and does not by itself isolate the gain. A preregistered 23-pair paired ablation (10 fixed-1024, 5 fixed-2048, 8 natural; 46 members; 15 sessions; 0 failed; 46/46 dispatch proof) compares R = the author's original Python activation quantization with B = the fused HIP `quantize_act_h128` path, with everything else held constant. The primary endpoint is the ratio of sums of client wall time, with a pair-level bootstrap (20,000 resamples, seed 74074, stratified overall).

| group | pairs | sum T_R → T_B | speedup | 95% CI | reading |
|---|---:|---:|---:|---|---|
| fixed 1024 | 10 | 258.83 → 218.17 s | **1.1863×** | [1.1845, 1.1883] | clear speedup (10/10 > 1) |
| fixed 2048 | 5 | 234.40 → 203.99 s | **1.1491×** | [0.9995, 1.2861] | **includes 1.0 → no clear speedup** (4/5 > 1) |
| natural | 8 | 1,422.60 → 1,298.56 s | **1.0955×** | [1.0152, 1.1879] | CI excludes 1.0, but **length-confounded** (7/8 > 1) |
| overall stratified | 23 | 1,915.83 → 1,720.72 s | **1.1134×** | [1.0497, 1.1858] | 21/23 > 1; ratio-of-sums is time-weighted |

The overall ratio-of-sums (1.1134×) is time-weighted; the paired median (1.1846) weights all 23 pairs equally and is dominated by the short fixed-1024 pairs. Token counts are equal only at 1024 (11,520 both; ABC equal 10/10; semantic sequence differs 10/10); 2048 (9,360 vs 9,462) and natural (50,932 vs 52,757, +3.6%) differ in tokens and audio length (natural mean audio 179.78 → 186.98 s, +4.0%). No pair has identical output tokens. A length-controlled forced-trajectory replay (9,435 steps) gives R_legacy/B step-time median **1.1912×** and R_exact/B **1.4111×** — supporting mechanism evidence only; the R_exact extra arm was not measured. This attributes the activation-quantization implementation inside this campaign; it is **not** "every preset / every whole song is faster", not a BF16 comparison and not a quality claim (the F04 numeric gate stays FAIL). [V15-PERF-01..06]

### The VAE path: numeric thresholds PASS, gate FAIL after the supplementary paired validation; timing PASS

F03 re-ran the legacy FP32 VAE decode on 11 frozen latents (8 real zh/en + boundary 1023/1024/1025) with two independent processes per scheme and five steady-state decodes per input and scheme (44 V1×V0 start pairs). All eight frozen numeric thresholds pass — worst max_abs 2.4244e-5 (≤5e-4), NRMSE 2.0729e-6 (≤1e-5), min SNR 113.67 dB (≥80), multires-logmag NRMSE 1.4946e-6 (≤1e-4), peak_rel 9.5439e-7, rms_rel 6.1642e-9, silence 5.3778e-7, clip 0.0 — and all outputs are finite with correct shape, 48 kHz stereo, length. Both schemes are repeatable 11/11; V1 outputs match the v1.4 formal candidate hashes for the 8 real latents. **But V0 and V1 PCM24 are not bit-identical (0/11; FLAC 0/11), which triggers the frozen `vae_tolerance` supplementary fixed-evaluator paired validation. That validation was executed: 3/8 slots had identical PER, 4/8 shifted +0.13 to +1.95 pp, 0/8 introduced ASR truncation, but 1/7 prompts flipped winner — prompt 105 c1→c0 — because the pre-existing v1.4 4/4-truncation outlier B_p105_c0 went from formal PER 6.355 to 0.198 on V0 audio. The rule's no-winner-flip clause is not cleanly satisfied, so `VAE_NUMERICS_PASS` = **FAIL** (strict gate), even though all numeric thresholds pass. The numeric result is retained with that scope caveat; no bit-identical or quality non-inferiority claim is made. [V15-VAE-01, V15-VAE-05]

Performance is a clear pass on the fixed-latent sample: **14.83× steady-state GPU-synchronized** (V0 473.47 s → V1 31.92 s over 11 inputs; start1 14.78×, start2 14.89×; V1 0.01050 s/audio-s = 1.05% of audio vs V0 0.15551 = 15.55%; cold first-latent 133.64 → 4.55 s; peak torch reserved 11.87 GiB; WDDM dedicated peak 12.773 GiB, shared 0.403 GiB, not dedicated). On the v1.4 384-run ledger (read-only), VAE decode is 3,067.98 s = 3.54% of audio: weighted RTF 0.9382, RTF excluding VAE 0.9021, VAE contribution 0.0360. That is why the 14.83× VAE speedup does not mean 14.83× whole-song speedup. `VAE_PERFORMANCE_MEASURED` = PASS. [V15-VAE-01..04]

## 4. What the 384 songs score — with the denominators spoken aloud

WildSongBench is the frozen protocol 2026.09.09.2. Four of its five metrics are complete; the fifth, Q3O, is missing because the user cancelled all Q3O-related work due to insufficient VRAM (CANCELLED_BY_USER; evidence archived; no zero-fill; no further Q3O work). Every table below is therefore a **four-metric** result. [V15-WSB-02, V15-Q3O-01]

| scope | n | micro PER | SongBench | MuQ-MuLan | AllMusicCaps | Q3O |
|---|---:|---:|---:|---:|---:|---:|
| all 384 candidates | 384 | 17.755349% | 6.709830 | 0.501164 | 0.405755 | missing (0/384) |
| selected 192 (4-metric selection) | 192 | 8.410751% | 6.720979 | 0.503760 | 0.409897 | missing (0/384) |

[V15-WSB-03, V15-WSB-04] These are the **native-vLLM** PER numbers on the final v1.5 dataset: 1536/1536 native ASR repeats (384 slots × 4; all-4-identical 384/384). Micro PER is 100 × Σ edits / Σ reference phonemes; the other three are arithmetic means over the same n. The all-384 micro PER includes retained ASR truncation loops and is **not** a quality estimate. The selected-192 numbers describe one campaign, one 192-prompt test set and a four-metric selection — not a population estimate and not a BF16 comparison. The inherited v1.4 fallback-PER dataset is kept at `v14_fallback_inherited/` (all-384 micro PER 37.616932%, selected-192 17.406889%) as reference only. [V15-WSB-10, V15-NATIVE-03]

The selection rule is frozen: per candidate, min(PER, edits, |hyp−ref|, repeat_index); per prompt, min(PER, edits, |hyp−ref|, candidate_index); the winner carries all five metrics. Selection was **recomputed with native PER**: 55/192 prompts change winner relative to the v1.4 fallback selection (79/192 relative to v1.3). With Q3O missing, "selected 192" is a four-metric selection only. [V15-WSB-07, V15-WSB-08]

**Bootstrap.** 20,000 resamples over prompts (the prompt is the unit), language-stratified, seed 74074, two-sided 95% percentile CI: selected-192 micro PER [6.9063, 10.1208], SongBench [6.6697, 6.7695], MuQ-MuLan [0.4903, 0.5173], AllMusicCaps [0.3887, 0.4311]; all-384 intervals are in `WSB_FULL_RESULTS.md` §4. [V15-WSB-06] These are descriptive intervals for this dataset, not a test of superiority or non-inferiority.

**The weak rows are kept.** With native PER, 8 candidates have all four ASR repeats truncated at the 4096-token cap (32 repeats), 4 candidates have empty transcripts (16 repeats), 3 have PER > 100% (max B_p135_c0 at 1339.6%), and 2 selected candidates are 4/4-truncated (B_p103_c0, B_p139_c1). The v1.4 fallback reference had 20/9/5 such candidates. No row was deleted or zero-filled. [V15-WSB-09]

**Winner changes.** After the native switch, 55 of 192 prompts change winner relative to the v1.4 fallback selection (79 of 192 relative to v1.3); 17 of the 57 both-candidate-audio-identical prompts change fallback→native. (The old v1.3→v1.4 fallback comparison had 56 flips, 2 among those same-audio prompts.) [V15-WSB-08] These are PER-protocol changes, not audio changes.

## 5. The evaluator question: same audio, different PER (inherited v1.4 fallback ledger only)

**Scope note:** this section concerns the **inherited v1.4 `transformers-rocm-fallback` PER ledger** (preserved at `v14_fallback_inherited/`), not the final v1.5 native-vLLM PER. The native PER protocol is a separate, new measurement; do not apply these attribution findings to it.

Between v1.3 (W7900D, 48 GB) and v1.4 (RX 7900 XTX, 24 GB), 223/384 slots have identical FLAC, PCM24 and prepared-MP3 hashes. Of those, 31 have a different PER; 12 differ by more than 1 pp; 5 by more than 5 pp; the maximum is +72.3935 pp at B_p085_c1 (D 100.00% vs H 27.606%). 57 prompts have both candidates audio-identical, and 2 of them flip their winner. [V15-ASR-01]

We audited this rather than waving it away. The only scoring-relevant change between the two evaluators is patch 0011, which sets the inner ASR batch to 1 (v1.3 used the config value 8 — inferred from the pre-0011 code path; H did not record the field), amplified by the near-tie sensitivity of greedy Qwen3-ASR decoding. Audio, scoring formula, truncation, model, tokenizer and selection rule are identical; truncation explains only 1 of the 31 differing slots. [V15-ASR-02]

With the **full v1.4 worker environment** (OMP_NUM_THREADS=8, FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE, the wsb_eval cache/HF paths), inner batch 1 reproduces v1.4 PER exactly: p065_c1 alone and its original 8-candidate batch both match on 8/8 slots including transcript text. A probe that omitted those environment extras gave deterministic but different numbers (7/8 differ from v1.4) — so the worker environment is part of the reproducibility condition. [V15-ASR-03]

Two things are **not** done: direct batch8 replay from the H side and per-variable env isolation are still pending, and the difference is **not remediated**. The H and D ledgers remain two different evaluator configurations and must not be mixed. A single-config 384×4 PER rerun would cost about 5.72 h. [V15-ASR-04, V15-ASR-05]

## 6. INT8 numerics: a gate that stays red

The original v1.4 activation check failed its frozen threshold: dequant relative L2 max **0.00151846** > 1e-4 (scale relative diff 1.0587e-7 PASS; quant-code agreement 0.99989164 PASS; max code diff 1 PASS; same-quantized-input GEMV exact 1.0 PASS). The FAIL is retained, not overwritten. [V15-NUM-01]

The RCA found that the reference, not the kernel, accounted for most of the mismatch: 651 of 668 mismatching codes came from the old reference computing the scale as `amax * float32(1/127)` instead of a correctly rounded `amax/127`; 17 came from bf16-matmul versus fp64-butterfly rotation rounding. With a corrected exact reference (fp64 rotation → one bf16 round → amax → correctly rounded fp32 scale → RNE → clamp; frozen in `analysis/f04/REFERENCE_CORRECTION_PREREG.md`, changed on the reference path only, production B0 kernel untouched), the same B0 kernel gives **0/6,164,480** code mismatch and dequant relative L2 0.0 — all six activation-level `kernel_tolerance` items PASS. [V15-NUM-02]

But that is not the whole numeric gate. A forced-replay R/B comparison on one full B trajectory (B_p187_c0, 9435 steps) **FAILS** the original thresholds: top-1 agreement **0.961738** < 0.99 and relative L2 max **0.059733** > 0.01 (median 0.006754); first top-1 divergence is step 210. [V15-NUM-04] The extended capture (4 extra requests, 24,657,920 codes) has 1 corrected-reference mismatch; combined with the original capture, 1 in 30,822,400 codes — but the extended run is partial (the one-mismatch detail and boundary probes are unmeasured). [V15-NUM-03] An fp64-butterfly B1 candidate was attempted but never acquired the GPU lock; no B1 number exists and the production kernel was not changed. [V15-NUM-07]

**The F04 numeric gate is FAIL. Nothing here is "lossless", "non-inferior" or "all thresholds passed".** Same-quantized-input GEMV exactness is a kernel-arithmetic check, not a quality statement. Because the production B0 binary is unchanged (kernel sha, extension, `.so`, device code and ISA identical; only the reference path of `int8_h128.py` changed), the 384 v1.4 B0 generations/scoring remain the B0 ledger. [V15-NUM-05, V15-NUM-08, V15-NUM-09]

## 7. Native vLLM, Q3O (cancelled), HIP Graph, and what remains open

**Native ROCm vLLM PER: PASS — vLLM 0.36.0+rocm101 (not 0.19.1).** vLLM 0.19.1 exists only for ROCm 7.2.x / Python 3.12 and cannot be installed in the frozen ROCm 10.1 stack (installing ROCm 7.x is forbidden). Under a separate addendum we built vLLM 0.36.0+rocm101 in an isolated Python 3.14 environment; `Qwen3ASRForConditionalGeneration` loaded the frozen Qwen3-ASR-1.7B snapshot in 83.17 s. The first real audio initially failed in the audio encoder at `F.conv2d` with `hipErrorInvalidValue` (20/20 probes; standalone conv2d passed); the cause was KV memory pressure, fixed with `kv_cache_memory_bytes=2,500,000,000`. After a batch-4 validation was rejected (one repeat differed by a punctuation token), the formal run used **sequential max_num_seqs=1, greedy max_tokens 4096, sdk prompt** and produced **1536/1536 native ASR repeats** (384 slots × 4) from 23:35:27Z to 00:54:35Z: 0 errors, all-4-identical 384/384, mean 2.97 s/call, 640,396 generated tokens. `NATIVE_PER_PASS` = PASS. The final v1.5 PER tables use these native rows. The native transcripts are not transcript-identical to the v1.4 fallback (text exact 4/384; native better 360, worse 17, equal 7) — a new independent PER protocol, not a quality gain; the inherited fallback ledger is kept at `v14_fallback_inherited/`. [V15-VLLM-01, V15-VLLM-02, V15-VLLM-03, V15-NATIVE-01, V15-NATIVE-02]

**Q3O is missing and its workstream is CANCELLED_BY_USER.** At 23.48 GiB free VRAM the frozen planner chooses 13 resident / 35 streamed expert layers. The 35 streamed layers need 39.38 GiB of expert weights, against 23.47 GiB WSL RAM and a 64 MiB memlock: the stock pinned hybrid store is not feasible. A 13/35 layered load does succeed on 24 GB (76 s, 17.46 GiB allocated, 9.46 GiB host high-water), and a disk-backed mmap expert store passes tensor-level equality — but the end-to-end single-audio equivalence probe and the full 384-song scoring were not completed. On 2026-12-27 the user cancelled all Q3O-related work because of the insufficient VRAM; the evidence is archived, Q3O is 0/384 and never zero-filled, and no further Q3O work will be done. [V15-Q3O-01, V15-Q3O-02, V15-Q3O-03, V15-Q3O-04]

**HIP Graph and DeepSelect are verified — at hook level.** After this draft's 23:00Z cut, F02 closed its 19-request instrumented matrix. An env-gated audit hook in the real worker (digest c090b684…, 15/15 required sites, worker pid 567494 == worker identity pid) observed **43,701 AR main-graph replays** (9,814 abc + 53 transition + 33,834 semantic) exactly equal to independent expectation, **1,216 NAR velocity replays** (64 per request = 2×32 ODE steps), 8/8 AR captures, 0 eager fallback. Token arrays, latent and audio sample data were bit-identical to an uninstrumented session (short, zh_full), with wall +1.7% / +0.35%. DeepSelect is PASS at hook level: 51/51 topk calls accounted (19 eager first sample + 24 capture warmup + 8 capture body; `topk_calls = 1 + 4×captures`, 19/19), all on the fused small-k AMDGPU top-k path (k=100, k_pad=512), no fallback path. Limits: this is a source-level in-worker audit hook, not a hardware counter; torch.profiler recorded CPU ops only (no kernel events), so there is no kernel-level top-k count. [V15-GRAPH-01, V15-DS-01]

**F03 VAE is now complete (previous subsection: numeric thresholds PASS but gate FAIL after the supplementary paired validation; performance PASS). All 18 gates are decided; no PENDING gates remain.** Response labels such as `cuda_graph` / `deepselect_step_graph` remain code-path labels, not counters — the graph claim rests on the hook audit. [V15-GRAPH-02]

## 8. The 24 GB boundary and the memory story

The 24 GB story is not "it fits". The v1.4 capacity patch (0003) limits the NAR active velocity shape to 1, caps globally idle AR sessions at 1, and fixes a pool-full fallback that lost `query_chunk_size`. With that policy the 384-slot campaign completed — but the Windows 1 Hz counters for the long B_p187 pair show c0 at 23,170 MiB torch max reserved (23.42 GiB Windows dedicated, 2.54 GiB shared) and c1 at 25,790 MiB (28.66 GiB committed, **5.88 GiB shared**). Shared memory is not dedicated VRAM. Over the full 384 ledger, 157 candidates have `peak_memory_mb` > 24,576 MiB (torch reserved). We therefore do not claim pure 24 GB VRAM residency. [D `VRAM_24GB.md` §4; V15-GEN-07]

This is also why the Q3O capacity result in §7 matters for the joint story: the 24 GB card can generate the 384 songs with shared-memory spill, but the 30B Q3O judge does not fit the same budget with the frozen engine. The user therefore cancelled all Q3O-related work (CANCELLED_BY_USER; evidence archived; no zero-fill; no further Q3O work).

## 9. Listening

The listening link in this review is the **YuE2 authors' official demo** at https://yiakwy-xpu-ml-framework-team.github.io/AMD-sglang-yue2/. It is **not** an audio measurement from this RX 7900 XTX campaign and was not produced by the v1.5 run. [V15-DEMO-01] No new listening study was performed in v1.5; no human preference claim is made.

## 10. What we are not claiming

No lossless or non-inferior INT8 claim; no numeric-gate pass; no vLLM 0.19.1 claim and no evaluator-equivalence claim for the native PER protocol; no complete five-metric WildSongBench result; no Q3O score; no VAE bit-identical or quality non-inferiority claim (PCM24 non-identical; supplementary paired validation executed and the no-winner-flip clause not cleanly satisfied -> VAE_NUMERICS_PASS=FAIL); no 14.83× whole-song speed-up claim; no BF16-vs-INT8 speed-up; no whole-song speed-up from fixed-request W7900D numbers; no "universally faster" F10 claim, no 2048 clear speedup, no length-matched natural speedup, and no quality claim from F10; no pure 24 GB residency; no WDDM shared memory counted as dedicated; no W7900D measurement presented as this GPU's; no author or AMD endorsement. The full hard blocklist is §2 of `BLOG_CLAIMS.md`.

## 11. For the YuE2 authors and AMD reviewers

We would like review on: (i) the H128 quantizer specification and the BF16 exceptions (`*.v`, 9/16/17 down, prefill); (ii) the attribution boundary between the author fork's activation reuse and the research fused `quantize_act_h128` path; (iii) the B4-Safe rows=1 correction; (iv) whether WDDM shared-memory spill is an acceptable 24 GB deployment story and whether a staged offload policy is preferred; (v) the licence and citation wording (weights CC BY-NC 4.0; see `AUTHOR_REVIEW.md` §3); and (vi) whether this scoped, negative-result-inclusive draft is the right basis for a joint post. [V15-CREDIT-01, V15-LIC-01]

## 12. Reproduce, evidence, licence

Environment, commands and local-only large files: `REPRODUCE.md`. Claim-to-file map and anchors: `EVIDENCE_INDEX.md`. Full tables: `WSB_FULL_RESULTS.md`. Gate-by-gate verdicts: `FINAL_ACCEPTANCE.json`. Audit trail: `BLOG_CLAIMS.md`, `NUMERICAL_QUALIFICATION.md`, `ASR_DIFFERENCE_RCA.md`, `Q3O_CAPACITY_RCA.md`, `VLLM_ROCM_BUILD.md`. Licences: YuE2-3B, YuE2-Vae-legacy and the INT8 H128 delta are CC BY-NC 4.0 (non-commercial weights, cite YuE2 and the delta repository); SGLang is Apache-2.0; this repository is MIT. [V15-LIC-01]

*This is a review draft, not an AMD-endorsed or author-approved publication. It has not been merged, certified or published.*
