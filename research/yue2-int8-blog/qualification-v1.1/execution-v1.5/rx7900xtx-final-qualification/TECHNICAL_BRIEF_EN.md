# TECHNICAL BRIEF (EN) — YuE2 INT8 H128 v1.5 qualification on Radeon RX 7900 XTX 24 GB

**Campaign:** `YUE2-INT8-1.5-RX7900XTX-FINAL-QUALIFICATION` · **Branch:** `validation/yue2-int8-v15-final-qualification` · **Snapshot:** 2026-12-27T03:00Z (F03 VAE supplementary executed: VAE_NUMERICS_PASS=FAIL; Q3O cancelled by user; F10 complete; native-PER switch; F02/F05/F12 retained; 2026-12-27 11:00 CST) · **Evidence root:** E (`execution-v1.5/rx7900xtx-final-qualification/`).

**This is a review snapshot, not final acceptance and not an AMD- or author-endorsed publication.** Claim IDs refer to `BLOG_CLAIMS.md`; claim → raw data → recompute maps are in `EVIDENCE_INDEX.md`; gate-by-gate status is in `FINAL_ACCEPTANCE.json`.

## 1. Bottom line

- On one **AMD Radeon RX 7900 XTX 24 GB** (gfx1100, 48 CU) under Windows 11 + WSL2 Ubuntu 24.04 + ROCm 10.1.0, the inherited v1.4 B0 ledger has **384/384 formal B candidates** for 192 WildSongBench prompts (94 zh / 98 en). [V15-GEN-01]
- **Offline weighted RTF = 0.93815195** (1.066× realtime), P50 0.910882, P95 1.106166, 308/384 below RTF 1. This is request-to-response throughput; not streaming/TTFA. [V15-GEN-03, V15-GEN-06]
- **4 of 5 WildSongBench metrics are complete**: 1536 native ASR repeats (all `native-vllm-rocm101-0.36.0`), 1536/1920 candidate values, 192 selected prompts, 768/960 selected values. **Q3O is 0/384 and the Q3O workstream is CANCELLED_BY_USER** (user decision due to insufficient VRAM; evidence archived, no zero-fill, no further Q3O work), so `WSB_1920_PASS` and `SELECTED_960_PASS` remain **FAIL**. [V15-WSB-02, V15-Q3O-01]
- Selected-192 (native-PER four-metric selection), descriptive: micro PER **8.410751%**, SongBench **6.720979**, MuQ-MuLan **0.503760**, AllMusicCaps **0.409897**. All-384: PER 17.755349%, SB 6.709830, MuQ-MuLan 0.501164, AMC 0.405755. (v1.4 fallback reference: 37.616932 / 17.406889 / 6.716364 / 0.504464 / 0.410076, in `v14_fallback_inherited/`.) [V15-WSB-03, V15-WSB-04, V15-NATIVE-03]
- **The INT8 numeric gate is FAIL**: original dequant rel-L2 max 0.00151846 > 1e-4; forced replay R/B top-1 0.961738 < 0.99, rel-L2 max 0.059733 > 0.01. A corrected exact reference explains 668/6,164,480 activation mismatches and passes six activation-level items, but does not rescue the forced replay. "Lossless" is not claimed. [V15-NUM-01, V15-NUM-02, V15-NUM-04, V15-NUM-08]
- **Native ROCm vLLM PER is PASS (vLLM 0.36.0+rocm101, not 0.19.1)**: 1536/1536 native ASR rows (384 slots × 4), 0 errors, all-4-identical 384/384; sequential max_num_seqs=1 (batch4 rejected), kv cap 2.5e9, sdk prompt, greedy 4096. Native transcripts are NOT transcript-identical to the v1.4 fallback (text exact 4/384; native better 360, worse 17, equal 7) → new independent PER protocol; fallback kept at `v14_fallback_inherited/`. [V15-VLLM-01..03, V15-NATIVE-01..03]
- **Q3O CANCELLED_BY_USER**: at 23.48 GiB free VRAM the planner puts 13 layers resident and streams 35 layers = 39.38 GiB expert weights vs 23.47 GiB host RAM; a 13/35 load test passes, the single-audio disk-hybrid probe was not completed. On 2026-12-27 the user cancelled all Q3O-related work due to insufficient VRAM; evidence is archived, no zero-fill, and there will be no further Q3O work. [V15-Q3O-01..04]
- **F02 HIP Graph / DeepSelect PASS (hook-level); F10 PERF ATTRIBUTION COMPLETE PASS (with caveats); F03 VAE numeric thresholds PASS but strict gate FAIL (supplementary) / performance PASS**; all 18 gates are decided — no PENDING gates remain. **F12 interim remote verification is PASS** at `072621e1…` (401 manifest entries, 0 mismatch; PRE-NATIVE/pre-F10/pre-VAE, superseded; see §12). [V15-GRAPH-01, V15-DS-01, V15-VAE-01..04, V15-PERF-01..06]

## 2. Gate snapshot (18 gates)

| gate | status at snapshot | one-line evidence |
|---|---|---|
| ENVIRONMENT_PASS | **PASS** | `evidence/v15_environment_verification.json`: 8/8 runtime checks after WSL restart |
| DATA_INTEGRITY_PASS | **PASS** | `INDEPENDENT_RECOMPUTE.json`: 0 errors, all hashes/counts/slots/selection consistent (4-of-5 state) |
| HIP_GRAPH_PASS | **PASS** | F02: 19 requests; 43,701/43,701 AR replays; 1,216/1,216 NAR; 15/15 hook sites; 0 eager fallback; hook-level evidence |
| DEEPSELECT_PASS | **PASS** (hook-level) | 51/51 topk calls (fused_small_k); 19/19 step_graph; no kernel-level count |
| VAE_NUMERICS_PASS | **FAIL** (strict; numeric thresholds PASS) | all 8 numeric thresholds PASS (44 pairs / 11 inputs; worst max_abs 2.4244e-5, NRMSE 2.0729e-6, SNR min 113.67 dB); repeatability 11/11; V1==v1.4 formal hashes for 8 real latents; V0↔V1 PCM24 NOT bit-identical (0/11; FLAC 0/11); supplementary fixed-evaluator paired validation EXECUTED: 3/8 PER equal, 4/8 shift +0.13..+1.95 pp, 0/8 new truncation, 1/7 prompts winner flip (p105 c1→c0) → no-winner-flip clause NOT cleanly satisfied |
| VAE_PERFORMANCE_MEASURED | **PASS** | 14.83× steady-state (V0 473.47 s→V1 31.92 s over 11 inputs; starts 14.78×/14.89×); V1 0.01050 s/audio-s; cold first-latent 133.64→4.55 s; peak torch reserved 11.87 GiB; VAE decode 3.54% audio, RTF excl VAE 0.9021, VAE contribution 0.0360 |
| INT8_HARDWARE_PASS | **PASS** | `INT8_ISA_VERIFICATION.json`: 16 `v_dot4_i32_i8`, both kernels, extension 12c4e7fc… |
| INT8_NUMERICS_PASS | **FAIL** | dequant rel-L2 0.00151846 > 1e-4; corrected ref passes 6 items but gate FAIL by original thresholds |
| FORCED_REPLAY_PASS | **FAIL** | top-1 0.961738 < 0.99; rel-L2 max 0.059733 > 0.01 |
| NATIVE_PER_PASS | **PASS** | 1536/1536 native rows, 0 errors; vLLM 0.36.0+rocm101 (not 0.19.1); sequential; kv cap 2.5e9 |
| ASR_REPRODUCIBILITY_RESOLVED | **PASS_WITH_SCOPE** | attribution + D1/D2 exact reproduction; remediation not done; env isolation/batch8 replay pending |
| Q3O_FULL_PASS | **CANCELLED_BY_USER** | 0/384; user decision (insufficient VRAM); evidence archived; no zero-fill; no further Q3O work |
| WSB_1920_PASS | **FAIL** | 1536/1920 |
| SELECTED_960_PASS | **FAIL** | 768/960 |
| PERFORMANCE_ATTRIBUTION_COMPLETE | **PASS** | F10: 23 pairs/46 members/15 sessions/0 failed; 1024 1.1863× clear, 2048 1.1491× CI includes 1.0 (no clear speedup), natural 1.0955× length-confounded, overall stratified 1.1134× [1.0497,1.1858]; RTF recompute done |
| BLOG_CLAIMS_AUDITED | **PASS** | `BLOG_CLAIMS.md` + this deliverable set |
| GITHUB_PUBLISHED | **PASS** (interim) | remote-verified commit 072621e1…; PR #57 draft; 401 manifest entries |
| REMOTE_VERIFIED | **PASS** (interim) | `REMOTE_VERIFICATION.json`: 401 entries, 0 mismatch, recompute equal, doc links 0 broken |

## 3. What v1.5 is — and what it is not

v1.5 does **not** re-run generation. It re-audits the inherited v1.4 B0 ledger (same files, same hashes) and adds verification experiments: INT8 numeric RCA and corrected reference, forced replay, ASR cross-platform RCA and reproducibility, vLLM build attempt, Q3O capacity path, HIP-graph replay hooks, VAE qualification, R/B ablation, independent CPU recompute and bootstrap, and this claims audit. [V15-ENV-04]

There is **no new BF16 arm**: no same-machine BF16→INT8 speed-up or quality/non-inferiority claim. W7900D (v1.3) data are a different machine and appear only in the ASR cross-platform audit and winner-change comparison; they are never this GPU's measurement. The listening link is the authors' official demo, not this run's output. [V15-ENV-05, V15-PERF-02, V15-DEMO-01]

## 4. Coverage, generation validity and timing

- 384/384 candidates, status success; attempts_used=1 on all; 192 prompts × 2 candidates (94 zh, 98 en). [V15-GEN-01]
- **EOS correction**: 376/384 ABC and 378/384 semantic sequences ended EOS; 10 candidates hit at least one generation cap (8 ABC, 6 semantic, 4 both), all retained; 2 selected after the native-PER re-selection (B_p113_c1, B_p164_c1; formerly 3 under fallback). "All 384 ended EOS/EOS" is wrong. [V15-GEN-02]
- Offline weighted RTF 0.93815195 = 81,364.538 s client wall / 86,728.528 s audio; mean 0.921264, P50 0.910882, P95 1.106166, min 0.726559, max 1.223540; RTF<1 308/384. [V15-GEN-03]
- Stage totals: ABC 11,815.1 s (14.5%), semantic 42,853.4 s (52.7%), NAR 23,494.8 s (28.9%), VAE decode 3,068.0 s (3.8%), VAE write 56.6 s; VAE is 3.77% of client wall. [V15-GEN-04]
- Development-campaign wall: 81,364.5 s successful-request client wall (22.60 h); batch wall sum 101,760.4 s (28.27 h); supervised window 157,255.0 s (43.68 h; 35.92 h excluding a 7.24 h pause); 35 supervisor starts; 245 batch starts/248 records; 17 blocked-slot events; 2 quarantined partial runs. [V15-GEN-05]
- Memory: `peak_memory_mb` (torch max reserved) median 23,919, P95 25,686, max 26,406; 157/384 > 24,576 MiB. WDDM shared memory is separate and is not dedicated VRAM. v1.4 Windows counters for B_p187: c0 23,170 MiB reserved / 23.42 GiB dedicated / 2.54 GiB shared; c1 25,790 MiB reserved / 28.66 GiB committed / 5.88 GiB shared. No pure-24 GB-residency claim. [V15-GEN-07; D `VRAM_24GB.md`]

## 5. Quality: four of five WildSongBench metrics

| scope | n | micro PER | SongBench | MuQ-MuLan | AllMusicCaps | Q3O |
|---|---:|---:|---:|---:|---:|---:|
| all 384 (native PER) | 384 | 17.755349% | 6.709830 | 0.501164 | 0.405755 | CANCELLED_BY_USER (0/384) |
| selected 192 (native PER, 4-metric) | 192 | 8.410751% | 6.720979 | 0.503760 | 0.409897 | PENDING (0/384) |

Language strata, bootstrap CI table, selection rule, winner flips (native selection: 55/192 fallback→native, 79/192 v1.3→native; 17 of 57 same-audio), native ASR truncation (8 all-4-truncated = 32 repeats; 4 empty = 16 repeats; 3 PER>100%), and top outliers are in `WSB_FULL_RESULTS.md` and `WSB_STATISTICS.json`. [V15-WSB-03..10, V15-NATIVE-01, V15-WSB-09]

Bootstrap (native PER): 20,000 resamples, prompt unit, language-stratified, seed 74074, two-sided 95% percentile CI. Selected-192: PER [6.906316, 10.120847], SB [6.669672, 6.769483], MuLan [0.490327, 0.517345], AMC [0.388748, 0.431144]. All-384: PER [11.550348, 26.787221], SB [6.663082, 6.753326], MuLan [0.487813, 0.514299], AMC [0.385694, 0.426166]. [V15-WSB-06]

Selection (recomputed with native PER) is per candidate min(PER, edits, |hyp−ref|, repeat_index), per prompt min(PER, edits, |hyp−ref|, candidate_index); with Q3O missing it is a four-metric selection. All-384 micro PER includes retained truncation loops and is not a quality estimate. No BF16 comparison, no significance/non-inferiority test, no human listening study. The native-vs-fallback PER difference is a new protocol, not a quality gain. [V15-WSB-07, V15-WSB-10, V15-NATIVE-01]

## 6. INT8 numerics and hardware — the gate stays red

| check | old v1.4 reference | corrected exact reference |
|---|---:|---:|
| scale relative diff max (≤1e-6) | 1.0587e-7 PASS | 0 PASS |
| quant code agreement (≥0.999) | 0.99989164 PASS | 1.0 PASS |
| code max abs diff (≤1) | 1 PASS | 0 PASS |
| dequant relative L2 max (≤1e-4) | **0.00151846 FAIL** | 0.0 PASS |
| GEMV same-quant exact (≥0.99) | 1.0 PASS | 1.0 PASS |
| GEMV relative L2 (≤1e-3) | 0.0 PASS | 0.0 PASS |

Root cause: 651/668 mismatch from `amax * float32(1/127)` reciprocal-scale vs correctly rounded `amax/127`; 17 from bf16-matmul vs fp64-butterfly rotation rounding. Corrected reference: fp64 rotation → one bf16 round → amax → correctly rounded fp32 scale → RNE → clamp; frozen in `analysis/f04/REFERENCE_CORRECTION_PREREG.md`, reference path only (`SGLANG_YUE2_INT8_QUANT_REF=exact`, production B0 kernel unchanged). [V15-NUM-02]

**Forced replay still fails** (B_p187_c0, 9435 steps): top-1 0.961738 (<0.99), rel-L2 max 0.059733 (>0.01), median 0.006754; first top-1 divergence step 210, first nonzero logit diff step 27; abc 0.99548, transition 1.0, semantic 0.94999. Old-R vs B: top-1 0.961314, relL2 0.125342. [V15-NUM-04]

Extended capture: 4 extra requests, 24,657,920 codes, 1 corrected-reference mismatch (B_p031_c0) → combined 1/30,822,400. Extended run partial (detail and boundary probes missing). B1 candidate attempted, never got the GPU lock; no B1 numbers; production B0 unchanged (kernel sha 07270eb5…, extension 12c4e7fc6b19df56, .so 37dacb4b…, device code 62b4d39c…, 16 `v_dot4_i32_i8`). [V15-NUM-03, V15-NUM-06, V15-NUM-07, V15-NUM-09]

The 384 B0 generations/scoring remain applicable as the B0 ledger because the production kernel binary is unchanged. Tolerance is not losslessness; no non-inferiority claim. [V15-NUM-08]

## 7. ASR cross-platform difference and reproducibility (F06)

**Scope: this F06 section concerns the inherited v1.4 `transformers-rocm-fallback` ledger only.** 223/384 slots are audio-identical across v1.3 and v1.4 (all three hashes); 31 have different PER; 12 differ >1 pp; 5 >5 pp; max +72.3935 pp at B_p085_c1. 57 prompts have both candidates audio-identical; 2 fallback winner flips (p075, p114) among them; overall 56/192 prompts change winner in the old fallback comparison. Native selection: 55/192 flips fallback→native. [V15-ASR-01, V15-WSB-08]

Attribution: the only scoring-relevant change is evaluator patch 0011, inner ASR batch 8→1 (v1.3 used config 8, inferred from the pre-0011 code path), amplified by greedy Qwen3-ASR near-ties. Not audio, formula, truncation, model or selection. D1 (p065_c1 alone) and D2 (its original 8-candidate batch) reproduce v1.4 **exactly on 8/8 slots including text** under the full v1.4 worker env; E1 (missing env extras) is deterministic but differs 7/8. [V15-ASR-02, V15-ASR-03]

Not done: per-variable env isolation and direct H-side batch8 replay; **not remediated** — the two ledgers remain different evaluator configurations, must not be mixed, and a single-config 384×4 rerun would cost ~5.72 h. [V15-ASR-04, V15-ASR-05]

## 8. F02 PASS (hook-level); F10 PASS (with caveats); F03 numeric thresholds PASS / gate FAIL (supplementary); performance PASS

- **F02 HIP graph — PASS.** In the real worker (hook digest c090b684…, 15/15 required sites, pid 567494 == worker identity pid; fail-loud tests raise) 19 instrumented requests covered warmup, fixed short, zh full, en full, long song, 4 shape switches (1024→2048→512→1024), 8 consecutive fixed-short and 2 trace probes. Observed == expected: **43,701/43,701 AR main-graph replays** (9,814 abc + 53 transition + 33,834 semantic), **1,216/1,216 NAR velocity replays** (64 per request = 2×32 ODE steps), 8 AR captures (8/8 ok, 0 failures), 0 eager fallbacks; 19/19 requests reconciled. Outputs unchanged vs an uninstrumented session: token arrays, latent and audio sample data bit-identical (short, zh_full); wall 22.17 vs 21.80 s (+1.7%), 158.03 vs 157.48 s (+0.35%). Limits: source-level hook in the same worker (not an external hardware counter); no kernel-level topk count. Response labels are not the evidence. [V15-GRAPH-01, V15-GRAPH-02]
- **F02 DeepSelect — PASS (hook-level).** Step-graph branch entered 19/19; 51/51 topk calls accounted (19 eager first sample + 24 capture warmup + 8 capture body; topk_calls = 1 + 4×captures, 19/19), all on the fused small-k AMDGPU path (rows=1, width=184832, k=100, k_pad=512), no fallback path. torch.profiler recorded CPU ops only (0 kernel events): hook-level, not kernel-level, count. Not NVIDIA DeepSelect; the ROCm path is the flash-float AMDGPU adapter. [V15-DS-01]
- **F03 VAE — numeric thresholds PASS but strict gate FAIL (supplementary); performance PASS.** 44 V1×V0 start pairs / 11 inputs (8 real zh/en + boundary 1023/1024/1025), 2 independent processes per variant, 5 steady decodes/input/variant. All 8 frozen numeric thresholds PASS: worst max_abs 2.4244e-5, NRMSE 2.0729e-6, SNR min 113.67 dB, multires_logmag_nrmse 1.4946e-6, peak_rel 9.5439e-7, rms_rel 6.1642e-9, silence 5.3778e-7, clip 0.0; finite/shape/SR/channels/length OK. V0/V1 repeatability 11/11; V1 outputs equal v1.4 formal candidate hashes for the 8 real latents. **BUT V0↔V1 PCM24 is NOT bit-identical (0/11; FLAC 0/11) → the vae_tolerance supplementary fixed-evaluator paired validation was EXECUTED: 3/8 slots PER exactly equal; 4/8 shift +0.13..+1.95 pp; 0/8 new ASR truncation; 1/7 prompts winner FLIP (p105 c1→c0; pre-existing v1.4 4/4-truncation outlier B_p105_c0 6.355→0.198 on V0 audio; fully paired p115 no flip). The no-winner-flip clause is NOT cleanly satisfied → VAE_NUMERICS_PASS = FAIL (strict gate; numeric thresholds PASS); no bit-identical or quality non-inferiority claim.** Performance: **14.83× steady-state** (V0 473.47 s vs V1 31.92 s over 11 inputs; starts 14.78×/14.89×); V1 0.01050 s/audio-s (1.05%) vs V0 0.15551 (15.55%); cold first-latent 133.64→4.55 s; peak torch reserved 11.87 GiB; WDDM dedicated peak 12.773 GiB, shared 0.403 GiB. Whole-song: weighted RTF 0.9382; VAE decode 3,067.98 s = 3.54% audio; RTF excl VAE 0.9021; VAE contribution 0.0360. [V15-VAE-01..05]
- **F10 R/B ablation — PASS (with caveats; gate reading = preregistered design + 46/46 dispatch proof + complete deliverables, not a claim of significance at every group).** 23 pairs / 46 members / 15 sessions / 0 failed: 10 fixed-1024, 5 fixed-2048, 8 natural. Primary client_wall_s ratio-of-sums (bootstrap 20,000, seed 74074): 1024 258.83/218.17 s = **1.1863×** [1.1845, 1.1883], 10/10>1 (clear); 2048 234.40/203.99 s = **1.1491×** [0.9995, 1.2861] **includes 1.0 → no clear speedup**, 4/5>1; natural 1422.60/1298.56 s = **1.0955×** [1.0152, 1.1879], 7/8>1 but **length-confounded** (B +3.6% tokens, +4.0% audio); overall stratified 1915.83/1720.72 s = **1.1134×** [1.0497, 1.1858], 21/23>1. Token counts equal only at 1024 (semantic seq differs 10/10); 2048 R 9,360 vs B 9,462; natural R 50,932 vs B 52,757; no pair output-identical. Forced replay (9435 steps): R_legacy/B 1.1912×; R_exact/B 1.4111× (supporting only; F04 numeric gate still FAIL). R_exact extra arm NOT measured. [V15-PERF-01..06]
## 9. Native ROCm vLLM (PASS) and Q3O (CANCELLED_BY_USER)

**Native ROCm vLLM PER: PASS (vLLM 0.36.0+rocm101; not 0.19.1).** vLLM 0.19.1 exists only for ROCm 7.2.x (Py3.12, torch 2.10), so no ROCm 10.1 wheel. An addendum built vLLM 0.36.0+rocm101 on Python 3.14 (254 packages, isolated env) and loaded `Qwen3ASRForConditionalGeneration` (83.17 s). First real audio initially failed at the audio encoder `F.conv2d` (`hipErrorInvalidValue`, 20/20 probes; standalone conv2d passed); root cause KV memory pressure, fixed by `kv_cache_memory_bytes=2,500,000,000`. Batch4 validation was rejected (batch4_eq_seq [T,T,F,T]) → sequential max_num_seqs=1. Run 23:35:27Z→00:54:35Z produced **1536/1536 native ASR repeats**, 0 errors, all-4-identical 384/384, mean 2.97 s/call, 640,396 tokens. Final WSB tables use native PER: all-384 micro 17.755349%, selected-192 8.410751%; not transcript-identical to v1.4 fallback (text exact 4/384; native better 360, worse 17, equal 7) → new independent PER protocol. [V15-VLLM-01..03, V15-NATIVE-01..02]

Q3O: 0/384, **CANCELLED_BY_USER** (user decision 2026-12-27, insufficient VRAM; evidence archived, no zero-fill, no further Q3O work). 23.48 GiB free VRAM → planner 13 resident / 35 streamed; streamed experts 39.38 GiB vs 23.47 GiB WSL RAM and 64 MiB memlock → stock pinned hybrid infeasible. New facts: 13/35 layered load works (76 s, 17.46 GiB allocated / 17.52 reserved, VmHWM 9.46 GiB, streamed layers stay meta) and a disk-backed mmap expert store passes tensor-level equality; single-audio end-to-end equivalence probe was not completed. [V15-Q3O-01..04]

## 10. The 11 historical issues (closed; details in BLOG_CLAIMS §3)

I01 mixed snapshots → single snapshot; I02 stale scoring status → 4/5 + Q3O present; I03 B4-Safe rows=1 → INT8 GEMV kRowsPerWarp=4, B4-Safe BF16-only; I04 WMMA → 16 `v_dot4_i32_i8`; I05 24GB → WDDM shared spill disclosed, no pure residency; I06 graph label → independent 19-request hook audit, PASS (hook-level), 43,701/43,701 AR replays; I07 fixed-request speedup → not transferable; F10 PASS with caveats (1024 clear 1.1863×, 2048 no clear speedup, natural length-confounded); I08 tolerance → gate FAIL, no lossless; I09 native vLLM PER PASS (0.36.0, not 0.19.1; new independent protocol; not transcript-identical to fallback); I10 W7900D → separate machine, undefined for this claim; I11 author demo → official demo only, not our measurement.

## 11. What may enter a public claim — and what must be deleted

Use only **VERIFIED** or **VERIFIED_WITH_SCOPE** claims from `BLOG_CLAIMS.md` §1. The hard blocklist is `BLOG_CLAIMS.md` §2 (19 items). Critical sentences that must not appear: "INT8 is lossless / non-inferior"; "numeric gate passed"; "forced replay passed"; "native vLLM 0.19.1 PER" or "native-vs-fallback evaluator equivalence" or "native PER is a quality gain"; "all five WSB metrics / 1920 / 960 / Q3O mean"; "all 384 EOS/EOS"; "pure 24 GB residency"; "W7900D speed-up is whole-song speed-up"; "B4-Safe rows=1 active"; "AMD-endorsed / author-approved"; "the author demo is our measurement"; "the 31 PER differences were fixed".

## 12. F12 interim remote verification (PASS, interim)

Clean-clone remote verification is **PASS (interim)** at commit `072621e1bbd0e9052c74d68fc9cdf415906d9da2` (verified 2026-12-26T23:27:12Z; `REMOTE_VERIFICATION.json`): 401 manifest entries, 0 mismatch/missing/bad-path/extra, path depth OK, independent CPU recompute PASS_4_OF_5_NO_Q3O (n_errors 0, aggregates equal), denominator checks true, doc links 0 broken. This is an **interim snapshot (PRE-NATIVE/pre-F10/pre-VAE)**: the working tree contains later native-PER, F10, Q3O-cancellation and F03 doc edits; the lead must re-commit, re-manifest and re-verify the final snapshot.

## 13. Reviewer route

1. `BLOG_CLAIMS.md` — statuses and hard blocklist. 2. `FINAL_ACCEPTANCE.json` — gate verdicts and three independent judgements. 3. `WSB_FULL_RESULTS.md` — all tables and diagnostics. 4. `NUMERICAL_QUALIFICATION.md`, `INT8_NUMERICS_RCA.md` — numeric gate. 5. `ASR_DIFFERENCE_RCA.md`, `PER_REPRODUCIBILITY.md` — evaluator question. 6. `Q3O_CAPACITY_RCA.md`, `VLLM_ROCM_BUILD.md` — cancelled/blocked gates. 7. `AUTHOR_REVIEW.md` — contribution boundary, licences, open questions. 8. `EVIDENCE_INDEX.md`, `REPRODUCE.md` — evidence map and commands.

*Not an AMD endorsement; not an author-approved publication. Send corrections against claim IDs and evidence hashes.*
