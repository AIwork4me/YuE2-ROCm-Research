# TECHNICAL BRIEF (EN) — YuE2 INT8 H128 v1.5 qualification on Radeon RX 7900 XTX 24 GB

**Campaign:** `YUE2-INT8-1.5-RX7900XTX-FINAL-QUALIFICATION` · **Branch:** `validation/yue2-int8-v15-final-qualification` · **Snapshot:** 2026-12-26T23:25Z (F02 addendum; draft cut 23:00Z; 2026-12-27 07:00 CST) · **Evidence root:** E (`execution-v1.5/rx7900xtx-final-qualification/`).

**This is a review snapshot, not final acceptance and not an AMD- or author-endorsed publication.** Claim IDs refer to `BLOG_CLAIMS.md`; claim → raw data → recompute maps are in `EVIDENCE_INDEX.md`; gate-by-gate status is in `FINAL_ACCEPTANCE.json`.

## 1. Bottom line

- On one **AMD Radeon RX 7900 XTX 24 GB** (gfx1100, 48 CU) under Windows 11 + WSL2 Ubuntu 24.04 + ROCm 10.1.0, the inherited v1.4 B0 ledger has **384/384 formal B candidates** for 192 WildSongBench prompts (94 zh / 98 en). [V15-GEN-01]
- **Offline weighted RTF = 0.93815195** (1.066× realtime), P50 0.910882, P95 1.106166, 308/384 below RTF 1. This is request-to-response throughput; not streaming/TTFA. [V15-GEN-03, V15-GEN-06]
- **4 of 5 WildSongBench metrics are complete**: 1536 ASR repeats (all `transformers-rocm-fallback`), 1536/1920 candidate values, 192 selected prompts, 768/960 selected values. **Q3O is 0/384 — BLOCKED**, so `WSB_1920_PASS` and `SELECTED_960_PASS` are **FAIL**. [V15-WSB-02]
- Selected-192 (four-metric selection), descriptive: micro PER **17.406889%**, SongBench **6.716364**, MuQ-MuLan **0.504464**, AllMusicCaps **0.410076**. All-384: PER 37.616932%, SB 6.709830, MuQ-MuLan 0.501164, AMC 0.405755. [V15-WSB-03, V15-WSB-04]
- **The INT8 numeric gate is FAIL**: original dequant rel-L2 max 0.00151846 > 1e-4; forced replay R/B top-1 0.961738 < 0.99, rel-L2 max 0.059733 > 0.01. A corrected exact reference explains 668/6,164,480 activation mismatches and passes six activation-level items, but does not rescue the forced replay. "Lossless" is not claimed. [V15-NUM-01, V15-NUM-02, V15-NUM-04, V15-NUM-08]
- **Native ROCm vLLM PER is PENDING**: vLLM 0.36.0+rocm101 loads Qwen3-ASR; after a KV-memory cap (`kv_cache_memory_bytes=2.5e9`) one native transcript succeeds (B_p108_c1: 215 tokens, native PER 0.02075 vs fallback 0.06415, not transcript-identical), but formal 1536/1536 native rows do not exist (0/1536). All ledger repeats are `transformers-rocm-fallback`. vLLM 0.19.1 has no ROCm 10.1 wheel. [V15-VLLM-01..03]
- **Q3O blocked**: at 23.48 GiB free VRAM the planner puts 13 layers resident and streams 35 layers = 39.38 GiB expert weights vs 23.47 GiB host RAM; a 13/35 load test passes, the single-audio disk-hybrid probe is pending. [V15-Q3O-01..04]
- **F02 HIP Graph / DeepSelect is PASS (hook-level)** at 23:25Z; **F10** R/B ablation has a partial 1024-budget result only (10 pairs; gate PENDING); **F03** VAE V0/V1 qualification is still in flight; no PASS is claimed for them here. **F12 interim remote verification is PASS** at `072621e1…` (401 manifest entries, 0 mismatch; see §12). [V15-GRAPH-01, V15-DS-01, V15-VAE-01, V15-PERF-01]

## 2. Gate snapshot (18 gates)

| gate | status at snapshot | one-line evidence |
|---|---|---|
| ENVIRONMENT_PASS | **PASS** | `evidence/v15_environment_verification.json`: 8/8 runtime checks after WSL restart |
| DATA_INTEGRITY_PASS | **PASS** | `INDEPENDENT_RECOMPUTE.json`: 0 errors, all hashes/counts/slots/selection consistent (4-of-5 state) |
| HIP_GRAPH_PASS | **PASS** | F02: 19 requests; 43,701/43,701 AR replays; 1,216/1,216 NAR; 15/15 hook sites; 0 eager fallback; hook-level evidence |
| DEEPSELECT_PASS | **PASS** (hook-level) | 51/51 topk calls (fused_small_k); 19/19 step_graph; no kernel-level count |
| VAE_NUMERICS_PASS | **PENDING** | F03 in flight; smoke only |
| VAE_PERFORMANCE_MEASURED | **PENDING** | F03 in flight; smoke only |
| INT8_HARDWARE_PASS | **PASS** | `INT8_ISA_VERIFICATION.json`: 16 `v_dot4_i32_i8`, both kernels, extension 12c4e7fc… |
| INT8_NUMERICS_PASS | **FAIL** | dequant rel-L2 0.00151846 > 1e-4; corrected ref passes 6 items but gate FAIL by original thresholds |
| FORCED_REPLAY_PASS | **FAIL** | top-1 0.961738 < 0.99; rel-L2 max 0.059733 > 0.01 |
| NATIVE_PER_PASS | **PENDING** | single-audio native proof after kv cap (`kv_cache_memory_bytes=2.5e9`); 0/1536 native PER rows; 0.19.1 unavailable |
| ASR_REPRODUCIBILITY_RESOLVED | **PASS_WITH_SCOPE** | attribution + D1/D2 exact reproduction; remediation not done; env isolation/batch8 replay pending |
| Q3O_FULL_PASS | **BLOCKED** | 0/384; capacity blocker |
| WSB_1920_PASS | **FAIL** | 1536/1920 |
| SELECTED_960_PASS | **FAIL** | 768/960 |
| PERFORMANCE_ATTRIBUTION_COMPLETE | **PENDING** | F10 partial: 1024-budget group 10 pairs, ratio 1.186345; 2048/natural missing; RTF recompute done |
| BLOG_CLAIMS_AUDITED | **PASS** | `BLOG_CLAIMS.md` + this deliverable set |
| GITHUB_PUBLISHED | **PASS** (interim) | remote-verified commit 072621e1…; PR #57 draft; 401 manifest entries |
| REMOTE_VERIFIED | **PASS** (interim) | `REMOTE_VERIFICATION.json`: 401 entries, 0 mismatch, recompute equal, doc links 0 broken |

## 3. What v1.5 is — and what it is not

v1.5 does **not** re-run generation. It re-audits the inherited v1.4 B0 ledger (same files, same hashes) and adds verification experiments: INT8 numeric RCA and corrected reference, forced replay, ASR cross-platform RCA and reproducibility, vLLM build attempt, Q3O capacity path, HIP-graph replay hooks, VAE qualification, R/B ablation, independent CPU recompute and bootstrap, and this claims audit. [V15-ENV-04]

There is **no new BF16 arm**: no same-machine BF16→INT8 speed-up or quality/non-inferiority claim. W7900D (v1.3) data are a different machine and appear only in the ASR cross-platform audit and winner-change comparison; they are never this GPU's measurement. The listening link is the authors' official demo, not this run's output. [V15-ENV-05, V15-PERF-02, V15-DEMO-01]

## 4. Coverage, generation validity and timing

- 384/384 candidates, status success; attempts_used=1 on all; 192 prompts × 2 candidates (94 zh, 98 en). [V15-GEN-01]
- **EOS correction**: 376/384 ABC and 378/384 semantic sequences ended EOS; 10 candidates hit at least one generation cap (8 ABC, 6 semantic, 4 both), all retained; 3 selected (B_p118_c0, B_p113_c0, B_p164_c1). "All 384 ended EOS/EOS" is wrong. [V15-GEN-02]
- Offline weighted RTF 0.93815195 = 81,364.538 s client wall / 86,728.528 s audio; mean 0.921264, P50 0.910882, P95 1.106166, min 0.726559, max 1.223540; RTF<1 308/384. [V15-GEN-03]
- Stage totals: ABC 11,815.1 s (14.5%), semantic 42,853.4 s (52.7%), NAR 23,494.8 s (28.9%), VAE decode 3,068.0 s (3.8%), VAE write 56.6 s; VAE is 3.77% of client wall. [V15-GEN-04]
- Development-campaign wall: 81,364.5 s successful-request client wall (22.60 h); batch wall sum 101,760.4 s (28.27 h); supervised window 157,255.0 s (43.68 h; 35.92 h excluding a 7.24 h pause); 35 supervisor starts; 245 batch starts/248 records; 17 blocked-slot events; 2 quarantined partial runs. [V15-GEN-05]
- Memory: `peak_memory_mb` (torch max reserved) median 23,919, P95 25,686, max 26,406; 157/384 > 24,576 MiB. WDDM shared memory is separate and is not dedicated VRAM. v1.4 Windows counters for B_p187: c0 23,170 MiB reserved / 23.42 GiB dedicated / 2.54 GiB shared; c1 25,790 MiB reserved / 28.66 GiB committed / 5.88 GiB shared. No pure-24 GB-residency claim. [V15-GEN-07; D `VRAM_24GB.md`]

## 5. Quality: four of five WildSongBench metrics

| scope | n | micro PER | SongBench | MuQ-MuLan | AllMusicCaps | Q3O |
|---|---:|---:|---:|---:|---:|---:|
| all 384 | 384 | 37.616932% | 6.709830 | 0.501164 | 0.405755 | PENDING (0/384) |
| selected 192 (4-metric) | 192 | 17.406889% | 6.716364 | 0.504464 | 0.410076 | PENDING (0/384) |

Language strata, bootstrap CI table, selection rule, winner flips (56/192 total; 2 of 57 same-audio), ASR truncation (20 all-4-truncated = 80 repeats; 9 empty = 36 repeats; 5 PER>100%), and top outliers are in `WSB_FULL_RESULTS.md` and `WSB_STATISTICS.json`. [V15-WSB-03..10]

Bootstrap: 20,000 resamples, prompt unit, language-stratified, seed 74074, two-sided 95% percentile CI. Selected-192: PER [15.071965, 20.030327], SB [6.665590, 6.764781], MuLan [0.489988, 0.518847], AMC [0.388918, 0.431169]. All-384: PER [23.666126, 56.184803], SB [6.663082, 6.753326], MuLan [0.487813, 0.514299], AMC [0.385694, 0.426166]. [V15-WSB-06]

Selection is per candidate min(PER, edits, |hyp−ref|, repeat_index), per prompt min(PER, edits, |hyp−ref|, candidate_index); with Q3O missing, it is a four-metric selection. All-384 micro PER is inflated by retained truncation loops and is not a quality estimate. No BF16 comparison, no significance/non-inferiority test, no human listening study. [V15-WSB-07, V15-WSB-10]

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

223/384 slots are audio-identical across v1.3 and v1.4 (all three hashes); 31 have different PER; 12 differ >1 pp; 5 >5 pp; max +72.3935 pp at B_p085_c1. 57 prompts have both candidates audio-identical; 2 winner flips (p075, p114) among them; overall 56/192 prompts change winner. [V15-ASR-01, V15-WSB-08]

Attribution: the only scoring-relevant change is evaluator patch 0011, inner ASR batch 8→1 (v1.3 used config 8, inferred from the pre-0011 code path), amplified by greedy Qwen3-ASR near-ties. Not audio, formula, truncation, model or selection. D1 (p065_c1 alone) and D2 (its original 8-candidate batch) reproduce v1.4 **exactly on 8/8 slots including text** under the full v1.4 worker env; E1 (missing env extras) is deterministic but differs 7/8. [V15-ASR-02, V15-ASR-03]

Not done: per-variable env isolation and direct H-side batch8 replay; **not remediated** — the two ledgers remain different evaluator configurations, must not be mixed, and a single-config 384×4 rerun would cost ~5.72 h. [V15-ASR-04, V15-ASR-05]

## 8. F02 PASS (hook-level); F10 1024 group complete (gate PENDING); F03 pending

- **F02 HIP graph — PASS.** In the real worker (hook digest c090b684…, 15/15 required sites, pid 567494 == worker identity pid; fail-loud tests raise) 19 instrumented requests covered warmup, fixed short, zh full, en full, long song, 4 shape switches (1024→2048→512→1024), 8 consecutive fixed-short and 2 trace probes. Observed == expected: **43,701/43,701 AR main-graph replays** (9,814 abc + 53 transition + 33,834 semantic), **1,216/1,216 NAR velocity replays** (64 per request = 2×32 ODE steps), 8 AR captures (8/8 ok, 0 failures), 0 eager fallbacks; 19/19 requests reconciled. Outputs unchanged vs an uninstrumented session: token arrays, latent and audio sample data bit-identical (short, zh_full); wall 22.17 vs 21.80 s (+1.7%), 158.03 vs 157.48 s (+0.35%). Limits: source-level hook in the same worker (not an external hardware counter); no kernel-level topk count. Response labels are not the evidence. [V15-GRAPH-01, V15-GRAPH-02]
- **F02 DeepSelect — PASS (hook-level).** Step-graph branch entered 19/19; 51/51 topk calls accounted (19 eager first sample + 24 capture warmup + 8 capture body; topk_calls = 1 + 4×captures, 19/19), all on the fused small-k AMDGPU path (rows=1, width=184832, k=100, k_pad=512), no fallback path. torch.profiler recorded CPU ops only (0 kernel events): hook-level, not kernel-level, count. Not NVIDIA DeepSelect; the ROCm path is the flash-float AMDGPU adapter. [V15-DS-01]
- **F03 VAE**: smoke only — V1 boundary1024 first call 4.136 s, steady 0.412 s, write 0.063 s, torch peak reserved 9.026 GB. Full V0/V1 numerics+boundary+timing matrix pending. No v1.5 VAE PASS yet. [V15-VAE-01]
- **F10 R/B ablation — PARTIAL (gate PENDING).** The 1024-budget group is complete: 10 interleaved pairs, sum T_R 258.828 s, sum T_B 218.173 s, ratio-of-sums **1.186345** (15.7075% time reduction, 40.655 s saved), 95% bootstrap CI [1.184537, 1.188321], paired median 1.185646, 10/10 > 1. But the 2048 group is 0/5 and natural group 0/8 (status `incomplete_groups`), forced replay is null, and semantic token arrays differ 10/10 (abc tokens equal 10/10): a budgeted end-to-end wall-time result, not an equal-output or whole-song claim. [V15-PERF-01]
## 9. Native ROCm vLLM (PENDING) and Q3O (BLOCKED)

vLLM 0.19.1 exists only for ROCm 7.2.x (Py3.12, torch 2.10); no ROCm 10.1 wheel. A separate addendum built vLLM 0.36.0+rocm101 on Python 3.14 (254 packages, isolated env) and loaded `Qwen3ASRForConditionalGeneration` (83.17 s). The first real audio initially failed in the audio encoder at `F.conv2d` with `hipErrorInvalidValue` (20/20 probes; standalone conv2d passed). Root cause was KV memory pressure at the default allocation; `kv_cache_memory_bytes=2,500,000,000` fixed it. One native transcript then succeeded: B_p108_c1 (132.24 s, EN), 215 tokens, finish=stop, 5.037 s, native PER 0.02075 (11/530) vs fallback 0.06415 — NOT transcript-identical. This is a single-audio proof, not the gate: 0/1536 native PER rows, NATIVE_PER_PASS = PENDING; all four-metric ledger repeats remain `transformers-rocm-fallback`. [V15-VLLM-01..03]

Q3O: 0/384 PENDING. 23.48 GiB free VRAM → planner 13 resident / 35 streamed; streamed experts 39.38 GiB vs 23.47 GiB WSL RAM and 64 MiB memlock → stock pinned hybrid infeasible. New facts: 13/35 layered load works (76 s, 17.46 GiB allocated / 17.52 reserved, VmHWM 9.46 GiB, streamed layers stay meta) and a disk-backed mmap expert store passes tensor-level equality; single-audio end-to-end equivalence probe pending. [V15-Q3O-01..04]

## 10. The 11 historical issues (closed; details in BLOG_CLAIMS §3)

I01 mixed snapshots → single snapshot; I02 stale scoring status → 4/5 + Q3O present; I03 B4-Safe rows=1 → INT8 GEMV kRowsPerWarp=4, B4-Safe BF16-only; I04 WMMA → 16 `v_dot4_i32_i8`; I05 24GB → WDDM shared spill disclosed, no pure residency; I06 graph label → independent 19-request hook audit, PASS (hook-level), 43,701/43,701 AR replays; I07 fixed-request speedup → not transferable; F10 partial 1024 only (gate PENDING); I08 tolerance → gate FAIL, no lossless; I09 fallback → not native vLLM; I10 W7900D → separate machine, undefined for this claim; I11 author demo → official demo only, not our measurement.

## 11. What may enter a public claim — and what must be deleted

Use only **VERIFIED** or **VERIFIED_WITH_SCOPE** claims from `BLOG_CLAIMS.md` §1. The hard blocklist is `BLOG_CLAIMS.md` §2 (16 items). Critical sentences that must not appear: "INT8 is lossless / non-inferior"; "numeric gate passed"; "forced replay passed"; "native vLLM PER"; "all five WSB metrics / 1920 / 960 / Q3O mean"; "all 384 EOS/EOS"; "pure 24 GB residency"; "W7900D speed-up is whole-song speed-up"; "B4-Safe rows=1 active"; "AMD-endorsed / author-approved"; "the author demo is our measurement"; "the 31 PER differences were fixed".

## 12. F12 interim remote verification (PASS, interim)

Clean-clone remote verification is **PASS (interim)** at commit `072621e1bbd0e9052c74d68fc9cdf415906d9da2` (verified 2026-12-26T23:27:12Z; `REMOTE_VERIFICATION.json`): 401 manifest entries, 0 mismatch/missing/bad-path/extra, path depth OK, independent CPU recompute PASS_4_OF_5_NO_Q3O (n_errors 0, aggregates equal), denominator checks true, doc links 0 broken. This is an **interim snapshot**: the working tree contains later F05/VAE/F10 doc edits; the lead must re-commit, re-manifest and re-verify the final snapshot.

## 13. Reviewer route

1. `BLOG_CLAIMS.md` — statuses and hard blocklist. 2. `FINAL_ACCEPTANCE.json` — gate verdicts and three independent judgements. 3. `WSB_FULL_RESULTS.md` — all tables and diagnostics. 4. `NUMERICAL_QUALIFICATION.md`, `INT8_NUMERICS_RCA.md` — numeric gate. 5. `ASR_DIFFERENCE_RCA.md`, `PER_REPRODUCIBILITY.md` — evaluator question. 6. `Q3O_CAPACITY_RCA.md`, `VLLM_ROCM_BUILD.md` — blocked gates. 7. `AUTHOR_REVIEW.md` — contribution boundary, licences, open questions. 8. `EVIDENCE_INDEX.md`, `REPRODUCE.md` — evidence map and commands.

*Not an AMD endorsement; not an author-approved publication. Send corrections against claim IDs and evidence hashes.*
