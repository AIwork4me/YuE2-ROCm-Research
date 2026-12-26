# BLOG_CLAIMS — v1.5 public claim ledger (F11)

**Snapshot (UTC):** 2026-12-26T23:25Z (F02 addendum after the 23:00Z draft) (2026-12-27 07:00 CST; claim state is fixed by the file mtimes and the final manifest).
**Campaign:** `YUE2-INT8-1.5-RX7900XTX-FINAL-QUALIFICATION`
**Branch:** `validation/yue2-int8-v15-final-qualification`
**Anchors:** v1.4 `2e3b34817af7a717ad1c84b81440eb70cf425c8a` (PR #56); v1.3 `d09fc2a2fa4bee129b5c9b1243ccd59e6dd6204f` (PR #55). The v1.5 branch commit is set by the lead at publication; the last published v1.5 scaffold commit at drafting is `a60e2d233f239a6a568c12a30ee66bf6c7f296b0` (PR #57 draft).
**Evidence root:** `research/yue2-int8-blog/qualification-v1.1/execution-v1.5/rx7900xtx-final-qualification/` (E). Paths below are relative to E unless prefixed `D/` (v1.4 `execution-v1.4/rx7900xtx-wsl2-int8-only/`) or `H/` (v1.3 `execution-v1.3/rocm101-int8-only/`).

## 0. Status vocabulary and usage rule

| status | meaning | may enter a public technical claim? |
|---|---|---|
| **VERIFIED** | directly reproduced from raw rows / source / runtime by an independent recompute in this campaign, no unresolved scope caveat beyond the stated wording | yes — use the stated wording |
| **VERIFIED_WITH_SCOPE** | supported only inside the explicit scope stated in the claim; the qualifier must travel with the number | yes — only with the scope qualifier |
| **UNVERIFIED** | no adequate evidence yet; an in-flight probe is not a result | no |
| **FAILED** | tested against a frozen threshold or claim and missed | no affirmative claim; may be disclosed as a negative finding |
| **BLOCKED** | could not be completed within the frozen environment/limits | no affirmative claim; disclose as blocked |

Rules: a tolerance pass is not "lossless"; a runtime label is not a replay count; an inherited W7900D number is not a RX 7900 XTX measurement; an author demo is not this run's output; missing values are PENDING, never zero. This ledger is a self-audit of the v1.5 blog drafts (`BLOG_EN.md`, `BLOG_ZH.md`); every numeric sentence in those drafts carries one of the IDs below. It is **not** an AMD or YuE2-author endorsement and does not assert that this is an AMD-endorsed publication.

## 1. Claim ledger

### 1.1 Environment, provenance and scope

| ID | claim (public wording) | status | evidence → recompute |
|---|---|---|---|
| V15-ENV-01 | Test device: AMD Radeon RX 7900 XTX, gfx1100, 48 CU, 25,728,102,400 B (23.96 GiB) VRAM; Windows 11 + WSL2 Ubuntu 24.04; `/dev/dxg` only, no `/dev/kfd`. | VERIFIED | `evidence/v15_environment_verification.json`; `F01_ENVIRONMENT_HISTORY_AUDIT.md`; `D/RUNTIME_FINGERPRINT.json` → `D/scripts/verify_rocm101_runtime_v14.py` |
| V15-ENV-02 | Isolated runtime: ROCm 10.1.0 / HIP 7.16.26385 / torch 2.14.0+rocm10.1.0 / Triton 3.8.0+git669b31ac.rocm10.1.0 / Python 3.12.3; 8/8 runtime checks PASS, 0 old-environment libraries in `/proc/self/maps`. | VERIFIED | `evidence/v15_environment_verification.json` (8 checks) |
| V15-ENV-03 | v1.5 branch is an independent branch on anchor 2e3b348 (PR #56), with PR #55 d09fc2a as parent anchor; no newer valid remote work and no v1.3/v1.4 file was modified. | VERIFIED | `F01_ENVIRONMENT_HISTORY_AUDIT.md`; `PREREGISTRATION_V15.json`; `audit/PHASE0_SNAPSHOT.json` |
| V15-ENV-04 | v1.5 performed no new full-song generation: the 384-candidate ledger is the inherited v1.4 B0 ledger (same file SHA-256), re-audited and independently recomputed. | VERIFIED_WITH_SCOPE | `INDEPENDENT_RECOMPUTE.json`; `RESULT_APPLICABILITY.md`; `generation_runs_B.jsonl` sha256 `5d2bfb54…`; D same file |
| V15-ENV-05 | There is no same-machine BF16 arm (new BF16 jobs = 0); therefore no INT8-vs-BF16 speed-up, quality or non-inferiority claim is made. | VERIFIED_WITH_SCOPE | `PREREGISTRATION_V15.json::fairness_rules`; D `SCOPE.md` |

### 1.2 Generation, coverage and offline performance

| ID | claim (public wording) | status | evidence → recompute |
|---|---|---|---|
| V15-GEN-01 | 384/384 formal B candidates present: 192 prompts × 2 candidates (94 zh, 98 en), `status=success` on all 384, `attempts_used=1` on all 384. | VERIFIED | `generation_runs_B.jsonl`; `INDEPENDENT_RECOMPUTE.json::checks`; → `scripts/v15_independent_recompute.py` |
| V15-GEN-02 | Natural EOS: 376/384 ABC and 378/384 semantic sequences; 10 candidates hit at least one generation cap (8 ABC; 6 semantic; 4 both), retained unfiltered. The 10 are B_p090_c0, B_p110_c1, B_p112_c1, B_p113_c0, B_p113_c1, B_p118_c0, B_p139_c0, B_p164_c0, B_p164_c1, B_p171_c0; 3 of them are selected (B_p118_c0, B_p113_c0, B_p164_c1). **Do not write "all 384 ended EOS/EOS".** | VERIFIED (negative correction) | `generation_runs_B.jsonl::stop.{abc,semantic}.{eos,truncated,stop_reason}`; audit recount |
| V15-GEN-03 | Offline full-384 weighted RTF = 0.93815195 (sum client_wall 81364.538 s / sum audio 86728.528 s); mean 0.921264, P50 0.910882, P95 1.106166, min 0.726559, max 1.223540; RTF < 1: 308/384 (80.2%). | VERIFIED | `RTF_FULL_384.csv`; `PERFORMANCE_BREAKDOWN.md`; `analysis/f10/rtf_stats.json` → `scripts/v15_rtf_recompute.py` |
| V15-GEN-04 | Stage sums (all 384, device-reported seconds): ABC 11815.1 (14.5%), semantic 42853.4 (52.7%), NAR 23494.8 (28.9%), VAE decode 3068.0 (3.8%), VAE write 56.6; server inference 81356.3. VAE decode is 3.77% of the 81365 s client wall. | VERIFIED | `PERFORMANCE_BREAKDOWN.md`; `RTF_FULL_384.csv`; `generation_runs_B.jsonl::yue2_stage_seconds` |
| V15-GEN-05 | Development-campaign accounting: 384 successful requests cost 81364.5 s client wall (22.60 h); sum supervisor batch wall 101,760.4 s (28.27 h); supervisor window 157,255.0 s (43.68 h), 129,300.0 s (35.92 h) excluding one 7.24 h pause; 35 supervisor starts, 245 batch starts / 248 batch records, 17 blocked-slot events, 2 quarantined partial runs. | VERIFIED_WITH_SCOPE | `PERFORMANCE_BREAKDOWN.md` §3 (from D `RECOVERY_LOG.md`/state ledgers) |
| V15-GEN-06 | RTF is offline request-submitted → response-received throughput. It is **not** streaming, not time-to-first-audio, not a full-duplex or steady-state throughput claim. | VERIFIED_WITH_SCOPE | `PERFORMANCE_BREAKDOWN.md` §1; definition in `PREREGISTRATION_V15.json` |
| V15-GEN-07 | Memory accounting over the 384 ledger: `peak_memory_mb` (torch max reserved) has median 23,919, P95 25,686 and max 26,406 MiB; 157/384 exceed 24,576 MiB and 89/384 exceed 25,000 MiB. This is torch reserved, not Windows dedicated; WDDM shared memory is reported separately for the B_p187 pair in D `VRAM_24GB.md`. | VERIFIED | `generation_runs_B.jsonl::peak_memory_mb`; audit recount; D `VRAM_24GB.md` §4 |

### 1.3 WildSongBench 4-of-5 quality snapshot (Q3O missing)

| ID | claim (public wording) | status | evidence → recompute |
|---|---|---|---|
| V15-WSB-01 | ASR: 1536 real repeats (384 candidates × 4), 1 chunk per audio, all backend `transformers-rocm-fallback`; 4 repeats identical within every candidate; 1456 finish=stop, 80 finish=length (4096-token cap) on 20 candidates, 36 empty repeats on 9 candidates. | VERIFIED | `asr_repeats_B.jsonl`; `WSB_STATISTICS.json::diagnostics`; `ASR_TRUNCATION_ANALYSIS.csv`; → `v15_independent_recompute.py` |
| V15-WSB-02 | Coverage: 4 of 5 WildSongBench metrics complete — 1536/1920 candidate values; selected 192/192 prompts; 768/960 selected values; Q3O 0/384 PENDING. Gates `WSB_1920_PASS` = FAIL and `SELECTED_960_PASS` = FAIL. | VERIFIED (negative coverage state) | `WSB_STATISTICS.json::counts`; `Q3O_COVERAGE.json`; `INDEPENDENT_RECOMPUTE.json::verdict=PASS_4_OF_5_NO_Q3O` |
| V15-WSB-03 | All-384 (n=384): micro PER 37.616932%; mean SongBench 6.709830; mean MuQ-MuLan 0.501164; mean AllMusicCaps 0.405755; Q3O null/0; sum edits 116,696 / sum reference phonemes 310,222. | VERIFIED | `WSB_STATISTICS.json::aggregates.all_384`; `candidate_scores_B.csv`; `metric_results_B.jsonl`; → `v15_independent_recompute.py` |
| V15-WSB-04 | Selected-192 (n=192, four-metric selection): micro PER 17.406889%; mean SongBench 6.716364; mean MuQ-MuLan 0.504464; mean AllMusicCaps 0.410076; Q3O null/0; sum edits 27,000 / sum reference phonemes 155,111. | VERIFIED | `WSB_STATISTICS.json::aggregates.selected_192`; `selected_192_B.csv`; → `v15_independent_recompute.py` |
| V15-WSB-05 | Language strata — all-384: zh n=188 micro PER 22.4934%, SB 6.772019, MuLan 0.515401, AMC 0.396300; en n=196 PER 50.9373%, SB 6.650179, MuLan 0.487507, AMC 0.414823. Selected: zh n=94 PER 17.0707%, SB 6.765433, MuLan 0.518182, AMC 0.401280; en n=98 PER 17.7030%, SB 6.669298, MuLan 0.491305, AMC 0.418512. | VERIFIED | `WSB_STATISTICS.json::aggregates.*_zh / *_en` |
| V15-WSB-06 | Bootstrap 20,000 resamples, prompt unit, language-stratified, seed 74074, two-sided 95% percentile CI (CI table in `WSB_BOOTSTRAP_CI.csv` and §4 of `WSB_FULL_RESULTS.md`). All-384: PER [23.6661, 56.1848], SB [6.663082, 6.753326], MuLan [0.487813, 0.514299], AMC [0.385694, 0.426166]. Selected-192: PER [15.071965, 20.030327], SB [6.665590, 6.764781], MuLan [0.489988, 0.518847], AMC [0.388918, 0.431169]. | VERIFIED | `WSB_BOOTSTRAP_CI.csv`; `bootstrap_rows.json`; → `v15_independent_recompute.py` |
| V15-WSB-07 | Selection rule: per candidate min(PER, edits, |hyp−ref|, repeat_index); per prompt min(PER, edits, |hyp−ref|, candidate_index); the winner carries all five metrics. Because Q3O is missing, the reported selected-192 set is a four-metric selection only and must be labelled so. | VERIFIED_WITH_SCOPE | `PREREGISTRATION_V15.json::statistics`; `selected_192_B.csv`; `INDEPENDENT_RECOMPUTE.json` |
| V15-WSB-08 | Winner changes vs the v1.3 W7900D ledger: 56 of 192 prompts change winner; 2 of the 57 both-candidate-audio-identical prompts flip (v1.4 D winner → v1.3 H winner: p075 c1→c0; p114 c0→c1), attributable to the PER difference in one changed candidate. These are not audio differences. | VERIFIED | `winner_changes.csv`; `analysis/f06/winner_flips.csv`; `ASR_DIFFERENCE_RCA.md` §4 |
| V15-WSB-09 | Retained anomalies (v1.4 D, all-384): 20 candidates have 4/4 ASR repeats truncated at 4096 (80 repeats); 9 candidates have empty transcripts (36 repeats); 5 candidates have PER > 100% (max B_p088_c1 2838.1%); 5 selected candidates are 4/4-truncated (B_p012_c0, B_p090_c1, B_p103_c1, B_p105_c1, B_p173_c0); per_top10/bottom10 in `WSB_STATISTICS.json::diagnostics`. | VERIFIED | `WSB_STATISTICS.json::diagnostics`; `ASR_TRUNCATION_ANALYSIS.csv` |
| V15-WSB-10 | The all-384 micro PER is inflated by retained ASR truncation loops and is not a quality estimate; selected-192 aggregates are descriptive (n=192, one campaign, 192 prompts, four metrics) and must not be extrapolated or presented as a BF16 comparison. | VERIFIED_WITH_SCOPE | `WSB_STATISTICS.json`; `ASR_DIFFERENCE_RCA.md` §5; `LIMITATIONS.md` |

### 1.4 ASR cross-platform difference and reproducibility (F06)

| ID | claim (public wording) | status | evidence → recompute |
|---|---|---|---|
| V15-ASR-01 | For 223/384 slots the FLAC, PCM24 and prepared-MP3 hashes are all identical between v1.3 H and v1.4 D; 31 of those have different PER; 12 differ by >1 pp; 5 by >5 pp; max +72.3935 pp at B_p085_c1 (D 100.00% vs H 27.606%). 57 prompts have both candidates audio-identical; 2 winner flips. | VERIFIED | `ASR_CROSS_PLATFORM_AUDIT.csv`; `ASR_DIFFERENCE_RCA.md` §2–4; → `analysis/f06/f06_build_tables.py` |
| V15-ASR-02 | Attribution: the only scoring-relevant change is evaluator patch 0011, which sets the inner ASR batch to 1 (v1.3 used the config value 8; inferred from the pre-0011 code path, H did not record the field), amplified by near-tie sensitivity of greedy Qwen3-ASR decoding. It is not an audio, scoring-formula, truncation, model or selection-rule difference. | VERIFIED_WITH_SCOPE | `ASR_DIFFERENCE_RCA.md` §6–8; `PER_REPRODUCIBILITY.md` |
| V15-ASR-03 | With the full v1.4 worker environment (OMP_NUM_THREADS=8, FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE, wsb_eval cache/HF paths), inner batch 1 reproduces the v1.4 PER exactly: D1 (p065_c1 alone) and D2 (its original 8-candidate batch) match 8/8 slots incl. transcript text. A probe missing those env settings (E1) gave deterministic but different values (7/8 differ from v1.4). | VERIFIED | `PER_REPRODUCIBILITY.md` §3–4; `analysis/f06/reproducibility_agreement.csv`; `analysis/f06/experiments/*.json` |
| V15-ASR-04 | Env-variable isolation (OMP only vs FLASH only) and a direct batch8 replay from the H side are **not completed**; H's exact batch8 behaviour is inferred from the pre-0011 code state, not observed. | UNVERIFIED | `PER_REPRODUCIBILITY.md` §7–8; `ASR_DIFFERENCE_RCA.md` §7–8 |
| V15-ASR-05 | Remediation: **not done**. The H and D PER ledgers remain two different evaluator configurations and must not be mixed; a single-config 384×4 PER rerun would cost ≈5.72 h (58 deduplicated PER batches, 20,577 s) plus re-selection. | FAILED (not remediated) | `ASR_DIFFERENCE_RCA.md` §9; `PER_REPRODUCIBILITY.md` §7 |

### 1.5 INT8 numerics, hardware and applicability (F04)

| ID | claim (public wording) | status | evidence → recompute |
|---|---|---|---|
| V15-NUM-01 | The inherited v1.4 original-reference activation check FAILS the frozen threshold: dequant relative L2 max **0.00151846** > 1e-4; scale rel diff 1.0587e-7 PASS, quant-code agreement 0.99989164 PASS, max code diff 1 PASS; GEMV same-quantized-input exact 1.0 PASS. The FAIL is retained, not overwritten. | FAILED | `NUMERICAL_QUALIFICATION.md` §1–2; `INT8_NUMERICS_BEFORE_AFTER.json`; `INT8_LAYER_ERROR.csv` |
| V15-NUM-02 | Root cause of the 668/6,164,480 mismatches: 651 are from the old reference computing scale as `amax * float32(1/127)` (reciprocal multiply) instead of correctly rounded `amax/127`; 17 are bf16-matmul vs fp64-butterfly rotation rounding. With a corrected exact reference (fp64 rotation → one bf16 round → amax → correctly rounded fp32 scale → RNE → clamp; reference path only, frozen in `analysis/f04/REFERENCE_CORRECTION_PREREG.md`), the unchanged B0 kernel gives 0/6,164,480 code mismatch and dequant relative L2 0.0; all six `kernel_tolerance` activation-level items PASS. | VERIFIED_WITH_SCOPE | `INT8_NUMERICS_RCA.md`; `INT8_NUMERICS_BEFORE_AFTER.json`; `INT8_FIRST_DIVERGENCE.json`; → analysis/f04 verify scripts |
| V15-NUM-03 | Extended verification: 4 additional requests (zh/en × short/long) give 1 corrected-reference mismatch in 24,657,920 codes (B_p031_c0); combined with the 2310-call capture: 1/30,822,400 (0.9999999676). This extended run is partial: the 1-mismatch detail and the edge/random boundary probe set were not completed. | VERIFIED_WITH_SCOPE (partial) | `NUMERICAL_QUALIFICATION.md` §4; `analysis/f04/extended_verify_partial_from_log.json` |
| V15-NUM-04 | Forced replay R (corrected reference) vs B0 on B_p187_c0 over 9435 steps **FAILS** both frozen thresholds: top-1 agreement 0.961738 < 0.99; relative L2 max 0.059733 > 0.01 (median 0.006754); first top-1 divergence at step 210 (abc), first nonzero logit diff at step 27. Per phase top-1: abc 0.99548, transition 1.0, semantic 0.94999. Old-R vs B: top-1 0.961314, relL2 max 0.125342. | FAILED | `FORCED_REPLAY_R_B.json`; `NUMERICAL_QUALIFICATION.md` §5 |
| V15-NUM-05 | Same-quantized-input GEMV: 165/165 modules, 16 rows each, bit-exact agreement 1.0, max abs diff 0, rel L2 0. This is a kernel-arithmetic check only, not a quality or losslessness result. | VERIFIED_WITH_SCOPE | `NUMERICAL_QUALIFICATION.md` §2; `INT8_NUMERICS_BEFORE_AFTER.json` |
| V15-NUM-06 | gfx1100 device code of the unchanged extension contains 16 `v_dot4_i32_i8` instructions and both kernels; extension 12c4e7fc6b19df56; `.so` 37dacb4b…, device code 62b4d39c…, object 7289797e…. There is no WMMA evidence claim. | VERIFIED | `INT8_ISA_VERIFICATION.json`; `INT8_NUMERICS_RCA.md` §3 |
| V15-NUM-07 | B1 fp64-butterfly candidate was attempted but never acquired the GPU lock; no B1 number exists, the production kernel was NOT changed (B0 sha256 07270eb5…), and no B1 claim is made. | BLOCKED | `NUMERICAL_QUALIFICATION.md` §6; `RESULT_APPLICABILITY.md` §4 |
| V15-NUM-08 | The overall F04 numeric gate is **FAIL** under the original thresholds; `INT8_NUMERICS_PASS`=FAIL and `FORCED_REPLAY_PASS`=FAIL. A tolerance pass is not "lossless" and no non-inferiority claim follows from these numbers. | FAILED | `NUMERICAL_QUALIFICATION.md`; `FINAL_ACCEPTANCE.json` |
| V15-NUM-09 | The 384 v1.4 B0 generations/scoring remain the B0 ledger because the production B0 kernel binary is byte-identical (kernel sha, extension version, .so, device code, ISA identical; only the reference path of `int8_h128.py` changed). No B1 was adopted. | VERIFIED_WITH_SCOPE | `RESULT_APPLICABILITY.md`; `INT8_ISA_VERIFICATION.json::f04_context` |

### 1.6 HIP Graph, DeepSelect, VAE, R/B ablation — F02 PASS at 23:25Z; F03/F10 still in flight

| ID | claim (public wording) | status | evidence → recompute |
|---|---|---|---|
| V15-GRAPH-01 | F02 HIP-graph replay audit **PASS**: in the real worker (hook digest c090b684…, 15/15 required sites, pid 567494 == worker identity pid) over 19 instrumented requests (warmup, fixed short, zh full, en full, long song, 4 shape switches, 8 consecutive, 2 trace probes): AR main-graph replays **43,701 observed == 43,701 expected** (9,814 abc + 53 transition + 33,834 semantic), NAR velocity replays **1,216/1,216** (64 per request = 2×32 ODE steps), 19/19 requests reconciled, 8 AR captures 8/8 ok, 0 eager fallback, 0 capture failures. Outputs unchanged vs uninstrumented (token arrays, latent, audio sample data bit-identical for short and zh_full; wall +1.7% / +0.35%). Limits: source-level in-worker audit hook (not an external hardware counter); no kernel-level topk count. | VERIFIED | `HIP_GRAPH_VERIFICATION.json`; `HIP_GRAPH_VERIFICATION.md`; `GRAPH_REQUEST_RECONCILIATION.csv`; `GRAPH_REPLAY_EVENTS.jsonl`; → `analysis/f02/f02_analyze.py` |
| V15-GRAPH-02 | Runtime response fields `execution=cuda_graph`, `sampler=deepselect_step_graph`, `attention=flash` are branch labels emitted by the code path; they are not by themselves a replay count or a sampler-kernel proof. Any v1.5 graph claim requires the independent hook evidence. | VERIFIED_WITH_SCOPE | D `ACCELERATION_AUDIT.md` §5; `B4_SAFE_REVIEW.md` §3; v1.5 F02 hook digest `c090b684…` (smoke) |
| V15-GRAPH-03 | Superseded smoke (kept as history): before the full matrix, the F02 smoke gave 1154 observed==expected AR replays (127 abc + 3 transition + 1024 semantic) and NAR 64/64. Now subsumed by V15-GRAPH-01. | VERIFIED_WITH_SCOPE (smoke) | `analysis/f02/raw/smoke_graph_replay_events.jsonl`; `analysis/f02/logs/f02_smoke.log` |
| V15-DS-01 | **DEEPSELECT_PASS (hook-level) = PASS**: the DeepSelect-compatible step-graph branch is entered 19/19 (`ar_path=step_graph`; 0 eager fallback); **51/51 topk calls accounted** = 19 eager first sample + 24 capture warmup + 8 capture body (`topk_calls = 1 + 4×captures`, 19/19), all on `fused_small_k` (rows=1, width=184832, k=100, k_pad=512), 0 fallback-path calls. Evidence is the topk audit hook in the real sampler path + capture-body accounting, **not a kernel trace**: torch.profiler recorded CPU ops only (0 kernel events) on this ROCm build and rocprof was not collected. NOT NVIDIA DeepSelect (ROCm routes that name to the flash-float AMDGPU adapter). | VERIFIED_WITH_SCOPE | `DEEPSELECT_VERIFICATION.md`; `HIP_GRAPH_VERIFICATION.json::topk_deepselect`; `GRAPH_REQUEST_RECONCILIATION.csv` |
| V15-VAE-01 | F03 VAE V0/V1 numerics, boundary tests and timing matrix: not complete at snapshot (only smoke: V1 boundary1024 first call 4.136 s, steady 0.412 s, write 0.063 s; torch peak reserved 9.026 GB). No v1.5 VAE PASS or speed-up claim is made. | PENDING (UNVERIFIED) | `analysis/f03/runs/smoke_v1_boundary1024/worker_result.json`; `analysis/f03/logs/smoke_v1.log` |
| V15-PERF-01 | F10 R/B fused-quantization ablation: not complete at snapshot (queued after F02). No v1.5 R/B speed-up or attribution claim is made. | PENDING (UNVERIFIED) | `analysis/f10/ABLATION_PREREGISTRATION.json`; `logs/f10/*` |
| V15-PERF-02 | Historical W7900D numbers (1.2326× fixed short, 1.1217× natural; B4-Safe 1.15× etc.) are NOT v1.5 RX 7900 XTX measurements and do not support a v1.5 speed-up claim. | VERIFIED_WITH_SCOPE (exclusion) | D `SCOPE.md`; `B4_SAFE_REVIEW.md`; `PERFORMANCE_BREAKDOWN.md` §4 |

### 1.7 Native ROCm vLLM PER (F05)

| ID | claim (public wording) | status | evidence → recompute |
|---|---|---|---|
| V15-VLLM-01 | Native ROCm vLLM 0.36.0+rocm101 was built in an isolated Python 3.14 env (254 packages) on the RX 7900 XTX; `Qwen3ASRForConditionalGeneration` loaded from the frozen Qwen3-ASR-1.7B snapshot in 83.17 s. On the first real audio, the vLLM module path fails in the audio encoder at `F.conv2d` (`qwen3_omni_moe_thinker.py:569`) with `hipErrorInvalidValue`; 20/20 probe attempts failed (EngineDeadError). Import/load is not inference. | VERIFIED (state of F05 evidence) | `VLLM_ROCM_BUILD.md`; `VLLM_RUNTIME_VERIFICATION.json`; `analysis/f05/probe_run.log` §164–184; `analysis/f05/probe_raw.jsonl` |
| V15-VLLM-02 | vLLM 0.19.1 has no ROCm 10.1 / Python 3.12 wheel (only rocm721/Py3.12, torch 2.10); on ROCm 10.1 the installable wheel is 0.36.0+rocm101 under a separate protocol addendum. This is a version deviation, never called 0.19.1. | VERIFIED_WITH_SCOPE | `VLLM_ROCM_BUILD.md` §2; `analysis/f05/NATIVE_VLLM_PREREG.md` |
| V15-VLLM-03 | Native ROCm vLLM PER: 0/1536 repeats; `NATIVE_PER_PASS`=BLOCKED. Every ASR repeat behind the four-metric tables is `transformers-rocm-fallback`, not native vLLM. | BLOCKED | `VLLM_RUNTIME_VERIFICATION.json::probe_status`; `asr_repeats_B.jsonl::asr_backend` |

### 1.8 Q3O (F07)

| ID | claim (public wording) | status | evidence → recompute |
|---|---|---|---|
| V15-Q3O-01 | Q3O 0/384; Q3O is PENDING (not zero-filled); `Q3O_FULL_PASS`=BLOCKED. | BLOCKED | `Q3O_COVERAGE.json`; `Q3O_RESULTS_B.jsonl` (0 bytes); `WSB_STATISTICS.json::counts` |
| V15-Q3O-02 | 24 GB capacity arithmetic: frozen planner chooses 13 resident / 35 streamed expert layers at 23.48 GiB free VRAM; the 35 streamed layers need 39.38 GiB host expert weights vs 23.47 GiB WSL RAM and 64 MiB memlock. Stock hybrid pinned store is NOT feasible. | VERIFIED | `Q3O_CAPACITY_RCA.md` §2–5; `analysis/q3o/q3o_bandwidth_probe.json` |
| V15-Q3O-03 | A 13/35 layered load succeeds on 24 GB (76 s load, 17.46 GiB allocated / 17.52 reserved, VmHWM 9.46 GiB, streamed layers left on meta); the disk-backed mmap expert store passes tensor-level equality. | VERIFIED | `Q3O_PLACEMENT_VERIFICATION.json::load_test`; `disk_store_selftest` |
| V15-Q3O-04 | End-to-end single-audio disk-hybrid equivalence probe (B_p020_c1) and full-384 Q3O remain unverified. | UNVERIFIED | `Q3O_PLACEMENT_VERIFICATION.json::single_audio_probe` |

### 1.9 Attribution and licences

| ID | claim (public wording) | status | evidence → recompute |
|---|---|---|---|
| V15-CREDIT-01 | Contribution boundary and source pins: YuE2-3B base (m-a-p/YuE2-3B, rev 8f24312f…), legacy VAE (m-a-p/YuE2-Vae-legacy, rev b54118f0…), INT8 H128 delta (yiakwy-xpu-team/YuE2-3B-INT8-H128, rev 039ec60a…), SGLang fork (yiakwy-xpu-ml-framework-team/AMD-sglang-benchmark-fork @5a105f03…), Flash Float @ce4bdb51…; qualification patches 0001/0002/0003 are from this qualification line. | VERIFIED_WITH_SCOPE | `AUTHOR_REVIEW.md` §2; `D/RUNTIME_FINGERPRINT.json::pins`; `D/patches/*` |
| V15-LIC-01 | Weight licences: YuE2-3B, YuE2-Vae-legacy and the INT8 H128 delta are CC BY-NC 4.0 according to the local model cards; the delta is a derivative of m-a-p/YuE2-3B and inherits the same non-commercial weight licence. SGLang code is Apache-2.0; this repository's own licence is MIT. No commercial-use right is implied. | VERIFIED_WITH_SCOPE | local model cards (`models/YuE2-3B/README.md`, `models/YuE2-3B-int8-h128/README.md`, `.../LICENSE`, `models/YuE2-Vae-legacy/README.md`); `AUTHOR_REVIEW.md` §3 |
| V15-DEMO-01 | The linked listening demo is the **YuE2 authors' official demo** (https://yiakwy-xpu-ml-framework-team.github.io/AMD-sglang-yue2/), **not** an audio measurement or output from this RX 7900 XTX campaign. It must be labelled as such wherever linked. | VERIFIED_WITH_SCOPE | `MISSION.md` §0; v1.4 `README.md`; `AUTHOR_REVIEW.md` §4 |
| V15-ENDORSE-01 | This is a review draft; nothing here is an AMD-endorsed publication or an author-approved post, and no upstream merge or PR approval exists. | VERIFIED_WITH_SCOPE | `MISSION.md` §0/§12; `F01_ENVIRONMENT_HISTORY_AUDIT.md` (PR #55/#56 open, 0 comments) |

## 2. Claims that MUST NOT be used (hard blocklist)

Delete or rewrite any sentence that asserts one of these:

1. "INT8 H128 is lossless / numerically identical / no quality loss / non-inferior to BF16"; "all numeric thresholds pass" or "NUMERICS PASS". → `INT8_NUMERICS_PASS` = FAIL (V15-NUM-01/04/08).
2. "The forced-replay R/B check passed". → FAIL: top-1 0.96174, rel L2 0.05973 (V15-NUM-04).
3. "Native ROCm vLLM PER completed/passed", "ASR ran on native vLLM", "official native evaluator aligned". → 0/1536 native repeats; all repeats are `transformers-rocm-fallback` (V15-VLLM-01/03).
4. "All five WildSongBench metrics complete", "1920/1920", "Q3O 384/384", any Q3O mean or five-metric selection. → 1536/1920, 0/384, 768/960; gates FAIL/BLOCKED (V15-WSB-02, V15-Q3O-01).
5. "All 384 candidates ended with natural EOS/EOS". → 376/384 ABC EOS, 378/384 semantic EOS; 10 candidates hit at least one cap (V15-GEN-02).
6. "Pure 24 GB VRAM residency", "24 GB is enough for every song", "no shared memory used", or treating WDDM shared memory as dedicated VRAM. → v1.4 Windows counters show shared spill for the B_p187 pair (c1 25,790 MiB torch reserved, 5.88 GiB Windows shared, 28.66 GiB committed); 157/384 candidates have `peak_memory_mb` > 24,576 MiB. (See §3 I05.)
7. "W7900D / v1.3 results are RX 7900 XTX results" or mixing H/D denominators. → W7900D is a different machine; only calibration context.
8. "W7900D fixed-request speed-ups (1.2326× / 1.1217×) are whole-song speed-ups", "INT8 is X× faster than BF16" or "INT8 gives a quality-neutral speed-up". → no same-machine BF16 arm; no F10 result yet (V15-ENV-05, V15-PERF-02).
9. "HIP Graph is verified because the response label says cuda_graph / deepselect_step_graph". → labels are code-path assignments, not counters (V15-GRAPH-02); the F02 gate rests on the independent 19-request hook audit (V15-GRAPH-01). The label alone is not evidence.
10. "INT8 GEMV is B4-Safe rows=1" or "B4-Safe rows=1 was active in H/v1.4". → INT8 GEMV is `kRowsPerWarp=4`; B4-Safe rows=1 is a BF16-only kernel from a different runtime (see §3 I03).
11. "The INT8 dot4 instructions are WMMA" or citing WMMA as evidence. → the evidence is 16 `v_dot4_i32_i8` in the gfx1100 device code (V15-NUM-06).
12. "This is an AMD-endorsed / AMD-verified / author-approved post", "upstream merged", "AMD certification". → review draft only (V15-ENDORSE-01).
13. "The listening demo is our RX 7900 XTX result" or "the demo audio was generated on this RX 7900 XTX". → it is the authors' official demo (V15-DEMO-01).
14. "The 31 cross-platform PER differences were fixed / a consistent 384×4 PER rerun was completed / the two ledgers are comparable". → not remediated; the two ledgers remain different evaluator configurations and must not be mixed (V15-ASR-05).
15. "WSB is a BF16-vs-INT8 quality comparison" or any claim of human-listening preference. → no BF16 arm, no new listening study in v1.5.
16. Pending F03/F10 outcomes presented as passed: "VAE numerics passed", "R/B fused quantization is X× faster" until the corresponding evidence is present in `FINAL_ACCEPTANCE.json`. (F02 HIP graph / DeepSelect is PASS at 23:25Z, hook-level; its limitations still apply.)

## 3. MISSION §11 — the 11 historical issues, closed one by one

| # | issue in v1.3/v1.4 text | v1.5 disposition | evidence |
|---|---|---|---|
| I01 | Mixed 4/384, 6/384, 8/384, 384/384 snapshots inside one document | **Closed.** The v1.5 docs use one snapshot only: 384 candidates, 1536 ASR repeats, 1536/1920 metric values, 192 selected, 768/960 selected values, 0 Q3O. The stale 4/6/8 candidate snapshot blocks in the v1.4 body are superseded and are not reused. | this ledger; `WSB_STATISTICS.json`; `WSB_FULL_RESULTS.md` §0 |
| I02 | Outdated "scoring missing" status | **Closed.** Current status stated in every v1.5 doc: 4/5 metrics complete, Q3O missing, Q3O_FULL_PASS=BLOCKED, WSB_1920_PASS=FAIL, SELECTED_960_PASS=FAIL. | `WSB_STATISTICS.json`; `Q3O_COVERAGE.json`; `FINAL_ACCEPTANCE.json` |
| I03 | PR #55 vs PR #56 "B4-Safe Rows=1" contradiction | **Closed by correction.** B4-Safe is a BF16-only rows=1/fused-projection experiment from a different runtime (PR #54). The locked INT8 kernel `block_int8_gemv.cu` has `kRowsPerWarp = 4`; the locked BF16 `gemv.cu` also has 4; no rows1 symbol/env exists in the locked tree. No rows=1 claim is made. | `B4_SAFE_REVIEW.md` §0–3; D `SCOPE.md` |
| I04 | INT8 DOT4 vs WMMA misattribution | **Closed.** Evidence is 16 static `v_dot4_i32_i8` instructions in the gfx1100 device code; no WMMA is claimed or counted. Dynamic per-step call counts are not claimed from static ISA. | `INT8_ISA_VERIFICATION.json`; `INT8_NUMERICS_RCA.md` §3 |
| I05 | 24 GB vs WDDM shared memory | **Closed by explicit boundary.** 24 GB card, but v1.4 Windows counters show WDDM shared spill for the long B_p187 pair (c1 torch reserved 25,790 MiB, Windows shared 5.88 GiB, committed 28.66 GiB); 157/384 candidates have `peak_memory_mb`>24,576 MiB; `peak_memory_mb` is torch reserved, never added to dedicated VRAM. The v1.4 24 GB pool-control patch is described without a pure-residency claim. | D `VRAM_24GB.md` §4; `generation_runs_B.jsonl::peak_memory_mb`; `Q3O_CAPACITY_RCA.md` |
| I06 | HIP Graph runtime config vs actual replay | **Closed by independent hook audit (PASS, hook-level).** F02 installed env-gated hooks in the real worker (digest c090b684…; 15/15 sites; fail-loud tests) and reconciled 19/19 requests: 43,701/43,701 AR replays, 1,216/1,216 NAR, 51/51 topk calls (DEEPSELECT_PASS hook-level); 0 eager fallbacks; outputs unchanged vs uninstrumented. Limits: source-level hook, no kernel-level topk count. | V15-GRAPH-01, V15-DS-01; `HIP_GRAPH_VERIFICATION.*`; `DEEPSELECT_VERIFICATION.md` |
| I07 | Fixed-request speed-up presented as whole-song speed-up | **Closed.** W7900D fixed-request numbers (1.2326× / 1.1217×) are historical context only and never a v1.5 claim. The v1.5 F10 R/B ablation (1024/2048/full-song) was pending at snapshot; no speed-up claim is made. Whole-384 RTF is reported as offline RTF 0.93815, not a speed-up. | D `SCOPE.md`; `PERFORMANCE_BREAKDOWN.md`; `analysis/f10/ABLATION_PREREGISTRATION.json` |
| I08 | Numeric tolerance pass vs lossless / non-inferior | **Closed.** Original numeric gate is FAIL; corrected-reference activation-level PASS is scoped to six kernel-tolerance items only; no lossless, non-inferiority or quality claim. | V15-NUM-01/04/08 |
| I09 | Alternate evaluator vs official native evaluator | **Closed by disclosure.** All ASR repeats are `transformers-rocm-fallback`; native ROCm vLLM PER is NOT achieved (vLLM 0.36 load then audio-encoder failure; 0.19.1 unavailable for ROCm 10.1). No equivalence claim. | V15-VLLM-01/02/03 |
| I10 | W7900D vs RX 7900 XTX | **Closed.** All headline numbers are RX 7900 XTX 24 GB / WSL2. The H (W7900D) ledger appears only in the cross-platform ASR audit and winner-change comparison, clearly labelled; never as this machine's measurement. | `F01_ENVIRONMENT_HISTORY_AUDIT.md`; `PERFORMANCE_BREAKDOWN.md`; `ASR_DIFFERENCE_RCA.md` |
| I11 | Author demo vs this run | **Closed.** The linked demo is the authors' official demo and is labelled as such; it is not an RX 7900 XTX measurement or this campaign's audio. | V15-DEMO-01 |

## 4. Failed / blocked gates — what may still be written, what must be deleted or scoped

**F02 update (23:25Z):** HIP_GRAPH_PASS = PASS and DEEPSELECT_PASS (hook-level) = PASS after the 19-request instrumented matrix. F02 is no longer in the failed/pending list. See V15-GRAPH-01 / V15-DS-01 and `FINAL_ACCEPTANCE.json`.

| gate | status | usable claims after the failure | delete / scope |
|---|---|---|---|
| INT8_NUMERICS_PASS | FAIL | the inherited FAIL number (0.00151846 > 1e-4); the RCA (651 scale-reciprocal + 17 rotation); corrected-reference 0/6,164,480 activation-level pass; 1/30,822,400 extended; same-quant GEMV exact | delete "lossless", "numeric gate passed", "non-inferior", "all thresholds pass"; scope corrected-reference pass to six kernel_tolerance items, reference path only |
| FORCED_REPLAY_PASS | FAIL | top-1 0.961738, relL2 max 0.059733, first divergence step 210; old-R failure numbers | delete any "R/B equivalent/passed" wording |
| NATIVE_PER_PASS | BLOCKED | vLLM 0.36 build + model load + first-audio failure; 0.19.1 unavailable; ASR is fallback | delete "native vLLM PER", "official native evaluator", any equivalence claim |
| Q3O_FULL_PASS | BLOCKED | 0/384; capacity arithmetic; 13/35 load test; disk-store equality | delete five-metric WSB conclusions, any Q3O mean, "1920/1920", "960/960" |
| WSB_1920_PASS | FAIL | 4-metric tables for 384 and selected 192 (with n and four-metric caveat); CI table; diagnostics | scope every quality number to "four of five metrics; n=384 / n=192; descriptive" |
| SELECTED_960_PASS | FAIL | selected-192 four-metric aggregates, explicitly a four-metric selection | delete "full five-metric selection", "960/960" |
| ASR_REPRODUCIBILITY_RESOLVED | PASS_WITH_SCOPE | attribution (patch 0011 batch 8→1 + near-tie), D1/D2 exact reproduction with the full v1.4 env, E1 env sensitivity | delete "remediated", "consistent PER rerun", "ledgers comparable"; disclose pending env isolation / batch8 replay |
| VAE_* / PERFORMANCE_ATTRIBUTION_COMPLETE | PENDING at snapshot | only the smoke/partial facts labelled as such | delete "VAE qualified", "R/B speed-up" until the gate files exist and are PASS |
| GITHUB_PUBLISHED / REMOTE_VERIFIED | PENDING at snapshot (lead) | — | do not say "published / remote verified" until lead completes F12 |

## 5. Wording checklist for the two blog files

- Every numeric sentence in `BLOG_EN.md` / `BLOG_ZH.md` references a claim ID from §1; if a sentence has a number and no ID, it is a documentation bug.
- The failure disclosures are part of the engineering story, not hidden: numeric gate FAIL, forced replay FAIL, native vLLM not achieved, Q3O missing, 24 GB tail shared spill, ASR evaluator config difference.
- "Near-real-time" in the title is used in the sense of offline weighted RTF 0.93815195 (1.066× realtime) for full-song generation; the article explicitly says this is not streaming, not TTFA, and not full-duplex.
- No sentence may claim AMD or YuE2-author endorsement; the draft is a joint-review candidate, not a publication.

*End of ledger. This file is itself part of the F11 deliverable; its hash is recorded in the publication manifest.*
