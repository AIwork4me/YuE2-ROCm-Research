# V16_F05_ASR_REPORT — ASR inner-batch 1/2/4/8 and environment isolation (v1.6, F05)

Campaign: **YUE2-INT8-1.6-RX7900XTX-BLOG-FINAL** — branch `validation/yue2-int8-v16-blog-final`
Workstream: **F05** (owner `f05-asr`) — RX 7900 XTX (gfx1100), ROCm 10.1.0, torch 2.14.0+rocm10.1.0, transformers 4.57.6.
Preregistration: `analysis/f05_v16/PREREGISTRATION_V16_F05.json`, frozen **2026-12-27T04:05:34Z**, sha256 `a47baa46f833a74cfff7fc8cd0b8504b1f431f72a9adbfed579d85a3bd70c9d3` (before any new v1.6 F05 outcome).
All GPU work ran through `state-v16/bin/v16q` (F05 stage jobs + stageV + stageA; job IDs below; logs in `state-v16/queue/logs/`).

---

## 0. Bottom line

| question | answer | evidence |
|---|---|---|
| Reproduce v1.5 D1, D2, E1? | **YES** — D1 1/1 exact, D2 8/8 exact (incl. transcript sha256), E1 8/8 = E1 trial1 exact | §2 |
| Which environment variable explains E1 (59.0211%) → D1 (51.2476%)? | **`OMP_NUM_THREADS`**. Probe env + `OMP_NUM_THREADS=8` only = D1 **exact** (torch threads 12→8). `FLASH_ATTENTION_TRITON_AMD_ENABLE`, HF/TRITON/INDUCTOR/MIOPEN/cache paths, remaining worker vars, and torch deterministic all have **zero** effect. | §3 |
| Minimal condition / independent validation | `probe_e1_env + OMP_NUM_THREADS=8` alone (single variable); holdout8 (pre-registered, independent of screen) **8/8 D exact** | §4, §6 |
| Do WSB_ROCM_ASR_BATCH=1/2/4/8 actually run? | **All four run** in the full v1.4 worker env, no OOM. inner 2/4/8 change 7/8 focus8 slots vs inner 1. Batch 8 is feasible (232 s for focus8, ~50 s per 8-row generate call). | §5 |
| Does inner batch 8 reproduce historical W7900D (H)? | **NO.** H_metric_exact 0/8 on focus8 and 0/8 on p065_orig8. Only p065_c1 matches H on per+edits (42.8023%, 446 edits) but hyp=986 vs H 999. B8 yields a third outcome, not H. | §5 |
| Outer `score_batch` size vs inner ASR batch | outer size is not active by itself: OUTER1_INNER8 == B1 exactly (8/8); OUTER4_INNER8 == B4 exactly. Inner batch (and hence its membership/padding) is the active knob. | §5 |
| Shown mechanism (single machine) | `OMP_NUM_THREADS` changes the torch-CPU log-mel **feature** (float32 ~1e-7; 26 of 4,236,672 bf16 feature elements differ) while prompt tokens/masks/decoded waveform stay identical; first token divergence at generated index 101 (margin 0.0 vs 0.25 logit); CPU-only feature extraction reproduces both recorded feature hashes. | §4 |
| Historical cross-platform cause | **UNPROVEN.** We can only compare with the stored H ledger; W7900D host and H's evaluator env/state are absent. Our batch-8 replay falsifies a simple "batch 8 alone reproduces H" claim; OMP is a proven single-machine cause of a D↔E1-type shift but whether H ran with different OMP is unknown. | §4, §8 |

**Exploratory inner-8 on the formal anomaly set (§7.3, EXPLORATORY_DEVIATION):** after the pre-registered-order A_I8_full was stopped as infeasible (timeout budget; NOT_COMPLETED), a lead-approved length-ordered robust variant ran (50 slots; 4096-cap slots split into two 4-row groups; empty_cache between transcribes). It changed 23/31 anomaly slots vs D and reproduced H exactly (per+edits+hyp) on only 4/31 (per equal 5/31; 15/31 toward H). Same conclusion: inner batch 8 does not reproduce H.
---

## 1. Preregistration, inputs, design

- Prereg: `F/analysis/f05_v16/PREREGISTRATION_V16_F05.json` (sha above), sha manifest `PREREGISTRATION_V16_F05.sha256.json`.
- Read-only inputs: E `ASR_CROSS_PLATFORM_AUDIT.csv` (384 slots, 56 cols), E `ASR_DIFFERENCE_RCA.md`, E `PER_REPRODUCIBILITY.md`, E `analysis/f06/experiments/{e1_v14_repro_batch1_trial1,diag_d1_p065_c1_alone_fullenv,diag_d2_p065_v14_orig_batch_fullenv}.json`, F `PREREGISTRATION_V16.json`, F `ENVIRONMENT_LOCK.json`; hashes in prereg `read_only_inputs`.
- D/H references (hashes + numeric): `analysis/f05_v16/REFERENCE_D_H_E1.json`; D transcript sha256 recomputed from `state-v14/wsb/scores/B/receipts/<id>/per.json` selected repeats (0 edit mismatches vs audit); H has no publicly stored transcript text.
- Candidate sets frozen in prereg:
  - **focus8** (v1.5 E1 set, the "p065 8-candidate diagnostic set"): B_p065_c1, B_p075_c0, B_p075_c1, B_p085_c0, B_p085_c1, B_p114_c0, B_p114_c1, B_p133_c1.
  - **p065_orig8**: the v1.4 D2 original 8-candidate batch: p039 c0/c1, p040 c0/c1, p044 c0/c1, p065 c0/c1.
  - **anomaly31**: all 31 `flag_audio_identical_per_diff=True` slots from E audit.
  - **formal_anomaly_set_v16 (50 slots)** = anomaly31 + required extras (B_p075_c0, B_p114_c1, B_p105_c0, B_p105_c1) + 4 same-PER transcript/phoneme-changed controls (p081_c1, p121_c0, p155_c1, p174_c1) + 4 truncation controls (p012_c1, p045_c0, p066_c0, p088_c1) + 3 empty controls (p120_c1, p125_c1, p188_c1) + 4 normal controls (p000_c1, p001_c1, p004_c1, p005_c0). Exact list in prereg `candidate_sets.formal_anomaly_set_v16`.
  - **holdout8** (pre-registered validation sample, disjoint from focus8, all 31-anomaly): p001_c0, p015_c1, p036_c1, p061_c1, p098_c0, p113_c1, p143_c1, p183_c0.
- Every condition = fresh `metrics` venv Python process (`PERScorer` re-instantiated, model reloaded), full env snapshot in `results/<condition>.env.json` and `stamp.env`. Probe reuses `mot_infer.eval_worker.PERScorer` with the frozen `configs/evaluation.json` unchanged: asr_repeats 4, max_new_tokens 4096, greedy, seed 0, `torch.manual_seed(config['seed'])`.
- No raw text is stored: only `text_sha256` + char length; continuation token ids in analysis-only `.npz` (`results/<condition>.npz`); transcript hashes were compared to D receipt text sha256 (E1 comparison used E1 trial1 text).

---

## 2. Stage R — reproduction of v1.5 D1, D2, E1 (PASS)

Job `f05_v16_stageR` (660), 11:26:05→11:39:52Z, exit 0, 827.6 s, three independent processes.

| run | condition | slots | result | verdict |
|---|---|---:|---|---|
| R_D1 | full v1.4 worker env, inner 1, p065_c1 alone | 1 | per 0.5124760076775432 (51.2476%), edits 534, hyp 1111, gen 590, text sha `190b45e3…` = D | **D1 exact** |
| R_D2 | full env, inner 1, p065_orig8 | 8 | 8/8 equal D (per, edits, hyp, generated_tokens, text sha); batch 1 each | **D2 exact** |
| R_E1 | probe_e1 env, inner 1, focus8 | 8 | 8/8 exactly E1 trial1 (per/edits/hyp/tokens/text sha); only B_p085_c1 equals D | **E1 exact** |

- R_E1 per% (all 8 matched E1 trial1 bit-for-bit): p065_c1 59.0211; p075_c0 36.9594; p075_c1 33.4207; p085_c0 18.0617; p085_c1 100.0; p114_c0 20.1102; p114_c1 15.7713; p133_c1 67.3077.
- Environment stamps of the three runs are in `stage_summaries/R.json` / `results/*.env.json`: R_D1/R_D2 torch threads 8 (OMP=8), R_E1 torch threads 12 (OMP unset); `attn_implementation = sdpa` in all three; `device=gfx1100`.
- Instrumentation neutrality: logit-margin capture is a stateless `LogitsProcessor` that returns scores unchanged; R_D1's top1 equals the generated token at all 590 steps. R_D1/R_D2 reproduced D exactly, so the instrumentation did not perturb numerics.
- Per-repeat determinism: all conditions in this report have identical values across the four repeats (`repeats_identical_all=True`; checked in `ANALYSIS_SUMMARY.json`).

---

## 3. Stage E — environment-variable isolation (16 fresh processes on B_p065_c1, inner 1)

Job `f05_v16_stageE` (660), 11:39:52→12:02:11Z, exit 0, 1338.4 s; 16 conditions. Screen slot: **B_p065_c1**, D reference = per 51.2476%, edits 534, hyp 1111, gen 590, text `190b45…`; probe/E1 value = 59.0211%, edits 615, hyp 1203, gen 645, text `c2364a…`.

| condition | what differs from probe_e1 | per % | edits | hyp | gen | D_exact |
|---|---|---:|---:|---:|---:|---|
| E0_probe_p065 | baseline (OMP unset → torch threads 12) | 59.0211 | 615 | 1203 | 645 | no |
| **E_OMP8** | `OMP_NUM_THREADS=8` only | **51.2476** | **534** | **1111** | **590** | **YES** |
| E_FLASH | `FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE` only | 59.0211 | 615 | 1203 | 645 | no |
| E_OMP8_FLASH | both | 51.2476 | 534 | 1111 | 590 | YES |
| E_HF | worker HF_HOME only | 59.0211 | 615 | 1203 | 645 | no |
| E_TRITON | worker TRITON_CACHE_DIR only | 59.0211 | 615 | 1203 | 645 | no |
| E_INDUCTOR | worker TORCHINDUCTOR_CACHE_DIR only | 59.0211 | 615 | 1203 | 645 | no |
| E_MIOPEN_FRESH | fresh MIOPEN_USER_DB_PATH | 59.0211 | 615 | 1203 | 645 | no |
| E_CACHEGROUP | all worker cache paths (HF/XDG/NUMBA/TRITON/INDUCTOR/EXTENSIONS/VLLM/CUDA/EVAL) | 59.0211 | 615 | 1203 | 645 | no |
| E_WORKERVARS | remaining worker vars (PATH/MOT_BUNDLE/VLLM/GLOO/NCCL/telemetry/spawn) | 59.0211 | 615 | 1203 | 645 | no |
| FULL_NO_OMP | full env minus OMP (unset) | 59.0211 | 615 | 1203 | 645 | no |
| FULL_NO_FLASH | full env minus FLASH | 51.2476 | 534 | 1111 | 590 | YES |
| FULL_NO_OMP_NO_FLASH | full minus both | 59.0211 | 615 | 1203 | 645 | no |
| FULL_DET | full + torch.use_deterministic_algorithms(True) | 51.2476 | 534 | 1111 | 590 | YES |
| PROBE_DET | probe + torch deterministic | 59.0211 | 615 | 1203 | 645 | no |
| E_OMP8_FLASH_DET | probe + OMP8 + FLASH + deterministic | 51.2476 | 534 | 1111 | 590 | YES |

**Sufficiency:** `E_OMP8` alone (and E_OMP8_FLASH) reproduces D1 exactly → OMP_NUM_THREADS=8 is sufficient.
**Necessity:** FULL_NO_OMP loses D (returns to E1) → OMP_NUM_THREADS is necessary in the full env.
**Not involved:** FLASH flag (no effect regardless), HF_HOME, TRITON_CACHE_DIR, TORCHINDUCTOR_CACHE_DIR, MIOPEN_USER_DB_PATH, all cache paths, worker vars; torch deterministic adds no change (FULL_DET = D; PROBE_DET = E1).
**Attention backend:** `model.config._attn_implementation == "sdpa"` in ALL 16 conditions (and all stage-R/B runs). With FLASH=TRUE, `flash_attn`/`flash_attn_triton_amd` modules load (20 modules), but the model still runs sdpa → no numeric effect. Without the flag only vllm's flash-attn wrappers appear; sdpa still. So the FLASH variable is a no-op for the model path; actual backend is recorded per run in `stamp.attn_implementation`.
**Torch thread count:** `torch.get_num_threads()` = 12 when OMP is unset (E1/probe), 8 when OMP_NUM_THREADS=8 (full). Both `OMP_NUM_THREADS` and `torch.get_num_threads` are in every stamp.

---

## 4. Mechanism left on this machine: OMP → audio-feature numerics → greedy tie flip

For the same B_p065_c1 audio under the two conditions (E0 probe vs E_OMP8):

- identical: FLAC sha `bbe4eab0…`, MP3 sha `e9de199d…`, PCM24 sha audit-D `075c6eb5…`, decoded waveform sha `c99a26ec…` (5,295,979 samples), prompt-token sha `d8486c78…` (4318 tokens), attention mask sha `d553e911…`, feature mask sha `333adbf5…`, all shapes.
- **different: ASR feature sha256** — probe `40c84a38…` vs OMP8 `786ed186…`.

CPU-only check (`analysis/f05_v16/cpu_feature_omp_test.json`, no model/GPU needed): rerunning the evaluator's WhisperFeatureExtractor (torch CPU STFT) for p065_c1 with `OMP_NUM_THREADS=8` (torch threads 8) vs unset (threads 12) reproduces exactly the two recorded feature hashes (786ed186… / 40c84a38…). Float32 log-mel difference: max abs **1.19e-7** (107,791 of 4,236,672 values differ, mean 1.76e-9); after the model's bf16 cast only **26 of 4,236,672** feature elements differ (max 4 int16 units, 6.1e-6 fraction). Decoded waveform/prompt tokens/masks are identical. So the OMP thread count changes the CPU STFT rounding, not the audio or the prompt.

**First token divergence (E_OMP8 vs E0_probe, all 4 repeats identical): generated index 101.**
- E_OMP8 (D-like) at step 101: top1/top2 margin **0.0** (exact tie), picked token 50285; probe/E1 at same step: margin **0.25**, picked token 95312.
- After that tie the trajectories separate (final valid tokens 590 vs 645; edits 534 vs 615).

So the shown single-machine mechanism is: `OMP_NUM_THREADS` sets torch CPU thread count → ~1e-7 float32 log-mel differences → 26 bf16 input-feature elements differ → a greedy near-tie (margin 0.0 vs 0.25 at step 101) flips → transcript and PER change. This is a demonstration for this candidate/environment, not a claim about the historical W7900D.

---

## 5. Stage B — inner batch matrix, outer-vs-inner, and does batch 8 reproduce H?

Jobs: `f05_v16_stageB_small` (12:02:11→12:28:32Z, 1581.3 s, exit 0) and `f05_v16_stageB_b8` (12:28:32→12:36:12Z, 459.5 s, exit 0). All full v1.4 worker env (OMP=8, FLASH=TRUE, torch threads 8, sdpa).

### 5.1 focus8 inner batch matrix (per %; D=B1; H from frozen ledger)

| slot | B1 i1 | B2 i2 | B4 i4 | B8 i8 | H |
|---|---:|---:|---:|---:|---:|
| B_p065_c1 | 51.25 | 59.12 | 48.94 | 42.80 | 42.80 |
| B_p075_c0 | 35.91 | 36.30 | 36.44 | 36.30 | 35.91 |
| B_p075_c1 | 30.41 | 36.17 | 31.19 | 30.80 | 36.44 |
| B_p085_c0 | 18.50 | 18.06 | 18.06 | 18.06 | 12.33 |
| B_p085_c1 | 100.00 | 100.00 | 100.00 | 100.00 | 27.61 |
| B_p114_c0 | 11.78 | 23.14 | 13.36 | 22.18 | 20.80 |
| B_p114_c1 | 19.56 | 15.22 | 15.36 | 15.22 | 19.56 |
| B_p133_c1 | 100.00 | 67.31 | 66.83 | 66.83 | 67.55 |

- B1_focus8_i1 = **D exact 8/8** (full env, inner 1).
- B2 / B4 / B8 each change **7/8** slots vs B1 (all except B_p085_c1 which stays 100%/empty); mean signed Δper −1.73 / −5.32 / −5.03 pp, max |Δ| 32.69 / 33.17 / 33.17 pp; 4 / 5 / 5 of the 7 changed slots move per toward H.
- **No batch size reproduces H**: H_metric_exact 0/8 (also h_triple_exact 0/8) for B2, B4, B8. B8 has 1 slot (p065_c1) with per+edits = H, but its hyp_phonemes 986 ≠ H 999. B2/B4/B8 produce distinct third outcomes.
- **B8 is feasible**: no OOM, 4 generate calls per condition (1 per repeat, 8 rows); each ~50 s; wall 232.2 s (focus8). Valid token counts 533/421/396/289/4/587/540/255 (all have eos; no 4096 truncation). It did NOT collapse to the 4096 cap.
- **B8 on p065_orig8** (D2 original batch at inner 8): p065_c1 stays 42.80% (same as focus8 B8). Other 7 slots change (e.g. p040_c0 30.49 vs D 32.06 / H 11.56; p044_c1 29.36 vs D 26.96 / H 42.72). H_metric_exact 0/8; H per-equal only p065_c1 (hyp differs).
- **generated_tokens caveat:** at inner>1 the evaluator's `record` counts the padded continuation width (batch-wide max), e.g. all focus8 B8 rows report 587. Per-row `valid_token_count` (from the EOS scan) is recorded separately; use that for transcript length. H's ledger tokens are per-slot, so batch-mode `generated_tokens` must not be compared with H's token field (our h_metric_exact includes it and is 0; h_triple_exact on per/edits/hyp is also 0).

### 5.2 Outer `score_batch` size vs inner ASR batch

| condition | outer | inner (env) | generate call shape | result |
|---|---:|---:|---|---|
| B1_focus8_i1 | 8 (1 call) | 1 | 32 × [1, L] | D exact 8/8 |
| OUTER1_INNER8_focus8 | 1 × 8 calls | 8 | 32 × [1, L] (one row per transcribe → effective batch 1) | **== B1 exactly 8/8** |
| OUTER4_INNER8_focus8 | 4 × 2 calls | 8 | 8 × [4, L] | **== B4 exactly 8/8** |
| B4_focus8_i4 | 8 | 4 | 8 × [4, L] | baseline i4 |
| B8_focus8_i8 | 8 | 8 | 4 × [8, L] | baseline i8 |

So outer score_batch size is not an active numeric knob; it matters only when it changes which chunks share an inner generate batch. Setting WSB_ROCM_ASR_BATCH=8 with score_batch([one row]) is identical to batch 1. At fixed inner batch b, the batch membership is consecutive slices of the row list: for focus8 i2 = [(p065_c1,p075_c0),(p075_c1,p085_c0),(p085_c1,p114_c0),(p114_c1,p133_c1)]; i4 = first four/last four; i8 = all 8.
**Padding/attention mask (examples):** B2 call 0 shape [2,4318], valid lengths [4318,2934], padding [0,1384]; call1 [2,3410] padding [385,0]; left-padded text (attention_mask leading 0), right-padded feature mask. B4 [4,4318] with pads [0,1384,1293,908]. B8 [8,4318] (one batch of all eight, 4318 max). All shapes, mask sums, mask sha256, feature mask sums, prompt-token sha256 and feature sha256 are in each result's `calls[]`; first repeat masks/token ids are in the `.npz`.

### 5.3 First token divergence vs B1 and top1/top2 margin at the divergence step

| condition | slot | first divergent index | margin cond / margin B1 | tokens cond / B1 |
|---|---:|---:|---|---|
| B2 i2 | p065_c1 | 101 | 0.125 / 0.0 | 95312 / 50285 |
| | p075_c0 | 66 | 0.125 / 0.125 | 59743 / 100743 |
| | p075_c1 | 41 | 0.0 / 0.0 | 99810 / 35727 |
| | p085_c0 | 232 | 0.25 / 0.0 | 49472 / 576 |
| | p114_c0 | 95 | 0.0 / 0.25 | 13 / 1128 |
| | p114_c1 | 97 | 0.0 / 0.25 | 11 / 30 |
| | p133_c1 | 1 | 0.375 / 0.125 | 6364 / 2240 |
| B4 i4 | p065_c1 | 134 | 0.125 / 0.0 | 110960 / 99795 |
| | p075_c0 | 66 | 0.125 / 0.125 | 59743 / 100743 |
| | p075_c1 | 41 | 0.25 / 0.0 | 99810 / 35727 |
| | p085_c0 | 232 | 0.125 / 0.0 | 49472 / 576 |
| | p114_c0 | 179 | 0.125 / 0.125 | 86409 / 594 |
| | p114_c1 | 97 | 0.0 / 0.25 | 11 / 30 |
| | p133_c1 | 1 | 0.375 / 0.125 | 6364 / 2240 |
| B8 i8 | p065_c1 | 55 | 0.125 / 0.125 | 101293 / 99232 |
| | p075_c0 | 66 | 0.125 / 0.125 | 59743 / 100743 |
| | p075_c1 | 41 | 0.25 / 0.0 | 99810 / 35727 |
| | p085_c0 | 232 | 0.25 / 0.0 | 49472 / 576 |
| | p114_c0 | 95 | 0.0 / 0.25 | 13 / 1128 |
| | p114_c1 | 97 | 0.0 / 0.25 | 11 / 30 |
| | p133_c1 | 1 | 0.5 / 0.125 | 6364 / 2240 |

(B_p085_c1 unchanged — both 4-token empty output, 100%.) Margins are logit top1−top2. All divergences sit on very small margins (0–0.5), i.e. near-ties; full rows in `tables/stageB_first_divergence_vs_B1.csv` (includes pre-divergence min margins). Margin sanity: top1 == generated token in 590/590 D1 steps.

---

## 6. Stage V — minimal-condition validation on independent holdout8 (PASS)

Job `f05_v16_stageV` (660), 12:36:12→12:41:00Z, 288.2 s, exit 0. Condition `V_MIN_holdout8` = probe_e1 env + **OMP_NUM_THREADS=8 only**, WSB_ROCM_ASR_BATCH=1, fresh process, torch threads 8, sdpa.

- **8/8 holdout8 slots D_exact** (per, edits, hyp_phonemes, generated_tokens, transcript sha256 all equal frozen D): B_p001_c0 26.946%, B_p015_c1 7.713%, B_p036_c1 9.886%, B_p061_c1 32.770%, B_p098_c0 9.589%, B_p113_c1 49.264%, B_p143_c1 3.951%, B_p183_c0 12.996%.
- Effect size: screen candidate p065_c1 moves −7.7735 pp (59.0211→51.2476), edits 615→534, hyp 1203→1111, tokens 645→590, text hash changes to D. On holdout8 the D-vs-H anomaly deltas are mean |D−H| 0.536 pp, max 1.444 pp; the OMP8-only condition reproduces the D side exactly for all 8. (No pre-registered probe-env counterfactual was run on holdout8; not needed to pass the validation criterion.)

---

## 7. Stage A — formal anomaly set

### 7.1 A_I1_full — pre-registered, COMPLETE

Job `f05_v16_stageA` (660), started 12:41:00Z. **A_I1_full**: 12:41:01→13:52:17Z (4281.7 s), 50 slots, full v1.4 worker env, inner 1 (200 generate calls), exit 0, status COMPLETE.

- **50/50 D_exact** — every formal-anomaly-set slot reproduced the frozen v1.4 D value exactly: per, edits, hyp_phonemes, generated_tokens and transcript sha256. This includes all 31 anomalies, the required extras, and all same-PER/truncation/empty/normal controls.
- vs H: exactly **31 of 50** differ from H on PER (the pre-registered anomaly31); the 19 controls are D-equal. h_metric_exact 15/50, h_triple_exact 17/50 (controls include same-PER transcript-changed slots whose hyp differs from H while PER is equal).
- repeats_identical_all=True, attn sdpa. Set composition: anomaly31 31; required extras 4 (p075_c0, p114_c1, p105_c0, p105_c1); same-PER transcript/phoneme-changed 4 (p081_c1, p121_c0, p155_c1, p174_c1); truncation controls 4 (p012_c1, p045_c0, p066_c0, p088_c1); empty controls 3 (p120_c1, p125_c1, p188_c1); normal controls 4 (p000_c1, p001_c1, p004_c1, p005_c0).
- Full table: `tables/stageA_anomaly_set.csv` (condition=A_I1_full).

### 7.2 A_I8_full — NOT_COMPLETED (timeout budget; no claim)

After A_I1_full completed at 13:52:17Z, ~48 min remained of the stageA 7200 s timeout (deadline 14:41Z). The pre-registered-order A_I8_full was estimated at 8451 s (140.9 min): 7 slots hit the 4096-token cap (p012_c1, p045_c0, p066_c0, p088_c1, p105_c0, p105_c1, p173_c0) spread over 5 of the 7 inner-8 batches, and a batch runs to max length (~0.099 s/token measured in B8). With lead approval (13:41Z), after submitting the exploratory replacement (§7.3), the A_I8_full probe child was terminated with SIGTERM at 13:52:22Z (rc −15, wall 0.8 s) while only starting. **No A_I8_full result exists; no claim is made from it**, and the pre-registered A_I8_full is recorded NOT_COMPLETED in `DEVIATIONS_V16_F05.json` (F05-DEV-01). Partial log: `logs/A_I8_full.log` (startup only). Batch-8 evidence therefore rests on B8_focus8_i8 and B8_p065_orig8_i8 (§5), not on A_I8_full.

### 7.3 A_I8_len_ordered_exploratory — EXPLORATORY_DEVIATION

Same 50 slots, same full v1.4 worker env, same inner batch 8; only the slot ORDER changed: sorted by frozen D generated_tokens descending, so the seven 4096-cap slots share one batch. Estimated 38.7 min instead of 140.9. This changes batch membership/padding versus the pre-registered order, so it is **EXPLORATORY_DEVIATION (not confirmatory)** (F05-DEV-02). Job `f05_v16_stageA8_exploratory` (660), submitted 13:41:13Z, timeout 3600 s, started 13:52:23Z.

**Result:** COMPLETE 15:39:41Z, exit 0, 2754.0 s, 32 generate calls (batch sizes 2/4/8), attn sdpa, torch threads 8, all four repeats identical; 50/50 slots scored. D_exact 4/50; **changed vs A_I1 33/50**; per==H 14/50; h_triple_exact 13/50; h_metric_exact 6/50; toward H 15/50.
**anomaly31:** changed 23/31; per==H 5/31; h_triple_exact 4/31 (B_p004_c0, B_p061_c1, B_p067_c1, B_p187_c0); toward H 15/31. Examples (per%): p065_c1 I1 51.25 → A8 48.94 (H 42.80); p075_c1 30.41 → 35.13 (H 36.44); p114_c0 11.78 → 13.36 (H 20.80); p133_c1 100 → 100 (H 67.55); p085_c1 100 → 100 (H 27.61). Controls: sameper 2/4 changed, normal 2/4, trunc 3/4, empty 0/3.
**Conclusion (exploratory only):** the length-ordered robust inner-8 run on the formal anomaly set also does NOT reproduce H (h_triple_exact 4/31, per==H 5/31) and changes most anomaly slots (23/31) vs the D-exact inner1 baseline. This is consistent with B8_focus8 / B8_p065_orig8: inner batch 8 is a transcript-changing knob but not the H explanation. Full table `tables/stageA8_exploratory.csv`; summary `stageA8_exploratory_summary.json`.


---



---

## 8. Claim boundary — what is shown, what is historical, what is unproven

**Shown (this RX 7900 XTX, this machine):**
1. The reconstructed full v1.4 worker env at inner batch 1 reproduces v1.4 D exactly (D1/D2); probe env reproduces v1.5 E1 exactly (E1); D2/D1 show batch membership at inner 1 is irrelevant.
2. OMP_NUM_THREADS=8 alone is sufficient and necessary for the E1→D1 change on B_p065_c1. Cache paths/HF/TRITON/INDUCTOR/MIOPEN, worker vars and torch deterministic are non-causal here. Attention backend is sdpa under both settings.
3. The OMP effect is carried by the audio feature: prompt tokens/masks/decoded waveform identical, ASR-feature hashes differ; CPU-only feature extraction reproduces both hashes; the float32 log-mel diff is ~1e-7 and only 26 bf16 elements differ; the first greedy flip is at index 101 with margins 0.0 vs 0.25.
4. Inner ASR batch 2/4/8 all run and change transcripts for 7/8 focus8 slots versus inner 1; outer score_batch size only matters via inner batch membership (OUTER1_INNER8==B1, OUTER4_INNER8==B4).
5. Inner batch 8 does NOT reproduce H on the tested focus8 and p065_orig8 groupings: h_triple_exact 0/8 both; only p065_c1 matches H on per+edits (not hyp).
6. The minimal condition (probe + OMP8 alone) validates 8/8 on a pre-registered independent holdout.

**Historical cross-platform difference (H v1.3 W7900D vs D v1.4 RX7900XTX):** cannot be causally attributed here. The W7900D host is absent; H's evaluator working state/environment is not preserved (`asr_internal_batch` absent, no per.environment receipt); we compare only with the stored H ledger. Our stage-B data falsify "inner batch 8 alone reproduces H" for the tested groupings; OMP is a demonstrated single-machine cause of a D↔E1-type shift, but whether H ran with a different OMP value (or other thread/backend/driver difference) is unknown and we did not show it. The "batch 8 → H" attribution from v1.5 is therefore not confirmed by v1.6; it is at best one untested-historical component.

**Unproven / not claimed:** cause and partitioning of the historical H↔D difference; any cross-platform equivalence; any claim that OMP explains H; recovery/remediation of the 31 PER differences; any change to frozen qualification numbers (none made; E/D untouched).

---

## 9. Limits and gaps

- No W7900D host; H transcripts not available; H's real batch membership unknown (v1.5 hypothesis only; our B8 groups were focus8 order and the original v1.4 D2 batch — not H's actual historical batches). H's environment/thread count is unknown.
- The OMP screen is a single candidate (B_p065_c1) plus an 8-slot holdout validation; not all 31/50 were re-run at OMP=8.
- Batch matrix only on focus8 (8 slots) + p065_orig8 at inner8; a full 50-slot batch2/4 matrix was not run (A_I4/A_I2 exploratory not submitted).
- `generated_tokens` semantics differ in batch mode (batch-max padded width, not per-sequence); we report valid_token_count separately. H ledger tokens appear per-slot (not batch-wide), another indication H's exact batching/recording differed from our reconstructions.
- Deterministic flags were tested via `torch.use_deterministic_algorithms(True)` (no effect in either env); no `CUBLAS_WORKSPACE_CONFIG` / seed sweep.
- Single random seed (frozen seed 0), greedy; 4 repeats; same RX 7900 XTX; no other GPU.
- Probe-time env paths are v1.6-owned copies (not the v1.5 cache dirs); verified equivalent by exact D1/D2/E1 reproduction.
- No full 384×4 PER re-score and no new formal qualification; F05 is diagnostic only. Q3O out of scope; E/D read-only.

---

## 10. Files, jobs, reproducibility

**F05 analysis root:** `F/analysis/f05_v16/`
- `PREREGISTRATION_V16_F05.json` (+ `.sha256.json`), `REFERENCE_D_H_E1.json`, `ANALYSIS_SUMMARY.json`, `VALIDATION_DECISION.json`, `cpu_feature_omp_test.json`, `DEVIATIONS_V16_F05.json`, `stageA8_exploratory_summary.json`, `GATE_VERDICTS_F05.json`, `RESULTS_INDEX.json`
- `manifests/{R,E,B_small,B_b8,V,A,A8_exploratory,A8_robust_exploratory}.json`, `specs/<condition>.json`, `stage_summaries/*.json`
- `results/<condition>.json` (+ `.npz`, `.env.json`), `logs/<condition>.log`, `env/condition_*.json`
- `tables/`: stageR_reproduction.csv, stageE_env_isolation.csv, stageE_first_divergence_vs_E0.csv, stageB_batch_matrix.csv, stageB_first_divergence_vs_B1.csv, stageV_validation.csv, stageA_anomaly_set.csv, stageA8_exploratory.csv
- scripts: `F/scripts/v16_asr_probe.py`, `v16_asr_orchestrate.py`, `v16_asr_analysis.py`, `v16_asr_A8_analysis.py`, `v16_asr_build_validation.py`, `v16_asr_job_{R,E,B_small,B_b8,V,A,A8,A8_robust}.sh`

**Queue jobs (all priority 660; state-v16):**
`f05_v16_stageR` (11:26:05→11:39:52Z), `f05_v16_stageE` (11:39:52→12:02:11Z), `f05_v16_stageB_small` (12:02:11→12:28:32Z), `f05_v16_stageB_b8` (12:28:32→12:36:12Z), `f05_v16_stageV` (12:36:12→12:41:00Z), `f05_v16_stageA` (12:41:00→13:52:22Z; A_I1_full COMPLETE 4281.7 s, A_I8_full rc −15 0.8 s), `f05_v16_stageA8_exploratory` (13:52:23→14:53:45Z; timeout exit 124 after OOM), `f05_v16_stageA8_robust` (14:53:47→15:39:44Z, exit 0, 2756.8 s). Logs: `state-v16/queue/logs/f05_v16_*.log`; job records `state-v16/queue/done/*.json`; ledger `state-v16/gpu_jobs.jsonl`.
All commands via `state-v16/bin/v16q submit --priority 660 --script F/scripts/v16_asr_job_<stage>.sh` (lead raised pending F05 jobs from 600 to 660 at 04:27Z; all F05 queued jobs stayed 660 afterwards).
