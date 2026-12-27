# V16 F10 — metric-data repair, RTF cohorts and second independent CPU recompute

**Status:** COMPLETE_VERIFIED (CPU-only data repair; second independent validation PASS; no GPU used)
**Campaign:** YUE2-INT8-1.6-RX7900XTX-BLOG-FINAL
**Date (UTC):** 2026-12-27
**Owner:** F10 / f10-metrics
**Tree:** F = /home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final

This report covers F10 only: repair of the v1.5 metric-data tables copied into F, explicit RTF
selection cohorts, regression tests, and a SECOND independent CPU validator. No GPU was used,
no threshold or selection rule was changed, and E/D were read only. All numbers below were
recomputed from raw F ledgers unless a v1.5 inherited timing value is explicitly cited.

## 0. Result in one screen

| item | result |
|---|---|
| winner_changes.csv | REPAIRED. 189/192 prompt rows had wrong fallback PER cells (96 c0 cells + 93 c1 cells); 3 genuine PER-tie prompts explain why 189 not 192 |
| fallback PER | 384/384 recomputed from D/candidate_scores_B.csv (byte-identical F/v14_fallback_inherited copy) and cross-checked from 1,536 fallback ASR repeats |
| native PER | 384/384 recomputed from F/candidate_scores_B.csv and 1,536 native ASR repeats; all match source strings exactly |
| p105 check | fallback c0 = 6.354988399071925, c1 = 0.9891724671307038 — exact match |
| 55 v1.5 winner flips | 55/55 re-verified; zero changed (no added, removed or reassigned flip). 79 v13→native flips also unchanged |
| 110 selected-slot identifiers | verified: 55 flips = 55 out + 55 in = 110 symmetric-difference slot ids; intersection 137; union 247 |
| RTF_FULL_384.csv | REBUILT from raw generation_runs_B.jsonl; same row order; same 17 original non-selection columns; ambiguous selected replaced by 3 explicit cohort flags (20 columns total) |
| all-384 weighted RTF | 0.938151952953704 (matches target 0.93815195) |
| v14-fallback selected | n=192, weighted 0.9312214195494926, RTF<1 160/192 (targets 0.93122142, 160) |
| v15-native selected | n=192, weighted 0.9274021938873768, P50 0.9047564062563667, P95 1.0614467444776547, RTF<1 164/192 (targets 0.92740219, 0.90475641, 1.06144674, 164) |
| v16-final selected | = v15-native set; derived from current v16 candidate_scores (no accepted production change) — not hardcoded |
| 2nd independent CPU validator | PASS — 100 checks, 0 errors (analysis/f10_v16/INDEPENDENT_RECOMPUTE_V16.json) |
| regression tests | 27/27 PASS (tests/test_v16_f10_metrics.py) |

## 1. Inputs and hashes

Input files were read only. The v14 fallback copy in F is byte-identical to D, verified by sha256.

| input | sha256 |
|---|---|
| F/candidate_scores_B.csv (v15 native) | 58b7a00cb9413dc5584d7304a1e4810274475bb4bfc88354e4ff7f458d72f551 |
| F/v14_fallback_inherited/candidate_scores_B.csv (= D/candidate_scores_B.csv) | 70aa37886e1f29818d87732653df99a1e74df5911d6bbceaa4ab85cc30b1b483 |
| F/selected_192_B.csv (v15 native) | 4a45a0293db63285538235efcc3a5fa473b37507197a3b3fd70ff8cb58235cde |
| F/v14_fallback_inherited/selected_192_B.csv (= D) | aa38276f4916d085816ce16c32366c2165ba4a210c8d63cc578611b2240e5c47 |
| F/asr_repeats_native_B.jsonl (= F/asr_repeats_B.jsonl) | 51c00f91c285b3704e799590d06231b11a0408bc7058797de8c7afd1199c8733 |
| F/v14_fallback_inherited/asr_repeats_B.jsonl | 6464c6fba76da485dbbbf481bc0a7d4e7a1a96c8c63c19fea8946cb9419ec80e |
| F/metric_results_B.jsonl | f466504b32e3591f10cbdcae614052fcc0d42b255991b732679e99c47bb9ae85 |
| F/v14_fallback_inherited/metric_results_B.jsonl | e1e5f3b3a923da9f046d7201ce10b2bfeb571d036d8acbbaaf27143f252e9e58 |
| F/generation_runs_B.jsonl | 5d2bfb541f635661349d55c2c0f8bf75c791dc76f9508957b17271c6f2d624c9 |
| pre-repair winner_changes.csv (F, v1.5 copy) | b3aaf4b9e119c4758b83b983dd27c1a20cecc3af9cf9e58cfb45cdff9ed7ba6d |
| pre-repair RTF_FULL_384.csv (F, v1.5 copy) | 88fe4ac4a57c265cabd5a24050e323a4c57f6926bcf04cbc3f407b0724c9521f |

After repair:

| output | sha256 |
|---|---|
| F/winner_changes.csv | 8682739d4ee1a4ba80f34ff415abc7f8c92634b5f3d0f0a8c91ff22bf8ac453b |
| F/RTF_FULL_384.csv | 66f6e38689416403adb318f26c70a593d3b499985628c3b2dcad2e410a824ffe |
| F/analysis/f10_v16/winner_changes_v16.csv | same bytes as F/winner_changes.csv |
| F/analysis/f10_v16/INDEPENDENT_RECOMPUTE_V16.json | d7217400f4f8de904c7934a23965734bc25b39edff92ddbef82d884688f47085 |

All F10 deliverables and hashes are in F/analysis/f10_v16/F10_V16_MANIFEST.json (27 files).
Pre-repair copies kept for audit: F/analysis/f10_v16/winner_changes_pre_repair_v15.csv,
F/analysis/f10_v16/RTF_FULL_384_pre_repair_v15.csv (sha as above).

## 2. Defects found in the v1.5 data copied into F

### 2.1 W1 — winner_changes.csv fallback PER columns were winner PER, not candidate PER

In the v1.5 file (copied into F):
- fallback_c0_per == fallback_c1_per for 192/192 prompts;
- for 192/192 prompts both values equal the per-prompt fallback winner PER (the argmin PER);
- the source fallback per-candidate PER matches only 3/192 rows (the 3 genuine ties);
- 189/192 rows are wrong: 96 c0 cells and 93 c1 cells (189 changed cells total).
- The native c0/c1 PER columns were already correct (192/192 match candidate_scores_B.csv).
- winner_v14_fallback / winner_v15_native / flip flags were already correct by the frozen tuple rule;
  they are nevertheless derived again from source PER tuples by the repair script.
- 3 prompts are genuine fallback PER ties, where "both columns = winner PER" coincidentally equals the
  correct per-candidate data: p015 (both 0.07713498622589532; edits 56/726; |hyp-ref| 5 vs 3 -> c1),
  p118 (both 1.0; 717/717; hyp 0 -> full tuple tie -> c0), p120 (both 1.0; 462/462; hyp 0 -> c0).
  These 3 are exactly why the defect affects 189 rows, not 192.

### 2.2 R1 — RTF_FULL_384.csv single "selected" column was the v14-fallback cohort, not v15-native

The v1.5 RTF table had one boolean column selected. It equals the v14-fallback selected set
(192 ids) and differs from the v15-native selected set on 110 slot ids (the 55 winner flips).
So a naive filter selected=True reproduces the v14 fallback weighted RTF (0.93122142), not the
v15 native number (0.92740219). The old column is replaced by three explicit flags:
selected_v14_fallback, selected_v15_native, selected_v16_final.
All 17 other (non-selection) columns and the row order (generation-ledger order) reconstruct exactly from
generation_runs_B.jsonl (0 mismatches).

## 3. Repair 1 — F/winner_changes.csv (generating-script level)

Script: F/scripts/v16_f10_repair_winner_changes.py (plus shared pure functions in
F/scripts/v16_f10_metrics_lib.py). It reads the two candidate_scores tables and rebuilds all
per-candidate / winner / flip fields; it does not hand-edit numbers.

Frozen selection tuple (unchanged, PREREGISTRATION_V16.json):
- candidate PER = asr_edits / asr_ref_phonemes; best of its 4 repeats by
  (PER, edits, |hyp_phonemes - reference_phonemes|, repeat_index);
- prompt winner = min over c0/c1 of (PER, asr_edits, |asr_hyp_phonemes - asr_ref_phonemes|, candidate_index);
  so a PER tie is broken by edits, then |hyp-ref|, then candidate_index (c0 on a complete tie).
- winner_v13_w7900d is carried over verbatim from the pre-repair table (no v13 W7900D candidate-score
  ledger exists in F, so this column cannot be recomputed; documented limitation).

Checks after repair:
- 192 prompt rows, original columns and order (prompt_index 0..191) preserved.
- all 384 fallback_c{0,1}_per strings equal F/v14_fallback_inherited/candidate_scores_B.csv.
- all 384 native_c{0,1}_per strings equal F/candidate_scores_B.csv.
- PER == edits/ref for 384 fallback + 384 native candidate rows.
- p105: fallback_c0_per = 6.354988399071925, fallback_c1_per = 0.9891724671307038
  (exact, as required); native p105 = 0.2877030162412993 / 0.9876256767208044.
- winner_v14_fallback / winner_v15_native derived by the tuple equal the v1.5 winner columns 192/192.
- flip_fallback_to_native = 55 (same set as v1.5); flip_v13_to_native = 79; no flip changes.
- 110 symmetric-difference slot ids (55 out + 55 in), intersection 137, union 247; both cohorts n=192.
- only fallback_c0_per / fallback_c1_per changed; no other field changed.
- Example: prompt 0 before: both fallback cols 0.08990536277602523; after: c0 0.08990536277602523,
  c1 0.22555205047318613.

55 flip prompt indices (identical to v1.5):
2, 3, 6, 10, 11, 12, 14, 17, 18, 23, 25, 28, 30, 32, 35, 37, 41, 46, 48, 49, 57, 58, 64, 69, 74, 80,
83, 85, 89, 92, 100, 101, 102, 103, 105, 109, 113, 114, 116, 118, 119, 127, 132, 133, 134, 137, 140, 144,
149, 151, 158, 159, 160, 179, 182

Evidence files:
- F/analysis/f10_v16/winner_changes_repair_audit.json (counts, checks, ties, flips, hashes)
- F/analysis/f10_v16/winner_changes_field_diff.csv (189 old -> new cells)
- F/analysis/f10_v16/winner_flips_v16.csv (55 flip rows with both PER pairs)
- F/analysis/f10_v16/winner_changes_v16.csv (reproducible copy)

## 4. Repair 2 — F/RTF_FULL_384.csv and RTF cohorts

Script: F/scripts/v16_f10_rtf_recompute.py.

Formula (v1.5 contract, unchanged; all 384 rows have audio.sample_rate=48000 and status=success):
- audio_seconds = audio.frames / 48000
- rtf = client_wall_s / audio_seconds
- weighted_rtf = sum(client_wall_s) / sum(audio_seconds)
- mean_rtf = arithmetic mean of the 384 per-row rtf values
- P50/P95 = linear-interpolated percentile on sorted per-row rtf (numpy literal linear / type 7):
  k = (n-1)*p/100; value = v[floor(k)]*(1-frac) + v[ceil(k)]*frac
- n_rtf_lt_1 uses the raw unrounded rtf < 1.
- client_wall_s includes the request round trip; this is offline generation, not streaming.

Cohort definitions and derivation (all derived by the frozen tuple from candidate_scores; the
selected files were used only as an independent assertion of the same sets):
- selected_v14_fallback: argmin over the v14 fallback candidate tuple (F/v14_fallback_inherited candidate_scores)
  -> equals v14_fallback_inherited/selected_192_B.csv (n=192).
- selected_v15_native: argmin over the v15 native candidate tuple (F/candidate_scores_B.csv)
  -> equals F/selected_192_B.csv (n=192).
- selected_v16_final: argmin over the current F/candidate_scores_B.csv with the same tuple -> equals
  the v15 native set (n=192). NOT hardcoded: there is no accepted v1.6 production change at this
  snapshot, so the current v16 candidate-score table is the v15 native/B0 table. Regenerate this
  column if F03/F09 records a production change.

| cohort | n | weighted RTF | mean RTF | P50 | P95 | min | max | RTF<1 | sum wall s | sum audio s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all_384 | 384 | 0.938151952953704 | 0.9212637189936198 | 0.9108821046629908 | 1.1061659318802115 | 0.7265594793490994 | 1.2235395621835634 | 308 | 81364.53792 | 86728.528 |
| selected_v14_fallback | 192 | 0.9312214195494926 | 0.9161798910058169 | 0.9062762043849254 | 1.0971984891013253 | 0.7374001193966102 | 1.2235395621835634 | 160 | 40139.800155 | 43104.464 |
| selected_v15_native | 192 | 0.9274021938873768 | 0.9133466063375103 | 0.9047564062563667 | 1.0614467444776547 | 0.7374001193966102 | 1.2235395621835634 | 164 | 39911.369209 | 43035.664 |
| selected_v16_final | 192 | 0.9274021938873768 | 0.9133466063375103 | 0.9047564062563667 | 1.0614467444776547 | 0.7374001193966102 | 1.2235395621835634 | 164 | 39911.369209 | 43035.664 |

All 8 target checks PASS: all-384 weighted 0.93815195; v14 fallback weighted 0.93122142 and RTF<1
160/192; v15 native weighted 0.92740219, P50 0.90475641, P95 1.06144674, RTF<1 164/192;
v16 final == v15 native.
The 0.93122142 -> 0.92740219 difference is a COHORT COMPOSITION change caused by 55 evaluator-driven
winner flips; it is NOT a timing measurement or speed gain (same generation ledger client_wall_s).

New columns of F/RTF_FULL_384.csv:
slot_id, prompt_index, candidate_index, language, selected_v14_fallback, selected_v15_native,
selected_v16_final, audio_seconds, client_wall_s, rtf, server_inference_s, abc_seconds,
semantic_seconds, nar_seconds, vae_decode_seconds, vae_write_seconds, peak_memory_mb,
attempts_used, stop_abc, stop_semantic.
The old ambiguous selected column was removed (it was == selected_v14_fallback on 192/192).
Row order and every non-selection value match the pre-repair file exactly (0 mismatches).

Evidence files:
- F/analysis/f10_v16/RTF_COHORTS.json, RTF_COHORTS.csv
- F/analysis/f10_v16/RTF_REPAIR_AUDIT.json
- F/analysis/f10_v16/RTF_FULL_384_pre_repair_v15.csv

## 5. Second independent CPU validator

Script: F/scripts/v16_independent_recompute.py. It is a from-scratch pure-Python (no numpy)
validator that does NOT import v15_independent_recompute.py or v16_f10_metrics_lib.py. It reads
only raw ledgers (generation_runs_B.jsonl, asr_repeats_native_B.jsonl, fallback asr_repeats_B.jsonl,
metric_results_B.jsonl) plus the public targets_languages.json, and compares to the F outputs.

Result: **PASS — 100 checks, 0 errors** (analysis/f10_v16/INDEPENDENT_RECOMPUTE_V16.json).

What it recomputed from raw records:
- counts: 384 candidate rows (192 prompt pairs x 2); 1,536 native ASR repeats (4 per slot);
  1,536 fallback repeats; 1,536 metric rows = 384 each of PER, SongBench, MuQ-MuLan, AllMusicCaps;
  192 selected; 384 RTF rows; 1,536 candidate metric values; 768 selected metric values; 0 Q3O rows.
- PER: best of the 4 native repeats per slot via the frozen tuple (all 4 repeats are identical in
  this frozen ledger: asr_best_repeat=0 and per=edits/ref for all 384); candidate per / edits /
  reference phonemes / hyp phonemes / best-repeat index all equal candidate_scores_B.csv (384/384).
  metric_results PER value == candidate per; numerator/denominator == edits/ref.
- four metrics: SongBench value == mean of its 8 sub_scores (384/384), MuQ-MuLan value ==
  sub_scores.mulan, AllMusicCaps value == sub_scores.allmusiccaps; candidate columns equal the rows.
  Evaluator identity: PER rows only = native-vllm-0.36.0+rocm101... / config qualification-v1.5-native-per;
  other three = wsb_metrics...v14 / qualification-v1.4.
- aggregates (recomputed from raw, then compared to WSB_STATISTICS.json; all 6 scopes match exactly):

| scope | n | sum edits | sum ref phonemes | micro PER % | SongBench | MuQ-MuLan | AllMusicCaps |
|---|---:|---:|---:|---:|---:|---:|---:|
| all_384 | 384 | 55081 | 310222 | 17.755349394949423 | 6.709829833003737 | 0.5011635964813953 | 0.40575450029064086 |
| selected_192 (native) | 192 | 13046 | 155111 | 8.410751010566626 | 6.720979255224978 | 0.5037604446988553 | 0.4098971752464422 |

- selection: argmin by frozen tuple produces the same 192 slots as selected_192_B.csv and the
  candidate_scores selected flags; 55 flips; symmetric difference 110; intersection 137; union 247.
- winner_changes repaired file: winners, all 384 fallback + 384 native PER cells, flips and flip13
  match the raw-derived values; flip count 55; flip13 count 79.
- RTF: recomputed from raw (client_wall_s/(frames/48000)); all four cohorts match RTF_COHORTS.json;
  flags n=192; all target values exactly reproduced; all384 RTF<1=308; v14 160; v15 164.
- hashes/identity: input sha256 all expected; candidate audio_sha256 == generation
  audio.flac_sha256 == metric audio_sha256 (384/384); native ASR audio_sha256 == generation
  flac_sha256 (1,536/1,536); candidate audio_seconds == frames/48000; RTF column matches raw
  within rounding.
- It also confirms the first v1.5 validator INDEPENDENT_RECOMPUTE.json has n_errors=0
  (verdict PASS_4_OF_5_NO_Q3O), without modifying that file.

## 6. Automated regression tests

File: F/tests/test_v16_f10_metrics.py (+ fixtures in F/tests/fixtures/f10_v16/).
Run: python3 F/tests/test_v16_f10_metrics.py -v   -> Ran 27 tests, OK (log: analysis/f10_v16/test_v16_f10_metrics.log).

Coverage:
- selection rule: c0 win (lower PER), c1 win (lower PER), PER tie -> lower edits,
  PER+edits tie -> lower |hyp-ref|, full tuple tie -> candidate_index (c0), key ordering;
- recompute fixtures: 5-prompt mini candidate tables (winners, flips, all tie paths) and mini RTF
  vector fixture (weighted, mean, P50, P95, min, max, RTF<1);
- real data invariants: 384 fallback PER and 384 native PER match source tables; p105 exact;
  55 flips unchanged; 110 symmetric difference / 137 intersection / 247 union; tie prompts
  [15,118,120] fallback and [60,74,79,86,120] native -> c0; pre-repair defect is 189 rows;
- RTF: three explicit columns and no ambiguous selected; flags equal selection sets; v16==v15;
  formula and targets; old selected == v14 fallback and differs from v15 by 110;
- validator verdict PASS n_errors=0; repair audit counts 189/55.

## 7. Named textual corrections (use these exact wordings downstream)

### C1. VAE share denominators (3.54% / 3.77% / 3.84%)

Each percentage is correct only with its stated denominator. From F/generation_runs_B.jsonl:
- VAE decode sum 3067.982410 s / audio 86728.528 s = 3.537455% -> 3.54% of audio duration.
- VAE decode 3067.982410 s / client wall 81364.53792 s = 3.770663% -> 3.77% of client wall.
- (decode 3067.982410 + write 56.626069) s / client wall = 3.840258% -> ~3.84% of client wall
  (recorded yue2_vae_seconds sum 3125.051534 s = 3.840803% of wall).
- decode+write is 3.602746% of audio. Do NOT say decode+write is 3.84% of audio.
- record yue2_vae_seconds 3125.051534 s differs from decode+write 3124.608480 s by 0.443055 s.
- RTF excluding VAE = 0.902119; VAE contribution to weighted RTF = 0.036033.
Use the denominator with the number; do not mix "audio" and "client wall".

### C2. "14.83x independent decoder"

14.83x is the fixed-latent, GPU-synchronized, steady-state V0->V1 VAE decode timing comparison
of the SAME Legacy VAE FP32 implementation (V0 = original MIOpen find; V1 = MIOPEN_FIND_MODE=FAST):
V0 473.47 s -> V1 31.92 s over 11 inputs (1524.9 s audio); starts 14.78x / 14.89x; combined 14.83x.
It is NOT an independent decoder, NOT a 384-song rerun, NOT a whole-song or end-to-end speedup,
and carries no quality claim. (v1.5 VAE_QUALIFICATION.md sec 3; not rerun by F10.)

### C3. Graph "19" includes 1 warmup

HIP_GRAPH_VERIFICATION.json instrumented_requests=19 includes exactly 1 warmup (f02_warmup,
seed 999001). Warmup-excluded primary counts: 18 requests; AR 42,547 (9,687 abc + 50 transition
+ 32,810 semantic); NAR velocity 1,152; topk 46; AR captures 7.
Warmup-inclusive counts (label them as such): 19 requests; AR 43,701 (9,814 + 53 + 33,834);
NAR 1,216; topk 51; captures 8. The warmup itself contributes AR 1,154 (127+3+1,024), NAR 64,
topk 5, 1 capture. Do not present the warmup-inclusive 19 / 43,701 / 1,216 as formal requests.

### C4. Native PER != fallback PER

Native PER evaluator = native-vllm-0.36.0+rocm101__wsb_metrics-2026.09.09.2-rocm101-patched-v14,
config qualification-v1.5-native-per, asr_backend native-vllm-rocm101-0.36.0.
Fallback PER evaluator = wsb_metrics-2026.09.09.2-rocm101-patched-v14, config qualification-v1.4
(transformers-rocm-fallback).
- all-384 micro PER: native 17.755349% (55,081/310,222) vs fallback 37.616932% (116,696/310,222).
- selected-192: native 8.410751% (13,046/155,111) vs fallback 17.406889% (27,000/155,111).
- PER exact on only 7/384 candidates; native lower 360, higher 17, equal 7.
The two evaluators scored the same audio; SongBench / MuQ-MuLan / AllMusicCaps are identical
(6.709830 / 0.501164 / 0.405755 all-384). Never pool or substitute them.

### C5. Winner list change is not a speed gain

The 55 fallback->native winner flips are caused only by the PER evaluator change (79 v13->native).
55 flips = 110 selected-slot identifiers (55 out + 55 in); intersection 137; union 247.
Filtering RTF by the new cohort changes weighted RTF from 0.93122142 to 0.92740219 (a 0.00381923
cohort composition change), not a timing result. The generation ledger client_wall_s is unchanged.

### C6. Versioned CANCELLED / FAIL statuses (do not launder)

v1.5 FINAL_ACCEPTANCE snapshot (copied in F): gate_counts = 11 PASS / 5 FAIL / 1 PASS_WITH_SCOPE /
1 CANCELLED_BY_USER. FAIL: VAE_NUMERICS_PASS, INT8_NUMERICS_PASS, FORCED_REPLAY_PASS,
WSB_1920_PASS, SELECTED_960_PASS. Q3O_FULL_PASS = CANCELLED_BY_USER (in_scope=false; Q3O 0/384,
never zero-filled; do not claim five-metric WildSongBench). These v1.5 statuses are historical and
retained; v1.6 gates are PENDING until new evidence. F10 data repair changes no gate verdict.

### C7. Formal vs diagnostic separation

Formal = the four metrics PER, SongBench, MuQ-MuLan, AllMusicCaps; candidate denominator 384x4=1536;
selected denominator 192x4=768. Q3O has 0 rows and is CANCELLED_BY_USER. Diagnostic / exploratory
arms (truncation/empty anomaly audit, sensitivity runs, F04 supplementary paired validation,
F07/F10 ablation, fixed-latent VAE timing) are reported separately and may not be pooled into or
substitute for the formal numbers. Formal PER is native only; fallback PER is a historical
diagnostic reference. Say "four-metric", never "full five-metric WildSongBench".

### C8. F02 top-1 tie ordering: "first top1 divergence step 210" is a historical top_rows artifact

Lead v1.6 F02 tie audit (F/analysis/f02_v16/top1_tie_audit.json, sha256
a7bb8d03597d218f2373ab26a32060ac0297ba6dfff8394206de9735b930aef2) recomputed strict canonical
np.argmax on the same 9,435 B0/B1 logits: B0 strict top1 agreement 0.9774244833 (213/9435
mismatches), first strict mismatch step 728; B1 strict top1 agreement 1.0 (0/9435).
The old v1.5 "first top1 divergence step 210" and top1 agreement 0.961738 (361/9435) come from
stored top_rows produced by tie-prone argpartition ordering. Reference and candidate top1 max logit values are numerically equal in
5,601/9,435 B0 steps (59.36%), with 105 strict argmax mismatches having equal max values; at the
reported step-210 example, both canonical np.argmax values are 91 (the max logit 22.0 is tied at
indices 91 and 96750, so this is not a mismatch). Use strict argmax numbers (728, 0.977424,
213/9435) as the current interpretation; retain 210/0.961738 as the historical top_rows-based value.
This tie-ordering interpretation correction does NOT change any F10 cohort number.

## 8. Reproduction

System Python 3.12.3 (WSL Ubuntu 24.04); no numpy or GPU needed.

    cd F
    python3 scripts/v16_f10_repair_winner_changes.py
    python3 scripts/v16_f10_rtf_recompute.py
    python3 scripts/v16_independent_recompute.py
    python3 tests/test_v16_f10_metrics.py -v
    python3 scripts/v16_f10_build_summary.py

or: bash scripts/v16_f10_run_all.sh
The run_all driver uses the pre-repair backups in analysis/f10_v16/ (materialised from the v1.5
copies) and is idempotent. Scripts check the expected source sha256 and fail loudly if inputs move.

## 9. Files

Root (repaired):
- F/winner_changes.csv (repaired; 192 rows)
- F/RTF_FULL_384.csv (repaired; 384 rows; 20 columns incl. 3 cohort flags)

This report and F10 data:
- F/V16_F10_REPORT.md (this file)
- F/analysis/f10_v16/F10_V16_SUMMARY.json (headline + full counts + hashes)
- F/analysis/f10_v16/CORRECTIONS_V16.json (C1-C8 machine-readable)
- F/analysis/f10_v16/F10_V16_MANIFEST.json (27-file sha256 manifest)
- F/analysis/f10_v16/winner_changes_repair_audit.json
- F/analysis/f10_v16/winner_changes_field_diff.csv (189 cells)
- F/analysis/f10_v16/winner_flips_v16.csv (55 flips)
- F/analysis/f10_v16/winner_changes_v16.csv
- F/analysis/f10_v16/winner_changes_pre_repair_v15.csv (backup, sha b3aaf4...)
- F/analysis/f10_v16/RTF_COHORTS.json, RTF_COHORTS.csv
- F/analysis/f10_v16/RTF_REPAIR_AUDIT.json
- F/analysis/f10_v16/RTF_FULL_384_pre_repair_v15.csv (backup, sha 88fe4a...)
- F/analysis/f10_v16/INDEPENDENT_RECOMPUTE_V16.json
- F/analysis/f10_v16/test_v16_f10_metrics.log

Code and tests:
- F/scripts/v16_f10_metrics_lib.py (shared pure selection/RTF functions)
- F/scripts/v16_f10_repair_winner_changes.py
- F/scripts/v16_f10_rtf_recompute.py
- F/scripts/v16_independent_recompute.py (second independent validator)
- F/scripts/v16_f10_build_summary.py
- F/scripts/v16_f10_run_all.sh
- F/tests/test_v16_f10_metrics.py
- F/tests/fixtures/f10_v16/{mini_candidate_scores_fallback.csv, mini_candidate_scores_native.csv,
  mini_expected_winners.csv, mini_rtf_fixture.json}

## 10. Limitations / unresolved

- winner_v13_w7900d is carried forward from v1.5 (no v13 W7900D candidate-score ledger in F);
  it is not recomputed. All other winner columns are derived from source candidate tables.
- selected_v16_final equals selected_v15_native because no accepted v1.6 production change exists
  at this snapshot; re-run the RTF script if F03/F09 changes production or candidate scores.
- F/MANIFEST_SHA256.txt and PUBLICATION_MANIFEST.json are inherited v1.5-path manifests and do not
  contain the new v1.6 F10 files or the two repaired hashes; lead/F12 must rebuild manifests.
  (The old hashes b3aaf4... and 88fe4a... are superseded by 8682739d... and 66f6e386...)
- F10 did not run a GPU experiment and did not re-time anything. RTF comes from the frozen single-run
  v1.4/v1.5 generation ledger (one row per slot); no CI is attached to these descriptive RTF values.
- Four-metric scope only; Q3O remains CANCELLED_BY_USER; inherited FAILs remain FAIL.
- The repair changes only F/winner_changes.csv and F/RTF_FULL_384.csv (plus new F10 files).
  Downstream text that quoted the old fallback PER cells or the old RTF selected column must be
  refreshed by its owner (F11/lead), not by F10.
