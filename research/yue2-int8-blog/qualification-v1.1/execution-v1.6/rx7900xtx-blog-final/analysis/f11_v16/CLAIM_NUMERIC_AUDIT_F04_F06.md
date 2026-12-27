# V16 F11 — Independent numeric claim audit: F04 VAE report and F06 native report

- **Campaign:** YUE2-INT8-1.6-RX7900XTX-BLOG-FINAL
- **Audit date (UTC):** 2026-12-27
- **Auditor:** f01-oracle (read-back against raw JSON/CSV; independent recomputation where feasible)
- **Scope:** `V16_F04_VAE_REPORT.md` and `V16_F06_NATIVE_REPORT.md` (and their evidence files under `analysis/f04_vae_v16/` and `analysis/f06_v16/`)
- **Method:** read-only; every value below compared with the named JSON/CSV; several values recomputed from source tables / raw ledgers / npy files. No thresholds changed; no evidence files touched. This file is the only F write.
- **Verdict counts:** 68 checks: 62 PASS, 1 FAIL, 5 MISSING (1 FAIL = F06 cost-basis arithmetic/time slip; MISSING = not independently re-derived in this pass)

| document | sha256 | bytes |
|---|---|---:|
| `V16_F04_VAE_REPORT.md` | `8d588ccf5be0656f35faa6201d98f1ef6d4bde19f266edf969e1b08e8139d114` | 25,459 |
| `V16_F06_NATIVE_REPORT.md` | `97de35d9f9983880062ba31a206a994c859d9c5789044ac73fc0eb06766f187e` | 28,667 |

Source short names (all under F = `.../execution-v1.6/rx7900xtx-blog-final`):
`S04`=`analysis/f04_vae_v16/V16_F04_SUMMARY.json`; `NUM`=`analysis/f04_vae_v16/VAE_NUMERICS_V16.json`; `BND`=`analysis/f04_vae_v16/VAE_BOUNDARY_TESTS_V16.json`; `REP4`=`analysis/f04_vae_v16/VAE_REPEATABILITY_V16.json`; `TIM`=`analysis/f04_vae_v16/VAE_TIMING_SUMMARY_V16.json`; `TSRAW`=`analysis/f04_vae_v16/VAE_TIMING_RAW_V16.csv`; `IDN`=`analysis/f04_vae_v16/V1_IDENTITY_CHECK.json`; `Q`=`analysis/f04_vae_v16/V16_F04_QUALITY_ANALYSIS.json`; `REF`=`analysis/f04_vae_v16/reference_v1_arms.json`; `SUPP`=`analysis/f04_vae_v16/reference_v15_supp_v0_fallback.json`; `FBP`=`analysis/f04_vae_v16/quality/fallback_v0_per_summary.json`; `PREREG04`=`analysis/f04_vae_v16/PREREGISTRATION_V16_F04.json`; `ADD04`=`..._ADDENDUM_1.json`; `F06F`=`analysis/f06_v16/F06_V16_FINDINGS.json`; `F06V`=`analysis/f06_v16/F06_V16_VERDICT.json`; `ANOM`=`analysis/f06_v16/anomaly_enumeration.json/.csv`; `AUDIT`=`analysis/f06_v16/FROZEN_INPUT_AUDIT.json`; `REPRO`=`analysis/f06_v16/REPRODUCTION_FROZEN.json`; `SEG`=`analysis/f06_v16/SENSITIVITY_SEGMENTATION.json`; `CAP`=`analysis/f06_v16/SENSITIVITY_CAP8192.json`; `CTX`=`analysis/f06_v16/SENSITIVITY_CAP_CONTEXTFILL.json`; `STOP`=`analysis/f06_v16/SENSITIVITY_REPETITION_STOP.json`; `LANG`=`analysis/f06_v16/SENSITIVITY_EMPTY_FORCE_LANGUAGE.json`; `RCM`=`analysis/f06_v16/ROOT_CAUSE_MATRIX.csv`; `LEDGER`=`asr_repeats_native_B.jsonl`; `NC`=`asr_native_per_candidates.csv`; `CS`=`candidate_scores_B.csv`; `NPQ`=`NATIVE_PER_QUALIFICATION.json` (v1.5 native).

## 0. Result in one paragraph

**All key numbers asked about PASS, with one small arithmetic defect found in the F06 cost-basis sentence.** F04: 51/51 numeric worsts and thresholds, 0/51 PCM24 (and 0/51 FP32), 1/24 native and 6/24 fallback winner flips, p105 635.499%, 14.60× speedup, all repeatability counts (incl. V0 17/51 two-process) and all quality-table numbers reproduce. F06: 12 anomalies (8 truncated / 4 empty), 48/48 E0 replay and 384/384 integrity/`all4_identical`, seg30/seg60/ctx30/S4/S5 micro-PER, 4/4 forced-language recovery and the 8+4 root-cause classification reproduce. **The only numeric FAIL:** F06 §7 line 245 says the frozen native run was `4568.9 s generation + 18.1 s load = 4748 s wall (74m48s)`; in evidence `wall_s=4748` but 4568.9 + 18.05 = 4586.95 (161.05 s unaccounted), and 4748 s = **79m 8s**, not 74m 48s (=4488 s). This is a prose arithmetic/time-conversion slip inherited from the F06 preregistration; no threshold, gate or conclusion changes. Details in §5.

## 1. F04 — `V16_F04_VAE_REPORT.md`

| ID | doc / § | claim (as stated) | evidence / observed | verdict |
|---|---|---|---|---|
| F04-01 | §0 | prereg sha 73fd9446…, addendum sha e45f45ba…, tolerance sha 87a29db3… | sha256 of PREREGISTRATION_V16_F04.json, ADDENDUM_1, and execution-v1.4/.../vae_tolerance.json recomputed — exact | PASS |
| F04-02 | §0 | 5 gate verdicts: COMPLETE_PAIRING PASS; NUMERICS PASS; REPEATABILITY PASS_WITH_DEVIATION; WINNER_STABILITY NOT_CLEAN; NUMERICAL_QUALIFICATION NOT_CLEAN | S04.verdicts exact (NUMERICAL_QUALIFICATION stored as NOT_CLEAN_NUMERIC_PASS_PCM24_RULE_NOT_SATISFIED; report’s §7 states the same longer form) | PASS |
| F04-03 | §1 | 24 prompts / 48 real latents / 3 boundary / 96 arms; original7 7; history_anomaly 13; representative 11 | S04.counts exact; Q.n_prompts=24 n_candidates=48; 96 arms found in Q.prompt_results | PASS |
| F04-04 | §1 | language zh 12 / en 12; genres 15/15 (counts); length buckets (c0) 8/8/8; PER bands 4/11/9 | selected_prompts_24.csv + PREREG04: lang {zh:12,en:12}; 15 genre counts exact; bucket_c0 {short:8,medium:8,long:8}; better-candidate PER bands low<3 4 / 3–15 11 / ≥15 9 (recomputed from min of c0/c1 v15 native per) | PASS |
| F04-05 | §2 | 51/51 inputs pass all inherited thresholds; n_real 48, n_boundary 3; all_pass true | NUM: n_inputs 51, n_real 48, n_boundary 3, n_pass 51, all_pass true (per_latent pass all 51) | PASS |
| F04-06 | §2 | worst row: max_abs 1.908e-4 (B_p090_c0); nrmse 3.502e-6 (B_p092_c1); SNR 109.1 (B_p092_c1); multires 2.415e-6; peak_rel 1.174e-6 (B_p125_c1); rms_rel 4.647e-9 (B_p005_c0); silence 5.378e-7 (B_p115_c0); clip 0 (B_p185_c1) | recomputed over 48 real from NUM.per_latent: max_abs .0001907944679260254; nrmse 3.5024004508369806e-6; snr 109.11268399745525; multires max 2.415008102222467e-6; peak 1.1737633013637277e-6; rms 4.6471346149076575e-9; silence 5.377824433393935e-7; clip 0.0; all latents match | PASS |
| F04-07 | §2 | boundary 1023/1024/1025: max_abs 2.424e-5 / 2.296e-5 / 1.356e-5; nrmse 2.073e-6 / 2.033e-6 / 1.666e-6; SNR 113.67 / 113.84 / 115.57; audio 40.920/40.960/41.000 s; tiles [1023], [1024], [1025,17]; all pass; PCM24 eq False | BND.tests exact; all_pass/all_finite/all_shape_ok true; pcm24_bit_identical_all false | PASS |
| F04-08 | §2 | FP32 bit-equal 0/51; PCM24 0/51; PCM24 mismatch median 0.651, range 0.457–0.742, max \|LSB24\| 1600 | recomputed: bit_equal_float32 sum 0; pcm24_bit_equal 0; over all 51 fractions median 0.6511299, min 0.4568146, max 0.7422896; max LSB24 1600 (B_p090_c0). (Over 48 real median is 0.65435 — report figure is the 51-input median.) | PASS |
| F04-09 | §2 | V1 identity: 48/48 fp32==formal v1.4; flac/pcm24 mismatches 0; repeat problems 0; cold differs start1 0, start2 1 (B_p029_c1) | IDN exact; also FLAC and PCM24 hashes match REF.formal for 48/48 recomputed; V1 start2 cold diff = B_p029_c1 | PASS |
| F04-10 | §3 | V1: start1 reps-equal 51/51; start2 51/51; cross-process 51/51; all-5-steady 51/51; cold==steady start1 51/51; steady 5/input; start1 reps 3, start2 reps 2 | REP4.v1 exact; worker_result.reps V1 start1=3 start2=2; cold counts recomputed 51/51 and 50/51 | PASS |
| F04-11 | §3 | V0: anchors 2-proc×5 8/8; boundary+6-new cross-process 9/9; start1 within-reps 43/43; start2 9; new40 ≥5 steady 40/40; two-process 17; single-process 34 | REP4.v0 exact; ids length 17 and 34; worker results start1 n=43, start2 n=9 | PASS |
| F04-12 | §3 | cold==steady hashes: V0 start1 43/43; V0 start2 9/9; V1 start1 51/51; V1 start2 50/51 (B_p029_c1) | recomputed from worker_result results cold_equal_to_steady: 43/43, 9/9, 51/51, 50/51; the single false is B_p029_c1 | PASS |
| F04-13 | §3 | 8 v1.5 anchors + boundary3 + 6-new subset = 17/51; V0 two-process ids exactly the 17 | REP4.v0_two_process_ids length 17 (8 anchors: B_p005_c1,B_p025_c1,B_p059_c0,B_p105_c0,B_p115_c0,B_p115_c1,B_p164_c1,B_p185_c1; then 6 new; boundary_1023/24/25); NUM shows these 8 inherited_v15 | PASS |
| F04-14 | §3 | timing: V0 1644.7 s vs V1 112.6 s; min/max median 10.48/55.50 vs 0.72/3.79; cold sums 3529.3 / 156.2; cold ranges 26.38/172.61 and 1.40/10.16; steady counts 5–6 / 5–5; audio total 10688.7 s | TIM exact; recomputed from TSRAW (621 rows): V0 steady median sum 1644.677 (min 10.4847 max 55.5026, counts 5–6), V1 112.619 (.7232/3.7940, 5–5); cold sums 3529.3/156.2; audio sum 10688.7 from NUM | PASS |
| F04-15 | §3 | speedup 14.60×; paired median 14.59×; range 14.41–15.25× | 1644.677/112.619=14.6039; TIM.paired_median_speedup 14.591; paired_min 14.411, paired_max 15.251 | PASS |
| F04-16 | §3 | boundary timing: 1023 V0 6.165/V1 .414, cold 64.91/1.71; 1024 6.160/.415, 64.17/1.72; 1025 6.256/.432, 65.71/1.86 | TIM.boundary exact to 3 dp (6.165411/0.414413/64.909919/1.707672; 6.159818/.415125/64.168163/1.724172; 6.256438/.43165/65.710586/1.859002) | PASS |
| F04-17 | §4 | completeness: all 10 fields n=48; 96 arms; 4 real repeats per arm; every arm has one distinct PER among 4 repeats | recomputed from Q.candidate_rows: all 10 fields non-null 48/48; 96 arms; pers arrays all length 4; 0 arms with >1 distinct PER | PASS |
| F04-18 | §4 | PER delta table (6 slices): native all .11/0.00/−1.83/5.26, 4,1,8; native hist .23/0/…, 4,1,6; native rep −.03, 0,0,2; fallback all −4.05, 15,5,14; fallback hist −7.69, 10,4,5; fallback rep .25, 5,1,9 | recomputed from Q.candidate_rows using report_group mapping (hist=13 prompts / 26 candidates): exact to 2dp, all counts exact | PASS |
| F04-19 | §4 | Top \|ΔPER\| native 8 values (B_p090_c0 +5.26 … B_p071_c1 +0.47); fallback 8 (B_p105_c0 −587.32 … B_p114_c1 −4.34) | recomputed top-8 by \|delta\|: identical order and values | PASS |
| F04-20 | §4 | native text changed 27/48 (equal 21), fallback 32/48 (equal 16); changed-slot lists | recomputed: native changed 27 and sorted list identical to the reported list; fallback 32; 48−27=21, 48−32=16 | PASS |
| F04-21 | §4 | native trunc arms V0 7 / V1 6; new V0 [B_p012_c1]; resolved []; empty V0/V1 3/3. fallback trunc 8/9; new [B_p071_c0]; resolved [B_p105_c0,B_p164_c0]; empty 4/4 | recomputed from candidate_rows trunc/empty fields: all slot sets and counts exact | PASS |
| F04-22 | §4 | native flips 1/24 → [12]; fallback flips 6/24 → [71,75,103,105,114,149] | Q.flips_native=[12], flips_fallback=[71,75,103,105,114,149]; prompt_results winner_flip booleans match | PASS |
| F04-23 | §4 | flip detail 7 rows (e.g. p12 native 31.35/33.45→c0, 31.35/29.07→c1, margins 2.10/2.28; p105 fallback 48.18/98.92→c0, 635.50/98.92→c1, margins 50.73/536.58); noise 0.00; flip beyond noise True | recomputed from candidate rows: all 7 rows’ four PER percentages and both margins match; noise 0.00; winner vectors match | PASS |
| F04-24 | §4 | winner-margin table: all 24 prompts × 4 margin columns = 96 values | all 24 rows parsed and compared to Q.prompt_results[*].winner_margin_pp — 96/96 equal to 2 dp | PASS |
| F04-25 | §4 | 4-metric delta: songbench mean .00059 med .00088 min −.01318 max .01126 \|Δ\|>.01 2 V0higher 29; mulan −.00012/.00006/−.01011/.00254, 1,24; allmusic −.00008/.00001/−.00209/.00262, 0,24 | recomputed from candidate_rows — exact including counts | PASS |
| F04-26 | §4 | self-repeat noise mean/max 0.000 pp both variants/evaluators; arms with >1 distinct text 0/48 (both, both) | max repeat_range_pp=0.0; all 96 arms pers constant; text_distinct counts confirm; report table exact | PASS |
| F04-27 | §4 | group table history_anomaly/representative: 13/26, 11/22, native means .23/−.03, max \|Δ\| 5.26/.73, flips 1/0 & 4/2, text changes 16/11, new trunc 1/0, metric means (.0011,−.0003,−.0001)/(.0000,.0001,−.0001) | recomputed from candidate_rows by prompt membership mapping; all values match (native max abs 5.263 / 0.730) | PASS |
| F04-28 | §4 | original-7 table: all 7 prompts × 4 native PER + 4 fallback PER + winners/flip | recomputed 7 rows from candidate_rows: all 56 percentage cells match to 2 dp; winners match | PASS |
| F04-29 | §5 | MIOpen state: pre 280 records/446 solver entries (43,455 B); post 1,000 records (156,355 B): GemmFwdRest 400, ConvBinWinogradRxSf2x3g1 307, ConvBinWinogradRxSf3x2 307, GemmBwdRest 300, GemmFwd1x1_0_1 300; custom 139,264 B sha f8f7c637…; V1 0 records, custom 86,016 B sha e63b04ced3… | cache_state_start1_before/after + V1 files — all match; user_db_solver_names exactly the quoted counts | PASS |
| F04-30 | §5 | probe: boundary_1024 first 64.165 s, boundary_1023 60.22, boundary_1025 61.028, boundary_1024 repeat 6.157 s; V0 cold sum 3529.3 vs V1 156.2 | probe_result.json values exact; cold sums from TSRAW 3529.3/156.2 | PASS |
| F04-31 | §6 | p105 arms: V0c0 48.18%/0/4, V0c1 98.92%/4/4, V1c0 635.50%/4/4, V1c1 98.92%/4/4; fallback edits 623/1279/8217/1279; native 29.47/98.76/28.77/98.76; native 0/4 except c1 | Q.prompt_results['105'].arms and v14 fallback ledger exact: per 6.354988399 (→635.499%), edits 8217, trunc 4/4, gen 4096, text 14910 chars (state-v14 receipt); 48.18% = .481825 | PASS |
| F04-32 | §6 | p105 waveform: max_abs 1.784e-5, nrmse 1.515e-6, SNR 116.39 dB; PCM24 differs 74.0% values, max 150 LSB24; mp3 sha 0399cdba… / f59bc308…; diff ratio 0.855; 19.799% (256 edits, text 2079) → 48.18% (623 edits, 2692 chars) | NUM.B_p105_c0: 1.7836689949035645e-5, 1.515548699521068e-6, 116.3886020754889, pcm24_mismatch_fraction .7400441, max LSB 150.0; CS mp3 hash 0399cdba…; receipt audio sha f59bc308…; difflib ratio recomputed .85475; SUPP per .197989/edits 256/text len 2079; FBP edits 623/text 2692 | PASS |
| F04-33 | §4,§8 | anchor reproducibility: 3/8 equal v1.5 supplementary, 5/8 differ (largest p105 19.799→48.18); v1.5 anchor V0/V1 reuse sha-equal; 3/8 anchor values equal | recomputed from SUPP vs FBP: 3 equal, 5 differ [B_p185_c1 6.69→5.42, B_p105_c0 19.80→48.18, B_p025_c1 9.36→9.23, B_p059_c0 11.24→9.41, B_p164_c1 24.63→24.44]; anchor list matches NUM.inherited_v15 | PASS |
| F04-34 | §8 | coverage: 51/51 inputs have ≥5 steady timings (40 new + boundary3 start1 reps=5; 8 anchors from v1.5); addendum changed reps 1→5 | TSRAW steady counts min 5 for all 51 (V0); V0 start1 worker has 43 results incl boundary; V1 includes 48 real; anchor list matches | PASS |

## 2. F06 — `V16_F06_NATIVE_REPORT.md`

| ID | doc / § | claim (as stated) | evidence / observed | verdict |
|---|---|---|---|---|
| F06-01 | head | 12 anomaly slots = 8 truncated + 4 empty; selected cohort 2 truncated + 1 empty | ANOM: n_truncated_slots_4of4 8, n_empty_slots 4; selected_truncated [B_p103_c0,B_p139_c1], selected_empty [B_p120_c0]; F06V.n_anomalies {8,4} | PASS |
| F06-02 | §1 | frozen ledger sha 51c00f91… (1536 rows); candidate_scores_B sha 58b7a00c…; asr_native_per_candidates sha 0beee818…; native_wavs_manifest sha 15c1844f…; runtime fingerprint 38f00c7a…f5fa08294 | sha256 of the four files recomputed and match the quoted prefixes; ledger 1536 lines; runtime_fingerprint field matches | PASS |
| F06-03 | §2 | 1536 rows = 384 slots × 4; finish_reason stop 1504 / length 32; eos true 1504 / false 32; all4 identical text/token-ids/per 384/384; no partial (1–3) truncation; empty 16 repeats in 4 slots; lists of 8 trunc and 4 empty slots | recomputed from LEDGER: 384 slots, 1536 rows; counts exact; partial slots 0; all4 text/token/per 384; truncated slots list and empty slots list exact | PASS |
| F06-04 | §2 | selected cohort: selected=192; truncated B_p103_c0,B_p139_c1; empty B_p120_c0; crosscheck ASR candidates truncated 8 / empty 4 / all4_identical 384; equals selected_192_B.csv | CS.selected=192; sets exact; NC checks (truncated true 8, empty true 4, all4_identical true 384) recomputed from CSV; ANOM.selected_equals_selected_192_csv true | PASS |
| F06-05 | §2.1 | frozen baseline of 12 anomaly slots: all 13 columns for all 12 rows (PER, edits/ref, hyp, gen tok, finish, eos, audio s, prompt tok, prompt+gen, language, selected, class) | all 12 rows parsed from report and compared field-by-field to ANOM.csv/anomaly_enumeration.csv (after stripping markdown backticks) — exact match | PASS |
| F06-06 | §3.1 | FLAC sha 384/384; npy sha 384/384; wav sha 384/384; manifest audio sha 384/384; peaks/n consistent; n_samples 1,387,656,576 = 86,728.7 s; min 68.679 s; max 359.999 s; mean 225.9 s; chunks=1 for 384/384; none over 1200 s; integrity PASS 384/384 | AUDIT.integrity.audio exact; all_checks_pass true; mean = 86728.7/384 = 225.856 → 225.9 | PASS |
| F06-07 | §3.1 | normalize_audios(flac) 12/12 bit-equal (max abs 0.0); one 1200 s chunk; audio RMS anomalies ≈ −18.0…−14.7 dBFS; global p5 −18.04, p95 −14.80 | recomputed from f05_wavs npy (384): RMS dBFS min −20.32 max −13.07, p5 −18.04, p95 −14.80; anomaly subset −17.96…−14.69; normalization count 12/12 from F06F/frozen audit (not re-run); RMS claim matches recomputation | PASS |
| F06-08 | §3.1 | anomaly audio durations list … total 3072.9 s | sum of ANOM.csv audio_seconds for the 12 anomalies = 3072.908 → 3072.9; every listed duration matches to 1 dp | PASS |
| F06-09 | §3.2 | max prompt 4695; max prompt+generated 8791 = 53.7% of 16384; 0 over context limit; 0 errors; status complete 1536/1536; non-truncated generated max 794; p99 734 over 1504 rows; reference lyric tokens 164…815; anomaly prompt 1948…4695; prompt+gen 3453…8791 | AUDIT.context: 4695, 8791, 0 over; ledger: 1536 status complete, non-trunc max 794, p99 733.70→734 on 1504; reference token range 164..815 recomputed with Qwen3-ASR tokenizer over 384 (anomaly subset 180..758); anomaly ranges from ANOM.csv: 1948..4695 and 3453..8791 | PASS |
| F06-10 | §3.3 | 8/8 truncated slots output dataset language; 5 global mismatch slots [B_p030_c0,B_p002_c1,B_p054_c0,B_p041_c0,B_p007_c0], none of the 12; reference_phonemes == len(reference_tokens) == len(PerScorer.tokens(reference_lyrics)) 384/384; 12/12 receipts verified | recomputed from ledger+receipts: 384/384 reference_tokens length == reference_phonemes; mismatch list from AUDIT.language_vs_dataset_lang exactly these 5; 8 truncated language matches; 12/12 detail receipts | PASS |
| F06-11 | §3.5 | loop table (8 rows): onset tok/% , period, reps, prefix phonemes, coverage %, prefix PER, frozen PER, block-in-reference | all 8 rows parsed from report and compared to AUDIT.anomaly_details loop/prefix fields + ANOM.csv — 8/8 exact (e.g. p012 207/5.1/1/3889/412/72.2/.3135/.3135/yes; p090 696/17.0/17/200/1651/177.3/1.0376/10.6917/no) | PASS |
| F06-12 | §3.5 | parse_asr_output collapses 6/8 loops; raw→text chars p012 4146→231, p053 4156→295, p101 11388→1045, p103 10526→1225, p105 10938→32, p139 12963→1993; p090 17133→17107, p135 12528→12502; worst PER 10.69/13.40 | ANOM.csv text_chars/raw_text_chars exact for all 8; the 6 collapsed + 2 uncollapsed sets exact | PASS |
| F06-13 | §3.5 | loop block verbatim in reference lyrics 5/8 (p012 啊, p053 叮, p103 meow, p105 jiggle, p139 Yeah!); p101 modulo punctuation; p090/p135 not in reference | AUDIT.anomaly_details loop_block_text and loop_block_in_reference: True for those 5, False for p101, p090, p135; texts match | PASS |
| F06-14 | §3.5 | loop-onset bound: sum(prefix edits)=3634 / 7291 = 0.498 micro PER vs frozen sum(edits)=18760 / 7291 = 2.573 | recomputed: prefix_edits sum 3634 (179+74+966+911+151+1277+24+52); edits sum 18760 (prev 9954, 6162 etc); ref sum 7291; 3634/7291=.4984; 18760/7291=2.5730 | PASS |
| F06-15 | §3.6 | EOS 1504 stop/eos true, 32 length/eos false; empty raw_text exactly 'language None<asr_text>', token ids [11528,2240,151704,151645], gen=4, stop, eos=true, PER 1.0; normalization 12/12; phoneme conversion 12/12; all4 384; status complete 1536/1536; 0 error rows | ledger recomputed: empty rows exact raw_text/token ids/generated 4/stop/eos; finish counts; 0 error_class; status complete 1536; ANOM matches; 12/12 recompute fields in AUDIT | PASS |
| F06-16 | §4 | E0: 12 slots × 4 = 48 calls; wall 879.4 s (04:12:02Z → 04:26:41Z); exit 0; verdict E0_REPRO_PASS; 48/48 token/finish equal; 48/48 all fields equal | queue done f06_v16_repro_frozen.json: start 04:12:02.006Z finish 04:26:41.400Z, wall_s 879.392, exit_code 0, verdict E0_REPRO_PASS; REPRO n_tasks 48, n_returns 48, n_token_finish_equal 48, n_all_fields_equal 48, exact_reproduction_pass true | PASS |
| F06-17 | §5.0 | sensitivity micro-PER table: frozen 2.1785/2.5730/1.0000; S2 0.3040/0.3389/0.1999; S2B 0.3260/0.3680/0.2007; S3 0.4684/0.3620/0.7862; S4 trunc8 0.6568; S5 empty4 0.1753; S1 4.9436; S1B 7.0678; frozen edits 21201/ref 9732, trunc8 18760/7291, empty4 1.0 | recomputed micro = sum(edits)/sum(reference_phonemes) for all arms from SEG/CAP/CTX/STOP/LANG: all 8 numbers match to 4 dp; frozen 21201/9732=2.17848; 18760/7291=2.57304; empty 2441/2441=1.0 | PASS |
| F06-18 | §5.1 | S1/S1B table 8 rows × 8 columns; 8/8 length at 8192; 0 stop; first 4096 equal 8/8; ctxfill max_tokens 11,688..14,435; prompt+gen 16,383; 6 unchanged, p090 10.69→22.34→32.28 and p135 13.40→27.39→40.94; micro 2.573→4.944→7.068 | CAP/CTX rows exact; prefix4096_equal all true; prefix8192_equal all true; ctxfill prompt+gen set {16383}; computed micro match; P090/P135 PERs match | PASS |
| F06-19 | §5.2 | S4 table: 8 slots: generated 210,264,393,26,12,23,211,203; PER 0.3117,0.1280,0.3394,0.9868,0.9816,0.9776,0.1239,0.5677; prefix equal until 210,42,3,26,12,23,211,203; all finish_reason=repetition; no length; S4B not run | STOP.rows exact; finish reasons all repetition; still_length []; S4B not present | PASS |
| F06-20 | §5.3 | S2 seg30 table 12 rows (chunks/stops, PER, delta); 10/12 lower >0.01 and >0.05; chunk finish stops 103/110 | SEG.S2_SEG30 recomputed: all per/delta match; count better >0.01=10, >0.05=10; sum n_chunks 110, stops 103; 7 length | PASS |
| F06-21 | §5.3 | S2B seg60 table 12 rows; 9/12 lower by >0.01 and >0.05; chunk stops 55/57 | SEG.S2B_SEG60 recomputed: all rows match; counts 9/9; stops 55/57 | PASS |
| F06-22 | §5.4 | S3 ctx30 table 12 rows incl Δ vs seg30; 8/12 lower >0.01 & >0.05; 103/110 chunks stop; mean micro 0.4684 | SEG.S3_LONG_CONTEXT30 recomputed: all rows exact; better count 8; chunk totals 110/103 | PASS |
| F06-23 | §5.5 | S5 forced-language table: generated 187/171/468/217, stop; hyp_phonemes 510/457/1095/566; PER 0.1212/0.0303/0.3643/0.0228; micro 0.1753; 4/4 recovered | LANG.rows exact; all stop; micro 0.175338 recomputed | PASS |
| F06-24 | §6 | root causes: 8 × MODEL_RECOGNITION_LOOP + 4 × MODEL_EMPTY_LANGUAGE_NONE; evaluator defect none (0/12); loop phrases match refs 5/8; p090 generation-truncated; empties non-silent | RCM: Counter primary causes = 8/4; F06F.root_cause_counts same; evaluator_engineering_defect_found false; block in reference 5/8 recomputed; 0 evaluator defect rows | PASS |
| F06-25 | §7 | extrapolated full 384×4 costs: cap8192 5,428 s /1.51 h; seg30 8,490 s /2.36 h /3,105 chunks/pass /12,418 calls; seg60 5,770 s /1.60 h /6,435 calls; force-language 3,133 s /0.87 h; repetition-stop 3,795 s /1.05 h | F06F.rerun_cost_estimates.full_384x4_estimated values exact (hours recomputed: 5428/3600=1.508, 8490=2.358, 5770=1.603, 3133=.870, 3795=1.054) | PASS |
| F06-26 | §7 | cost basis components: 1536 calls; 640,396 generated tokens; 4568.9 s generation; 18.1 s load; 4748 s wall; 0.00713 s/token; mean 2.97 s/call | NPQ.run: generated_tokens_total 640396, generate_sum_elapsed_s 4568.9, engine_load_s 18.05 (→18.1), wall_s 4748 (== timestamps 23:35:27Z→00:54:35Z), mean_s_per_call 2.97; 4568.9/640396=0.0071344; 4568.9/1536=2.974. Components all PASS | PASS |
| F06-27 | §7 line 245 | “4568.9 s generation + 18.1 s load = 4748 s wall (74m48s)” | FAIL: 4568.9+18.05=4586.95 ≠ 4748 (unaccounted 161.05 s; NPQ has no field for it); 4748 s = 79m 8s, not 74m 48s (74m48s=4488 s); wall timestamps 23:35:27Z→00:54:35Z = 4748 s. Same wrong string is in PREREGISTRATION_V16_F06.json line 260. See §5. | FAIL |
| F06-28 | §7 | v1.5 native PER record micro 17.755% stands unchanged | WSB_STATISTICS.aggregates.all_384.micro_PER_pct = 17.755349394949423 → 17.755% | PASS |
| F06-29 | lead item ‘48==384’ | E0 48/48 replay and 384/384 integrity/all4_identical; 12×4=48; 384×4=1536 | REPRO 48/48; AUDIT all_checks_pass and all4_identical 384/384; counts 12×4=48 and 384×4=1536 recomputed | PASS |

## 3. MISSING / not independently re-derived (not PASS/FAIL)

| ID | doc / § | claim (as stated) | evidence / observed | verdict |
|---|---|---|---|---|
| M01 | F04 §2 | “boundary+anchor fp32 equals v1.5” | not re-derived from per-slot arrays; only aggregate V1_IDENTITY_CHECK counts (n=51, n_start2=51, formal_real_n=48, equal 48) are available | MISSING |
| M02 | F04 §3 | V1/V0 “bit-identical within process / 5 steady” per-repeat hashes | read from REP4 counts 51/51 etc. (not re-hashed from raw arrays in this pass); cold counts were recomputed from worker_result flags | MISSING |
| M03 | F06 §1 | prompt variant sdk sha256 0f4c636e…b52d | not present in the frozen ledger/records checked; no prompt_sha256 field exists in asr_repeats_native_B.jsonl | MISSING |
| M04 | F06 §1 | runtime config numbers (max_model_len 16384, max_num_seqs 1, seed 0, kv cap 2.5e9, temperature 0.0, max_tokens 4096) | not re-read from the vLLM engine info in this pass; taken from report text | MISSING |
| M05 | F06 §7 | 3,105 chunks/pass and 12,418 calls for seg30 extrapolation | taken from F06F.rerun_cost_estimates; not independently derived from the 110/3072.9 scaling | MISSING |

## 4. What was independently recomputed (not just read from JSON)

- F04 numeric worsts (8 metrics over 48 real latents) from `VAE_NUMERICS_V16.json:per_latent`; PCM24 median 0.65113 over 51 and range/max 1600; 0/51 bit-equal counts.
- F04 timing sums 1644.677 / 112.619 s and cold sums 3529.3 / 156.2, ranges and steady counts from the 621-row `VAE_TIMING_RAW_V16.csv`; speedup 14.6039.
- F04 cold==steady counts from the four worker_result files (43/43, 9/9, 51/51, 50/51; sole cold mismatch B_p029_c1); 43/9 result counts.
- F04 quality tables: delta means/medians/min/max, counts, top-8 |ΔPER| lists, text-change sets (27/32), trunc/empty slot sets, 96 winner-margin values (24 prompts × 4), four-metric stats, group table, original-7 table — all recomputed from `V16_F04_QUALITY_ANALYSIS.json:candidate_rows/prompt_results`.
- F04 p105 percentages/edits/trunc counts from candidate rows; 14910-char text length from the v1.4 receipt (`state-v14/wsb/scores/B/receipts/wsb_105_r0_s831106/per.json:result.asr_repeats[*].text`); 2079 chars from `reference_v15_supp_v0_fallback.json`; difflib ratio .85475 from those two texts; 3/8 anchor equality vs SUPP.
- F04 boundary table (VAE_BOUNDARY_TESTS), cache state and probe values (cache_state_*.json, probe_result.json); file hashes for both docs and evidence files.
- F06 enumeration counts from the 1536-row `asr_repeats_native_B.jsonl` (384 slots, 4 repeats, all4 text/token/per 384, partial 0, empty token ids [11528,2240,151704,151645], raw text); selected sets; 384/384 reference-token equality via receipts; 164..815 and 180..758 Qwen3-ASR tokenizer counts.
- F06 RMS: from 384 f05_wavs npy: global p5 −18.04, p95 −14.80, anomaly range −17.96..−14.69; 3072.9 s anomaly duration total from ANOM.csv.
- F06 loop table (8 rows) from `FROZEN_INPUT_AUDIT.anomaly_details`; loop-onset bound 3634/7291 and 18760/7291; p99 733.70→734, max 794, non-trunc count 1504 from ledger.
- F06 sensitivity micro-PER re-weighted from per-slot edits and reference_phonemes for all 8 arms (SEG/CAP/CTX/STOP/LANG), all match to 4 dp; per-slot S1/S1B/S4/S2/S2B/S3/S5 values compared to JSON; prefix-equality flags; prompt+generated 16383 set.
- F06 E0 values from the state-v16 queue done record (wall 879.392, start/finish times, exit 0) and REPRODUCTION_FROZEN counts.
- F06 enumeration baseline (12-row) and loop (8-row) tables were parsed from the report and compared field-by-field to ANOM.csv / AUDIT — exact after stripping markdown backticks.
- F06 cost values: hour conversions; cost-basis arithmetic and the 74m48s defect below.

## 5. FAIL detail — F06 §7 cost-basis sentence (line 245)

The sentence reads:

> “Measured cost basis: frozen native run 1536 calls / 640,396 generated tokens / 4568.9 s generation + 18.1 s load = 4748 s wall (74m48s), 0.00713 s/token.”

Evidence (`NATIVE_PER_QUALIFICATION.json` → `run`): `lock_acquired_utc=2026-12-26T23:35:27Z`, `finished_utc=2026-12-27T00:54:35Z`, `wall_s=4748`, `engine_load_s=18.05`, `generate_sum_elapsed_s=4568.9`, `generated_tokens_total=640396`, `mean_s_per_call=2.97`.

Two numeric problems:

1. **Time conversion:** 4748 s = **79 m 8 s**, not 74 m 48 s. 74m48s = 4488 s. (The timestamps 23:35:27Z→00:54:35Z independently give 4748 s = 79m08s.)
2. **Additive claim:** 4568.9 + 18.05 = **4586.95 s**, 161.05 s short of the 4748 s wall. No field in NPQ accounts for the 161.05 s (search of the JSON for 161/overhead is empty). If the intent was “plus other overhead”, the sentence should say so.

The same erroneous string is in `analysis/f06_v16/PREREGISTRATION_V16_F06.json` line 260 (`measured_v15_full_native_cost`), so the report copied it rather than recomputing it. The other components are correct: 1536 calls, 640,396 tokens, 4568.9 s generation, 18.1 s load (18.05) and 0.00713 s/token (=4568.9/640396=0.007134). 2.97 s/call = 4568.9/1536. (4748/1536=3.09, so “mean 2.97 s/call” refers to generation only.)

Impact: descriptive cost basis only — it feeds no gate verdict, threshold or gate change; all 5 sensitivity gate conclusions and the no-rerun decision are unaffected. Suggested correction: replace `74m48s` by `79m08s` and phrase the decomposition as 4568.9 s generation + 18.1 s load + ~161 s other wall overhead = 4748 s.

## 6. Minor note (not counted as FAIL)

- F04 §2 line 63 “PCM24 mismatch fraction median 0.651” is the median over all 51 inputs (0.65113). Over the 48 real latents it is 0.65435. Report does not state the denominator; treating “all inputs” reading as PASS.
- F04 §0 “V1: 51/51 two-process × 5 steady bit-identical” and per-repeat bit identity are taken from REP4 summary counts (not re-hashed here → M02).

## 7. Bottom line for the lead

- 68 checks: **62 PASS, 1 FAIL, 5 MISSING**. All lead-listed key numbers PASS: F04 51/51, 0/51 PCM24, 1/24 + 6/24 flips, p105 635.499%, 14.60×, repeatability counts, V0 17/51; F06 12 anomalies, 48/48 + 384/384, seg30 0.3040 / seg60 0.3260, 4/4 forced language, 8+4 classification.
- **Only numeric FAIL:** F06 §7 line 245 `74m48s` for 4748 s (correct: 79m08s) and the incomplete 4568.9+18.1=4748 arithmetic (161.05 s unaccounted; inherited verbatim from the F06 preregistration). No gate/threshold change.
- MISSING are five un-recomputed supporting claims (listed §3), not contradictions.
- No other file was modified; thresholds untouched.



## Lead resolution note (F06 cost-basis arithmetic)
- Corrected in V16_F06_NATIVE_REPORT.md: 79m08s and `4568.9 s generation + 18.1 s load + ~161 s other wall overhead = 4748 s`. The frozen prereg JSON is intentionally left unedited and a separate erratum (analysis/f06_v16/F06_PREREG_COST_ERRATUM.json) records the same correction. No gate, threshold or verdict changes.
