# F04 v1.6 — Complete VAE V0/V1 pairing, numerics, repeatability and quality (RX 7900 XTX, gfx1100)

- Generated: `2026-12-27T11:23:23Z`; campaign `YUE2-INT8-1.6-RX7900XTX-BLOG-FINAL`; owner `f04-vae` (task-2).
- Prereg: `analysis/f04_vae_v16/PREREGISTRATION_V16_F04.json` sha256 `73fd9446b22abe652e242474364f501c4364f7b35a9156de717b9ae1036462e5` (frozen 2026-12-27T04:10:01Z).
- Addendum 1: `analysis/f04_vae_v16/PREREGISTRATION_V16_F04_ADDENDUM_1.json` sha256 `e45f45ba82d1913de570c06a68260a49f1deb08fd8ebacd849837bd2da293b88` (V0 start1 reps 1→5).
- Inherited tolerance: `/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.4/rx7900xtx-wsl2-int8-only/environment/vae_tolerance.json` sha256 `87a29db336fdf9ff64fa7aa378e602582d808b8f6a863f0cfbd19b7045563cc7` — verbatim, unchanged.

## 0. Verdict (honest; a 0 exit code is not a PASS)

| gate | verdict | basis |
|---|---|---|
| **VAE_COMPLETE_PAIRING** | **PASS** | 24/24 prompts ≡ 96/96 arms complete: fallback PER 48/48 (4 real repeats), native PER 48/48 (4 real repeats), SongBench 48/48, MuQ-MuLan 48/48, AllMusicCaps 48/48; 48 real + boundary3 latents decoded; all original 7 complete (both evaluators, all 4 arms) |
| **VAE_NUMERICS** | **PASS** | 51/51 inputs pass every inherited threshold: worst max_abs 1.908e-4 ≤ 5e-4; nrmse 3.502e-6 ≤ 1e-5; SNR 109.11 dB ≥ 80; multires_logmag 2.415e-6 ≤ 1e-4; peak_rel 1.174e-6; rms_rel 4.647e-9; silence_diff 5.378e-7; clip_diff 0; boundary 1023/1024/1025 pass |
| **VAE_REPEATABILITY** | **PASS_WITH_DEVIATION** | V1: 51/51 two-process × 5 steady bit-identical; V0: 51/51 have ≥5 steady timings, all bit-identical within process; V0 two-process evidence only 17/51 (8 v1.5 anchors + boundary3 + 6-new subset) → 34/51 single-process V0: unresolved deviation, no full compliance claimed |
| **VAE_WINNER_STABILITY** | **NOT_CLEAN** | native: 1/24 winner flip (prompt 12; new 4/4 truncation B_p012_c1); fallback: 6/24 flips (71,75,103,105,114,149); new fallback truncation B_p071_c0; within-audio self-repeat noise is 0 → flips are beyond noise |
| **VAE_NUMERICAL_QUALIFICATION** | **NOT_CLEAN** | numeric thresholds PASS but PCM24 is not bit-identical (0/51); the fixed-evaluator paired validation shows a new truncation anomaly and a native winner flip → the inherited `pcm24_rule` no-winner-flip clause is NOT cleanly satisfied |

**Bottom line.** v1.5's incomplete pairing is fixed: 24 prompts × 2 candidates × 2 variants (96 arms) are fully paired and evaluated with both evaluators and all four metrics, and the inherited numeric tolerances pass 51/51. The strict PCM24 rule is however NOT cleanly satisfied: native winner flips for prompt 12 driven by a new 4/4 truncation on V0-c1 (B_p012_c1), and the historical fallback evaluator shows 6/24 flips plus non-deterministic anchor PER values (p105 c0 19.799% vs 48.18% on identical audio). V0 two-process repeatability is only partial (17/51). The v1.6 native path itself (V1) is identity-proven bit-identical to the v1.4 formal audio; the numerics and timing results support the same 14.6× steady-state speedup with unchanged thresholds.

## 1. Frozen selection — 24 prompts / 48 real latents

Selected only from pre-v1.6 evidence (v1.4 fallback, v1.5 native, F06 flags, evaluation_targets metadata), frozen before any v1.6 V0/V1 decode. Groups:

| group | n prompts | prompts |
|---|---|---|
| original7 (required by task) | 7 | [5, 25, 59, 105, 115, 164, 185] |
| anomaly_extra | 10 | [12, 53, 75, 90, 103, 114, 120, 125, 135, 171] |
| representative_extra | 7 | [16, 29, 71, 74, 92, 106, 149] |
| **reporting: history_anomaly** | 13 | [5, 12, 53, 75, 90, 103, 105, 114, 120, 125, 135, 164, 171] |
| **reporting: representative** | 11 | [16, 25, 29, 59, 71, 74, 92, 106, 115, 149, 185] |

Coverage: language {'zh': 12, 'en': 12}; genres 15/15 ({'ballad': 1, 'blues': 1, 'cinematic_soundtrack': 1, 'classical': 3, 'country': 2, 'disco': 3, 'electronic_dance': 1, 'folk_traditional': 2, 'hiphop': 2, 'jazz': 2, 'latin_world': 2, 'metal': 1, 'pop': 1, 'reggae': 1, 'rock': 1}); length buckets (c0) {'short': 8, 'medium': 8, 'long': 8}; PER bands {'low_lt3': 4, 'mid_3to15': 11, 'high_ge15': 9} (v1.5 native).

`selected_prompts_24.csv` has the per-prompt metadata, flags, v1.4 fallback PER and v1.5 native PER. `latents_manifest.jsonl` lists all 51 inputs (48 real + boundary 1023/1024/1025) with sha256. Same latent bytes are used for V0 and V1.

## 2. VAE numerics — V1 vs V0 on same latent bytes (51 inputs)

- Thresholds inherited verbatim: `vae_tolerance.json` sha256 `87a29db336fdf9ff64fa7aa378e602582d808b8f6a863f0cfbd19b7045563cc7`.
- **51/51 inputs pass** all threshold checks (n_real=48, n_boundary=3); all_pass=True.

| metric | op | threshold | worst (48 real) | latent |
|---|---|---|---|---|
| max_abs_error | ≤ | 0.0005 | 0.0001908 | B_p090_c0 |
| nrmse | ≤ | 1e-05 | 3.502e-06 | B_p092_c1 |
| snr_db | ≥ | 80 | 109.1 | B_p092_c1 |
| multires_logmag_nrmse | ≤ | 0.0001 | 2.415e-06 | B_p092_c1 |
| peak_relative_diff | ≤ | 0.0001 | 1.174e-06 | B_p125_c1 |
| rms_relative_diff | ≤ | 0.0001 | 4.647e-09 | B_p005_c0 |
| silence_fraction_abs_diff | ≤ | 0.0001 | 5.378e-07 | B_p115_c0 |
| clip_fraction_abs_diff | ≤ | 0.0001 | 0 | B_p185_c1 |

Boundary validation (1023/1024/1025, prefix crops of `real_en_short_1717f`, same bytes as v1.5 boundary latents):

| frames | tiles | tile input lengths | audio s | max_abs | nrmse | SNR dB | pass | PCM24 eq |
|---|---|---|---|---|---|---|---|---|
| 1023 | 1 | [1023] | 40.920 | 2.424e-05 | 2.073e-06 | 113.67 | True | False |
| 1024 | 1 | [1024] | 40.960 | 2.296e-05 | 2.033e-06 | 113.84 | True | False |
| 1025 | 2 | [1025, 17] | 41.000 | 1.356e-05 | 1.666e-06 | 115.57 | True | False |

Boundary all_pass=True, all_finite=True, all_shape_ok=True, pcm24_bit_identical_all=False.

- FP32 bit-equal V0==V1: 0/51; PCM24 bit-equal: 0/51; all finite/shape pass.
- PCM24 mismatch fraction median 0.651, range 0.457-0.742; max |LSB24| diff 1600.

- V1 identity: interleaved fp32 == formal v1.4 float32 48/48; flac/pcm24 mismatches 0; repeat problems 0; V1 start1 cold differs from steady: 0; start2 cold differs: 1.

## 3. Repeatability and timing

| check | result |
|---|---|
| V1: 51 inputs in 2 independent processes (start1 reps=3, start2 reps=2) | start1 within-reps equal 51/51; start2 51/51; cross-process equal 51/51; all 5 steady equal 51/51; cold==steady start1 51/51, start2 50/51 (B_p029_c1) |
| V0: 5 steady per input (start1; 40 new + boundary3); 8 anchors from v1.5 | new40 with >=5 steady 40/40; start1 within-reps equal 43/43; anchors v1.5 2-proc x5 equal 8/8 |
| V0: second independent process | boundary3 + 6-new repeat subset cross-process equal 9/9 |
| V0 two-process coverage | 17/51 inputs; single-process V0 = 34/51 (unresolved deviation) |
| cold == steady hashes | V0 start1 43/43; V0 start2 9/9; V1 start1 51/51; V1 start2 50/51 (B_p029_c1) |

**Timing (48 real latents, sum of per-latent steady medians):** V0 1644.7 s vs V1 112.6 s → **speedup 14.60×** (paired median 14.59×, range 14.41-15.25×). Audio total 10688.7 s.

| variant | sum steady median s (48 real) | min / max median s | sum cold first-call s | min / max cold s | steady counts per input |
|---|---|---|---|---|---|
| V0 | 1644.7 | 10.48 / 55.50 | 3529.3 | 26.38 / 172.61 | 5-6 |
| V1 | 112.6 | 0.72 / 3.79 | 156.2 | 1.40 / 10.16 | 5-5 |

V0 steady medians for the 40 new inputs come from the v1.6 start1 5-rep run; the 8 inherited anchors use the v1.5 2-process x (3+2) medians; V1 uses v1.6 start1(3)+start2(2). Per-latent raw timings are in `VAE_TIMING_RAW_V16.csv`.

Boundary timing: boundary_1023: V0 6.165s / V1 0.414s, cold 64.91/1.71s; boundary_1024: V0 6.160s / V1 0.415s, cold 64.17/1.72s; boundary_1025: V0 6.256s / V1 0.432s, cold 65.71/1.86s.

## 4. Quality — complete 4-arm evaluation (24 prompts × {c0,c1} × {V0,V1})

**Design.** Every prompt has four arms: V0-c0, V0-c1, V1-c0, V1-c1. Every arm gets (A) historical Transformers fallback PER (4 real ASR repeats), (B) formal Native ROCm vLLM PER (4 real ASR repeats), and SongBench, MuQ-MuLan, AllMusicCaps. V1 audio is byte-identical to the frozen v1.4 formal candidate audio (proof below), so the frozen v1.4 fallback PER / four-metric ledger and v1.5 native PER ledger are the V1 arm values. All 48 V0 arms are newly evaluated (fallback PER, native PER, 3 metrics).

**V1 identity proof.** 48/48 V1 decodes reproduce the formal v1.4 audio: FLAC sha256, PCM24 sha256, and interleaved-float32 sha256 all equal; boundary+anchor fp32 equals v1.5. (see V1_IDENTITY_CHECK.json) → reuse of frozen V1 scores is identity-proven, not caching.

**Completeness.**

| cell | n / 48 |
|---|---|
| native_v0_per | 48 |
| native_v1_per | 48 |
| fallback_v0_per | 48 |
| fallback_v1_per | 48 |
| songbench_v0 | 48 |
| songbench_v1 | 48 |
| mulan_v0 | 48 |
| mulan_v1 | 48 |
| allmusiccaps_v0 | 48 |
| allmusiccaps_v1 | 48 |

All 24 prompts x 4 arms = 96 arms complete: `VAE_COMPLETE_PAIRING` = PASS.

**Per-candidate PER delta (V0 minus V1, percentage points; positive = V0 worse).**

| slice | n | mean | median | min | max | |Δ|>1pp | |Δ|>5pp | V0 worse |
|---|---|---|---|---|---|---|---|---|
| native all | 48 | 0.11 | 0.00 | -1.83 | 5.26 | 4 | 1 | 8 |
| native history_anomaly | 26 | 0.23 | 0.00 | -1.83 | 5.26 | 4 | 1 | 6 |
| native representative | 22 | -0.03 | 0.00 | -0.73 | 0.47 | 0 | 0 | 2 |
| fallback all | 48 | -4.05 | 0.00 | -587.32 | 401.05 | 15 | 5 | 14 |
| fallback history_anomaly | 26 | -7.69 | 0.00 | -587.32 | 401.05 | 10 | 4 | 5 |
| fallback representative | 22 | 0.25 | 0.00 | -4.60 | 9.49 | 5 | 1 | 9 |

Top |ΔPER| native: B_p090_c0 +5.26pp, B_p012_c1 +4.38pp, B_p090_c1 -1.83pp, B_p164_c0 -1.30pp, B_p029_c0 -0.73pp, B_p105_c0 +0.70pp, B_p005_c0 -0.65pp, B_p071_c1 +0.47pp
Top |ΔPER| fallback: B_p105_c0 -587.32pp, B_p103_c1 +401.05pp, B_p164_c0 -19.99pp, B_p114_c0 +9.57pp, B_p025_c0 +9.49pp, B_p075_c1 +4.85pp, B_p106_c1 -4.60pp, B_p114_c1 -4.34pp

**ASR text changes (selected repeat text, V0 vs V1, same evaluator).**

- native: selected text equal 21/48; changed slots (27): ['B_p005_c0', 'B_p025_c0', 'B_p025_c1', 'B_p105_c0', 'B_p164_c0', 'B_p164_c1', 'B_p012_c1', 'B_p053_c0', 'B_p053_c1', 'B_p075_c0', 'B_p075_c1', 'B_p090_c0', 'B_p090_c1', 'B_p103_c0', 'B_p114_c1', 'B_p125_c0', 'B_p135_c1', 'B_p171_c0', 'B_p016_c0', 'B_p016_c1', 'B_p029_c0', 'B_p029_c1', 'B_p071_c0', 'B_p071_c1', 'B_p092_c0', 'B_p106_c0', 'B_p149_c0']
- fallback: selected text equal 16/48; changed slots (32): ['B_p005_c1', 'B_p025_c0', 'B_p059_c0', 'B_p059_c1', 'B_p105_c0', 'B_p164_c0', 'B_p164_c1', 'B_p185_c0', 'B_p185_c1', 'B_p012_c0', 'B_p012_c1', 'B_p053_c1', 'B_p075_c0', 'B_p075_c1', 'B_p090_c0', 'B_p103_c1', 'B_p114_c0', 'B_p114_c1', 'B_p125_c0', 'B_p171_c0', 'B_p171_c1', 'B_p016_c0', 'B_p016_c1', 'B_p029_c0', 'B_p029_c1', 'B_p071_c0', 'B_p071_c1', 'B_p074_c0', 'B_p106_c0', 'B_p106_c1', 'B_p149_c0', 'B_p149_c1']

**Truncation / empty.**

- native: arms with any truncated repeat — V0 7, V1 6; new on V0 ['B_p012_c1']; resolved on V0 []; arms with empty — V0 3, V1 3.
- fallback: arms with any truncated repeat — V0 8, V1 9; new on V0 ['B_p071_c0']; resolved on V0 ['B_p105_c0', 'B_p164_c0']; arms with empty — V0 4, V1 4.

**Winner flips and winner margins.** Winner = candidate minimizing the frozen tuple `(PER, edits, |hyp−ref|, candidate_index)`.

- **native: 1/24 winner flips** → prompts [12]
- **fallback: 6/24 winner flips** → prompts [71, 75, 103, 105, 114, 149]

| evaluator | prompt | group | V0 c0 / c1 % | V0 winner | V1 c0 / c1 % | V1 winner | margin V0 pp | margin V1 pp | noise max pp | flip beyond noise? |
|---|---|---|---|---|---|---|---|---|---|---|
| native | 12 | hist | 31.35 / 33.45 | c0 | 31.35 / 29.07 | c1 | 2.10 | 2.28 | 0.00 | True |
| fallback | 71 | rep | 48.58 / 50.00 | c0 | 52.12 / 50.47 | c1 | 1.42 | 1.65 | 0.00 | True |
| fallback | 75 | hist | 34.47 / 35.26 | c0 | 35.91 / 30.41 | c1 | 0.79 | 5.50 | 0.00 | True |
| fallback | 103 | hist | 100.00 / 484.63 | c0 | 100.00 / 83.57 | c1 | 384.63 | 16.43 | 0.00 | True |
| fallback | 105 | hist | 48.18 / 98.92 | c0 | 635.50 / 98.92 | c1 | 50.73 | 536.58 | 0.00 | True |
| fallback | 114 | hist | 21.35 / 15.22 | c1 | 11.78 / 19.56 | c0 | 6.13 | 7.78 | 0.00 | True |
| fallback | 149 | rep | 17.98 / 16.67 | c1 | 15.79 / 16.84 | c0 | 1.31 | 1.05 | 0.00 | True |

Winner margins for all 24 prompts (same evaluator):

| prompt | group | native margin V0 | native margin V1 | fallback margin V0 | fallback margin V1 |
|---|---|---|---|---|---|
| 5 | hist | 2.34 | 1.69 | 5.85 | 5.85 |
| 12 | hist | 2.10 | 2.28 | 4.55 | 6.66 |
| 16 | rep | 2.08 | 2.22 | 4.31 | 4.86 |
| 25 | rep | 0.13 | 0.13 | 11.92 | 2.44 |
| 29 | rep | 0.80 | 1.31 | 6.20 | 5.26 |
| 53 | hist | 0.19 | 0.74 | 78.48 | 77.92 |
| 59 | rep | 0.76 | 0.76 | 3.68 | 3.46 |
| 71 | rep | 7.08 | 7.55 | 1.42 | 1.65 |
| 74 | rep | 0.00 | 0.00 | 4.78 | 4.13 |
| 75 | hist | 2.88 | 3.28 | 0.79 | 5.50 |
| 90 | hist | 1034.69 | 1027.60 | 643.93 | 642.86 |
| 92 | rep | 0.53 | 0.18 | 1.78 | 1.78 |
| 103 | hist | 26.02 | 25.76 | 384.63 | 16.43 |
| 105 | hist | 69.30 | 69.99 | 50.73 | 536.58 |
| 106 | rep | 10.80 | 10.80 | 20.13 | 15.40 |
| 114 | hist | 9.09 | 9.37 | 6.13 | 7.78 |
| 115 | rep | 30.58 | 30.58 | 31.96 | 31.96 |
| 120 | hist | 0.00 | 0.00 | 0.00 | 0.00 |
| 125 | hist | 77.19 | 77.61 | 60.93 | 60.40 |
| 135 | hist | 1336.52 | 1336.09 | 1.30 | 1.30 |
| 149 | rep | 1.92 | 1.66 | 1.31 | 1.05 |
| 164 | hist | 17.88 | 19.06 | 18.69 | 38.61 |
| 171 | hist | 121.47 | 121.63 | 122.41 | 123.67 |
| 185 | rep | 2.53 | 2.53 | 0.00 | 0.18 |

**4-metric differences (V0 minus V1 per candidate; SongBench Global Avg, MuQ-MuLan, AllMusicCaps).**

| metric | n | mean Δ | median Δ | min Δ | max Δ | |Δ|>0.01 | V0 higher |
|---|---|---|---|---|---|---|---|
| songbench | 48 | 0.00059 | 0.00088 | -0.01318 | 0.01126 | 2 | 29 |
| mulan | 48 | -0.00012 | 0.00006 | -0.01011 | 0.00254 | 1 | 24 |
| allmusiccaps | 48 | -0.00008 | 0.00001 | -0.00209 | 0.00262 | 0 | 24 |

**V0/V1 self-repeat noise (within-arm, 4 ASR repeats).**

- native: per-range pp V0 mean 0.000 max 0.000; V1 mean 0.000 max 0.000; arms with >1 distinct text V0 0/48, V1 0/48.
- fallback: per-range pp V0 mean 0.000 max 0.000; V1 mean 0.000 max 0.000; arms with >1 distinct text V0 0/48, V1 0/48.

**History-anomaly vs representative groups (reported separately).**

| group | prompts | candidates | native mean Δ | native max |Δ| | native flips | fallback flips | text changes (native) | new trunc (native) | songbench mean Δ | mulan mean Δ | allmusiccaps mean Δ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| history_anomaly | 13 | 26 | 0.23 | 5.26 | 1 | 4 | 16 | 1 | 0.0011 | -0.0003 | -0.0001 |
| representative | 11 | 22 | -0.03 | 0.73 | 0 | 2 | 11 | 0 | 0.0000 | 0.0001 | -0.0001 |

**Original 7 prompts: complete 4-arm table (native PER %, fallback PER %), winner.**

| prompt | V0-c0 native | V0-c1 native | V1-c0 native | V1-c1 native | V0 winner | V1 winner | flip | V0-c0 fb | V0-c1 fb | V1-c0 fb | V1-c1 fb |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 5 | 3.64 | 5.98 | 4.29 | 5.98 | c0 | c0 | False | 8.32 | 14.17 | 8.32 | 14.17 |
| 25 | 7.69 | 7.82 | 7.69 | 7.82 | c0 | c0 | False | 21.15 | 9.23 | 11.67 | 9.23 |
| 59 | 1.73 | 0.97 | 1.73 | 0.97 | c1 | c1 | False | 9.41 | 5.73 | 9.30 | 5.84 |
| 105 | 29.47 | 98.76 | 28.77 | 98.76 | c0 | c0 | False | 48.18 | 98.92 | 635.50 | 98.92 |
| 115 | 39.39 | 8.82 | 39.39 | 8.82 | c1 | c1 | False | 41.60 | 9.64 | 41.60 | 9.64 |
| 164 | 29.08 | 11.20 | 30.38 | 11.32 | c1 | c1 | False | 43.13 | 24.44 | 63.12 | 24.50 |
| 185 | 0.72 | 3.25 | 0.72 | 3.25 | c0 | c0 | False | 5.42 | 5.42 | 5.24 | 5.42 |

## 5. MIOpen solver / kernel / cache state (recorded)

- V0 (MIOPEN_FIND_MODE unset → default find; isolated find-db `F/analysis/f04_vae_v16/miopen_cache_v0`): before start1 280 user_db records / 446 solver entries (43,455 B); after start1 1,000 records (156,355 B): GemmFwdRest 400, ConvBinWinogradRxSf2x3g1 307, ConvBinWinogradRxSf3x2 307, GemmBwdRest 300, GemmFwd1x1_0_1 300. Custom kernel cache 139,264 B sha f8f7c637… (unchanged).
- V1 (MIOPEN_FIND_MODE=FAST, formal v1.4 cache): 0 user_db records (FAST heuristics, no find search); custom cache 86,016 B sha e63b04ced3… before/after both starts.
- Pre-prereg probe (v1.5 boundary latent, inherited V0 find-db): boundary_1024 first call 64.165 s, boundary_1023 60.22 s, boundary_1025 61.028 s, then boundary_1024 repeat 6.157 s → the default-find cost repeats in every new process; the inherited cache does not remove the first-call find. This is why V0 cold sum is 3529.3 s vs V1 156.2 s (sum first calls over 48 real latents).
- Actual per-launch convolution solver names are not traced driver-level; the recorded user_db contains the candidate solver lists/timings and the cache state. No claim is made beyond this recorded state.

## 6. B_p105_c0 RCA — historical 635.499% vs V0 19.799%

| arm | fallback PER | fallback edits | fallback trunc | native PER | native edits | native trunc |
|---|---|---|---|---|---|---|
| V0_c0 | 48.18% | 623 | 0/4 | 29.47% | 381 | 0/4 |
| V0_c1 | 98.92% | 1279 | 4/4 | 98.76% | 1277 | 4/4 |
| V1_c0 | 635.50% | 8217 | 4/4 | 28.77% | 372 | 0/4 |
| V1_c1 | 98.92% | 1279 | 4/4 | 98.76% | 1277 | 4/4 |

- **Waveform** (B_p105_c0 ↔ v1.5 latent real_en_medium_3862f): max_abs 1.784e-5, nrmse 1.515e-6, SNR 116.39 dB; FP32 not bit-equal; PCM24 differs in 74.0% values, max 150 LSB24. So the V0 waveform is numerically almost identical but PCM24 is not bit-identical.
- **Transcode**: v1.4 formal mp3 sha `0399cdba…`, V0 mp3 sha `f59bc308…` (different source audio → different mp3). Same frozen ffmpeg (libmp3lame 192k) path for both.
- **ASR truncation is the dominant driver**: v1.4 fallback V1-c0 = 4/4 repeats truncated at 4096 tokens (edits 8217, 14910 chars) → 635.499%; V0-c0 fallback = 0/4 truncated → 48.18%. Under the formal native evaluator V1-c0 was already 28.77% with 0/4 truncation (734 tokens) and V0-c0 is 29.47% (0/4) → the 635.499% truncation outlier is fallback-path only and is not reproduced natively.
- **ASR numeric sensitivity**: same V0 audio, same mp3 sha, same frozen fallback config: v1.5 supplementary obtained 19.799% (256 edits, text 2079 chars) but the v1.6 rerun gives 48.18% (623 edits, 2692 chars), 4/4 repeats identical within each run. Texts share the same opening and diverge later (difflib ratio 0.855). So the exact 19.799% is not a stable anchor; the non-truncated fallback PER itself varies with run/batch composition.
- **Evaluator environment / back-end**: on the same V0-c0 audio fallback gives 48.18% and native gives 29.47% — the two backends are not interchangeable; they must not be mixed.
- **Cross-version mixing**: 635.499% is v1.4 fallback + 4/4 truncation; 28.77% is v1.5 native; 19.799% is v1.5-supplementary fallback; 48.18% is v1.6 fallback. Comparing 635.499% with native values is not a like-for-like quality change.
- Under native: winner unchanged (c0 in both V1 28.77 vs 98.76 and V0 29.47 vs 98.76; margin ~69.3/70.0 pp). Under fallback only, p105 flips c1→c0: V1 635.50/98.92 → c1; V0 48.18/98.92 → c0 (margin 50.7 pp V0, 536.6 pp V1).
- Verdict for p105: the 635.499% historical PER is a 4/4-truncation fallback outlier, resolved by the V0 audio under fallback; the residual non-truncated fallback PER is unstable (19.799% vs 48.18% on identical audio), so no stable quality claim can be attached to it. Under the formal native evaluator there is no p105 anomaly and no flip (28.77% V1 → 29.47% V0, +0.70 pp).

## 7. Winner stability — strict PCM24-rule evaluation

- Numeric thresholds PASS 51/51, but PCM24 is not bit-identical (0/51). The inherited `pcm24_rule` therefore requires the fixed-evaluator paired validation to show no additional anomaly or winner flip beyond V0 repeat noise.
- Self-repeat noise (within-audio, 4 ASR repeats): 0.000 pp in every V0 and V1 arm (all 4 repeats text-identical), so any flip is beyond repeat noise.
- **Native (formal) evaluator: 1/24 winner flip — prompt 12.** V0-c0 31.35% / V0-c1 33.45% → c0; V1-c0 31.35% / V1-c1 29.07% → c1; margins 2.10 / 2.28 pp. Cause: V0-c1 has a new 4/4 4096-token truncation (V0 33.45%, trunc 4/4; V1 29.07%, 0/4). New truncation on V0: `B_p012_c1`. → additional anomaly + winner flip; **no-winner-flip clause NOT satisfied**.
- **Fallback evaluator: 6/24 winner flips — prompts 71, 75, 103, 105, 114, 149.** Details in the table in §4. New fallback truncation on V0: B_p071_c0 (48.58%, 4/4; V1 52.12%, 0/4). Resolved: B_p105_c0, B_p164_c0. Fallback shifts are dominated by the known v1.4-fallback numeric instability (see p105 RCA and anchor shifts).
- 4-metric differences are tiny: SongBench mean Δ 0.00059 (max |Δ| 0.0132), MuQ-MuLan mean −0.00012 (max 0.0101), AllMusicCaps mean −0.00008 (max 0.0026).
- **VAE_WINNER_STABILITY = NOT_CLEAN; VAE_NUMERICAL_QUALIFICATION = NOT_CLEAN (numeric PASS; PCM24 rule not cleanly satisfied).**

## 8. Deviations, incidents, remaining gaps

- **V0 two-process repeatability is partial (unresolved deviation).** 17/51 inputs have V0 evidence from two independent processes: 8 inherited v1.5 anchors (2 procs × 5 steady), boundary 1023/1024/1025 and a 6-new-latent repeat subset (v1.6 start2). The other 34/51 new V0 inputs are single-process (5 steady timings in one process). Literal all-input two-independent-process requirement is NOT claimed for V0; V1 is 51/51 two-process × 5 steady. (PREREGISTRATION_V16_F04_ADDENDUM_1.json.)
- **V0 timing coverage**: 51/51 inputs have >=5 steady timings (40 new + boundary3 in v1.6 start1 with reps=5; 8 anchors from v1.5 2-proc × (3+2)); boundary3 also have one extra start2 rep. Addendum 1 changed V0 start1 reps 1→5 before any v1.6 decode; cost +94 min.
- **Inherited anchors**: 8 v1.5 real latents (B_p115_c1, B_p115_c0, B_p185_c1, B_p105_c0, B_p025_c1, B_p005_c1, B_p059_c0, B_p164_c1) reuse the v1.5 V0/V1 outputs after sha256 equality was verified; V1 was re-decoded in v1.6 and matches (48/48 formal).
- **V1 cold-vs-steady**: start1 51/51 equal; start2 50/51 (B_p029_c1 cold hash differs from steady, as in v1.5 behavior); steady reps and across-process hashes are equal 51/51.
- **Incidents**: (1) 06:00–06:07Z host disk-full → WSL I/O errors; WSL restarted, f04_vae_v1_pair INTERRUPTED after start1 (51/51) and partial start2; start2 was retried (f04_vae_v1_s2_retry, 508 s, exit 0). (2) f04_vae_fallback_per hit its 3600 s timeout at 10:22:30Z with 24/48 slots checkpointed; the queue timeout killed only the bash wrapper so the probe remained alive and raced the resume job — orphan pid 43293 was killed; f04_vae_fallback_per_r2 (priority 901, timeout 7200) resumed from the checkpoint and completed all 48. Batch grouping stayed contiguous groups of 8 in manifest order (chunks 1–3 original, 4–6 resumed). (3) f04_vae_native_per exit_code=1 is a wrapper bug: the final `tail | cut` pipeline returns 1 under pipefail after all three phases printed rc=0; outputs are complete (192 rows, 0 missing). No scientific data lost in any incident.
- **Fallback PER is not deterministic across batch composition/runs** on identical audio: 3/8 anchor values equal v1.5 supplementary, 5/8 differ (largest B_p105_c0 19.799% → 48.18%). Reported as ASR numeric sensitivity; all V0 fallback numbers are from the single frozen v1.6 run (chunks of 8 in manifest order).
- Not measured/re-used only: WDDM shared memory was not re-sampled in v1.6 (v1.5 evidence stands); no driver-level per-launch solver trace; V1 fallback was not independently re-scored (frozen v1.4 fallback ledger used after byte identity proof); V2 (tile batching) out of scope; default (non-legacy) VAE out of scope.
- What remains unmeasured to fully satisfy the literal two-process requirement: a second independent V0 process over the remaining 34 new latents (est. +75–90 min; not run — explicitly excluded by lead addendum-1 decision).

## 9. Evidence index

All under `F/analysis/f04_vae_v16/` unless noted:

- `PREREGISTRATION_V16_F04.json`, `PREREGISTRATION_V16_F04_ADDENDUM_1.json`
- `latents_manifest.jsonl` (51 inputs + sha256), `latents_manifest_48.jsonl`, `latents_manifest_v0_s1.jsonl`, `latents_manifest_v0_repeat.jsonl`, `latents/`, `reference_v1_arms.json`, `reference_v15_supp_v0_fallback.json`, `selected_prompts_24.csv`
- `VAE_NUMERICS_V16.json`, `VAE_TIMING_RAW_V16.csv`, `VAE_TIMING_SUMMARY_V16.json`, `VAE_REPEATABILITY_V16.json`, `VAE_BOUNDARY_TESTS_V16.json`, `V1_IDENTITY_CHECK.json`, `V16_F04_QUALITY_ANALYSIS.json`, `V16_F04_SUMMARY.json`
- runs: `runs/V1/start1|start2/worker_result.json` (+npy/flac), `runs/V0/start1|start2/worker_result.json`, cache_state*.json, worker.log; probe: `probe_v0_cache/probe_result.json`
- quality: `quality/fallback_v0_per.json` + `fallback_v0_per_summary.json`, `fallback_v0_records.json`, `fallback_v0_audio/`, `native_v0_per_repeats.jsonl`, `native_v0_raw_gen.jsonl`, `native_v0_wav_manifest.json`, `native_v0_engine_info.json`, `metrics_v0/{songbench,mulan,allmusiccaps}.jsonl` + receipts, `quality/logs/`
- scripts: `F/scripts/v16_vae_*` (worker, run wrappers, cache snapshot, fallback/native PER, metrics, analyze, summarize, quality analyze, identity check, report generator); also `v15_analyze_vae.py` (unchanged metric code imported)
- report: `F/V16_F04_VAE_REPORT.md`
