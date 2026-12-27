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

