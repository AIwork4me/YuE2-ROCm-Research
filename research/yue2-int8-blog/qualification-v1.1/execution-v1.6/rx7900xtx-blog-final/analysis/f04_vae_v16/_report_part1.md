# F04 v1.6 — Complete VAE V0/V1 pairing, numerics, repeatability and quality (RX 7900 XTX, gfx1100)

- Generated: `2026-12-27T11:23:23Z`; campaign `YUE2-INT8-1.6-RX7900XTX-BLOG-FINAL`; owner `f04-vae` (task-2).
- Prereg: `analysis/f04_vae_v16/PREREGISTRATION_V16_F04.json` sha256 `73fd9446b22abe652e242474364f501c4364f7b35a9156de717b9ae1036462e5` (frozen 2026-12-27T04:10:01Z).
- Addendum 1: `analysis/f04_vae_v16/PREREGISTRATION_V16_F04_ADDENDUM_1.json` sha256 `e45f45ba82d1913de570c06a68260a49f1deb08fd8ebacd849837bd2da293b88` (V0 start1 reps 1→5).
- Inherited tolerance: `/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.4/rx7900xtx-wsl2-int8-only/environment/vae_tolerance.json` sha256 `87a29db336fdf9ff64fa7aa378e602582d808b8f6a863f0cfbd19b7045563cc7` — verbatim, unchanged.

<!--VERDICT-->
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

