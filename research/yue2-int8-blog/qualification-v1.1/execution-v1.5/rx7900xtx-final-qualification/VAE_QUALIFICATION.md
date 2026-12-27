# F03 — Optimized legacy VAE V0/V1 numerics and performance re-qualification (v1.5)

Generated: `2026-12-27T02:49:09Z`  
Gate: **F03** (`MISSION.md` §5)  
Campaign: `YUE2-INT8-1.5-RX7900XTX-FINAL-QUALIFICATION`, branch `validation/yue2-int8-v15-final-qualification`

## 1. Verdict

**F03 VERDICT: NUMERIC PASS; PCM24 NOT BIT-IDENTICAL; SUPPLEMENTARY FIXED-EVALUATOR VALIDATION EXECUTED — MIXED (p105 truncation-driven winner flip).** All pre-registered `vae_tolerance.json` numeric thresholds hold for V1 vs V0 on the same real latent bytes; all outputs finite with correct shape/sample-rate/channels/length; PCM24 samples/FLAC hashes not bit-identical (0/11). Under the pcm24_rule the frozen-PER paired validation was executed: 3/8 slots PER exactly equal, 4/8 shift <=1.95 pp, 0/8 new ASR truncations; fully paired prompt 115 no winner flip; prompt 105 flips c1->c0 because its v1.4 formal winner depended on a pre-existing 4/4 ASR-truncation outlier (B_p105_c0 PER 6.355 -> 0.198 on V0 audio). The no-winner-flip clause is NOT cleanly satisfied: F03 = numeric PASS with a disclosed supplementary caveat, not a clean bit-identical/lossless pass.

- Numeric threshold check (44 V1×V0 start pairs, 11 inputs): **PASS**
- PCM24 samples bit-identical across V0/V1: **False**; FLAC file bit-identical: **False**
- Real latents: 8 (zh 4, en 4); boundary latents: 3
- Processes: 2 independent processes per scheme (start1, start2); 5 steady-state decodes per input per scheme (start1 3 reps + start2 2 reps = 5 per input).

### 1.1 Thresholds (unchanged, from `execution-v1.4/.../environment/vae_tolerance.json`)

| metric | op | threshold | worst measured | worst latent | pass |
|---|---|---|---|---|---|
| max_abs_error | ≤ | 0.0005 | 2.4244e-05 | real_en_short_1937f | yes |
| nrmse | ≤ | 1e-05 | 2.0729e-06 | real_en_long_9000f | yes |
| snr_db | ≥ | 80 | 113.67 | boundary_1023 | yes |
| multires_logmag_nrmse | ≤ | 0.0001 | 1.4946e-06 | real_en_long_9000f | yes |
| peak_relative_diff | ≤ | 0.0001 | 9.5439e-07 | real_en_long_9000f | yes |
| rms_relative_diff | ≤ | 0.0001 | 6.1642e-09 | real_en_medium_3862f | yes |
| silence_fraction_abs_diff | ≤ | 0.0001 | 5.3778e-07 | boundary_1024 | yes |
| clip_fraction_abs_diff | ≤ | 0.0001 | 0.0000e+00 | boundary_1023 | yes |

`finite_required` and `shape_required`: both true for every output (all 44 pairs, 11 inputs).

### 1.2 Per-latent V0↔V1 numerics (worst over the four start pairs; all pairs matched)

| latent | lang | frames | audio s | max_abs_error | nrmse | SNR dB | multires | peak_rel | rms_rel | sil_diff | clip_diff | pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| real_en_short_1717f | en | 1717 | 68.679 | 1.40e-05 | 1.62e-06 | 115.81 | 1.12e-06 | 9.54e-07 | 2.90e-09 | 4.55e-07 | 0.00e+00 | yes |
| real_en_short_1937f | en | 1937 | 77.479 | 5.14e-06 | 1.21e-06 | 118.34 | 8.29e-07 | 0.00e+00 | 3.24e-09 | 5.38e-07 | 0.00e+00 | yes |
| real_zh_short_2874f | zh | 2874 | 114.959 | 9.23e-06 | 1.12e-06 | 119.01 | 7.49e-07 | 1.12e-07 | 2.52e-09 | 2.72e-07 | 0.00e+00 | yes |
| real_en_medium_3862f | en | 3862 | 154.479 | 1.78e-05 | 1.52e-06 | 116.39 | 9.83e-07 | 3.65e-07 | 1.64e-10 | 2.02e-07 | 0.00e+00 | yes |
| real_zh_medium_4249f | zh | 4249 | 169.959 | 1.72e-05 | 1.99e-06 | 114.03 | 1.30e-06 | 2.28e-07 | 1.48e-09 | 3.68e-07 | 0.00e+00 | yes |
| real_zh_medium_5490f | zh | 5490 | 219.599 | 1.22e-05 | 1.33e-06 | 117.55 | 9.03e-07 | 6.41e-08 | 9.32e-10 | 1.42e-07 | 0.00e+00 | yes |
| real_zh_long_5922f | zh | 5922 | 236.879 | 7.78e-06 | 1.07e-06 | 119.43 | 6.87e-07 | 0.00e+00 | 6.17e-10 | 4.40e-08 | 0.00e+00 | yes |
| real_en_long_9000f | en | 9000 | 359.999 | 2.04e-05 | 8.94e-07 | 120.97 | 5.96e-07 | 0.00e+00 | 2.42e-09 | 1.74e-07 | 0.00e+00 | yes |
| boundary_1023 | en | 1023 | 40.919 | 2.42e-05 | 2.07e-06 | 113.67 | 1.49e-06 | 2.68e-07 | 6.16e-09 | 2.55e-07 | 0.00e+00 | yes |
| boundary_1024 | en | 1024 | 40.959 | 2.30e-05 | 2.03e-06 | 113.84 | 1.45e-06 | 2.01e-07 | 6.13e-09 | 0.00e+00 | 0.00e+00 | yes |
| boundary_1025 | en | 1025 | 40.999 | 1.36e-05 | 1.67e-06 | 115.57 | 1.16e-06 | 4.02e-07 | 8.67e-10 | 2.54e-07 | 0.00e+00 | yes |

`peak_rel` = |peak_V1 − peak_V0| / peak_V0; `rms_rel` = |rms_V1 − rms_V0| / rms_V0; `sil_diff` = |silence_V1 − silence_V0| with |x|<1e-4; `clip_diff` = |clip_V1 − clip_V0| with |x|≥0.999 (v1.4 `cmp_audio` convention). The clamped |x|≥1 clip difference is also in `VAE_NUMERICS.json` and also passes.

### 1.3 Repeatability

- V0 start1 vs start2 float32 outputs bit-identical: 11/11 inputs
- V1 start1 vs start2 float32 outputs bit-identical: 11/11 inputs
- Within each (variant, start) process all steady-state reps (3 for start1, 2 for start2) produced the identical FP32 SHA-256 (checked per rep in `worker_result.json`).

## 2. PCM24 samples / FLAC hashes

PCM24 samples bit-identical (V0 vs V1, start1): **0/11**; FLAC file SHA-256 equal: **0/11**.

| latent | flac_eq | pcm24_eq | mismatch samples | mismatch frac | max abs LSB24 | V1=formal FLAC / PCM24 / float32 |
|---|---|---|---|---|---|---|
| real_en_short_1717f | NO | NO | 4026557 | 6.11e-01 | 118.000 | yes / yes / yes |
| real_en_short_1937f | NO | NO | 3936987 | 5.29e-01 | 44.000 | yes / yes / yes |
| real_zh_short_2874f | NO | NO | 6847500 | 6.20e-01 | 77.000 | yes / yes / yes |
| real_en_medium_3862f | NO | NO | 10974819 | 7.40e-01 | 150.000 | yes / yes / yes |
| real_zh_medium_4249f | NO | NO | 11784302 | 7.22e-01 | 144.000 | yes / yes / yes |
| real_zh_medium_5490f | NO | NO | 12586090 | 5.97e-01 | 103.000 | yes / yes / yes |
| real_zh_long_5922f | NO | NO | 12573806 | 5.53e-01 | 65.000 | yes / yes / yes |
| real_en_long_9000f | NO | NO | 16314790 | 4.72e-01 | 171.000 | yes / yes / yes |
| boundary_1023 | NO | NO | 2290147 | 5.83e-01 | 204.000 | — |
| boundary_1024 | NO | NO | 2318347 | 5.90e-01 | 193.000 | — |
| boundary_1025 | NO | NO | 2301715 | 5.85e-01 | 114.000 | — |

Formal comparison uses v1.4 `generation_runs_B.jsonl` for the same slot: `audio.flac_sha256`, `audio.pcm24_int32_samples_sha256`, `audio.float32_samples_sha256` (the last over the interleaved [frames,2] float32 layout).
All 8 real latents: V1 FLAC == v1.4 formal candidate FLAC, V1 PCM24 == formal PCM24, V1 float32 == formal float32 (yes/yes/yes in the table). The frozen v1.4 audio hashes/evaluations therefore apply to the V1 audio unchanged.

### 2.1 Supplementary fixed-evaluator paired validation (`vae_tolerance.json` `pcm24_rule`)

`vae_tolerance.json` `pcm24_rule`: *bit-identical preferred; non-bit-identical PCM24 accepted only if all numeric thresholds hold and a fixed-evaluator paired validation shows no additional anomaly or winner flip beyond V0 repeat noise*.

**Executed (EXECUTED)**: frozen WSB PER evaluator: mot_infer.eval_worker.PERScorer (wsb_eval_rocm, metrics venv), config asr_repeats=4, max_new_tokens=4096, temperature=0.0, WSB_ROCM_TORCH_OVERRIDE=1, WSB_ROCM_ASR_BATCH=1. Input: V0 start1 FLAC -> frozen wsb_eval ffmpeg (libmp3lame, -b:a 192k) -> PERScorer (same audio preparation path as wsb_eval.py). Baseline: v1.4 formal candidate PER for the same slot (V1 audio FLAC/PCM24/float32 hashes == formal audio, so this is the V1-audio score). PERScorer load 14.8 s, scoring 275.3 s (8 slots x 4 ASR repeats).

| slot | latent | V1 formal PER | V0 PER | delta pp | V1 trunc reps | V0 trunc reps | equal |
|---|---|---|---|---|---|---|---|
| B_p115_c1 | real_en_short_1717f | 9.642% | 9.642% | +0.00 | 0 | 0 | yes |
| B_p115_c0 | real_en_short_1937f | 41.598% | 41.598% | +0.00 | 0 | 0 | yes |
| B_p185_c1 | real_zh_short_2874f | 5.425% | 6.691% | +1.27 | 0 | 0 | no |
| B_p105_c0 | real_en_medium_3862f | 635.499% | 19.799% | -615.70 | 4 | 0 | no |
| B_p025_c1 | real_zh_medium_4249f | 9.231% | 9.359% | +0.13 | 0 | 0 | no |
| B_p005_c1 | real_zh_medium_5490f | 14.174% | 14.174% | +0.00 | 0 | 0 | yes |
| B_p059_c0 | real_zh_long_5922f | 9.297% | 11.243% | +1.95 | 0 | 0 | no |
| B_p164_c1 | real_en_long_9000f | 24.505% | 24.629% | +0.12 | 0 | 0 | no |

Winner-flip check (V0-substituted winner: V0 PER replaces the V0-scored candidate; the other candidate keeps its v1.4 formal PER): 1/7 prompts flip.

| prompt | formal winner | V0-substituted winner | flip | both candidates V0-scored | formal truncation present |
|---|---|---|---|---|---|
| 5 | c0 | c0 | no | no | no |
| 25 | c1 | c1 | no | no | no |
| 59 | c1 | c1 | no | no | no |
| 105 | c1 | c0 | YES | no | yes |
| 115 | c1 | c1 | no | yes | no |
| 164 | c1 | c1 | no | no | yes |
| 185 | c0 | c0 | no | no | no |

- Prompt 115 is the only fully paired prompt (both candidates V0-scored): PER identical to formal for both candidates (c0 0.415978, c1 0.096419) -> **no winner flip** (c1 still selected).
- 3/8 slots PER exactly equal; 4/8 shift by +0.13 to +1.95 pp (p185 c1 +1.27, p025 c1 +0.13, p059 c0 +1.95, p164 c1 +0.12); 1/8 (B_p105_c0) shifts 6.355 -> 0.198.
- **No new ASR truncation under V0**: 0/8 V0 slots had truncated repeats (all 4 repeats agree; selected repeat 0). The formal V1 baseline had 1/8 truncated (B_p105_c0, 4/4 repeats at the 4096-token cap, 8217 edits -> 6.355), already disclosed in v1.4 (BLOG_CLAIMS.md C27 lists B_p105_c0 and B_p105_c1 among the 20 all-4-truncated candidates).
- **Anomaly**: the only large PER change is that pre-existing v1.4 truncation outlier being resolved by V0 audio.
- **Winner flip**: prompt 105 flips c1->c0 because the v1.4 formal winner c1 (0.989) was selected only because c0's formal PER was the 4/4-truncated 6.355; on V0 audio c0 PER is 0.198 < c1 0.989. The other prompts keep their winner (5 c0; 25,59,164 c1; 185 c0); 115 no flip.

**Supplementary-rule conclusion:** the validation was executed; the no-winner-flip clause is **not cleanly satisfied** (1/7 prompts, p105, is a truncation-driven flip). The numeric thresholds all pass. F03 is therefore **numeric PASS with a disclosed supplementary caveat**, not a clean bit-identical/lossless pass.

## 3. Timing, memory, speedup

### 3.1 Per-latent steady-state GPU-synchronized decode (pooled median of the 5 steady decodes: start1 3 reps + start2 2 reps)

| latent | frames | audio s | V0 gpu s | V1 gpu s | speedup | V0 s1/s2 med | V1 s1/s2 med | V0 cold s1/s2 | V1 cold s1/s2 | V0 write s | V1 write s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| real_en_short_1717f | 1717 | 68.680 | 10.485 | 0.723 | 14.50× | 10.510/10.483 | 0.723/0.719 | 133.64/108.52 | 4.55/5.16 | 0.107 | 0.106 |
| real_en_short_1937f | 1937 | 77.480 | 11.795 | 0.803 | 14.69× | 11.795/11.786 | 0.803/0.801 | 75.45/63.49 | 2.01/2.01 | 0.116 | 0.112 |
| real_zh_short_2874f | 2874 | 114.960 | 17.627 | 1.199 | 14.71× | 17.572/17.651 | 1.199/1.193 | 148.96/123.49 | 3.42/3.37 | 0.166 | 0.170 |
| real_en_medium_3862f | 3862 | 154.480 | 23.829 | 1.618 | 14.73× | 23.687/23.850 | 1.620/1.611 | 76.74/65.39 | 2.57/2.58 | 0.229 | 0.267 |
| real_zh_medium_4249f | 4249 | 169.960 | 26.472 | 1.788 | 14.81× | 26.250/26.564 | 1.790/1.780 | 35.74/33.90 | 2.04/2.05 | 0.247 | 0.368 |
| real_zh_medium_5490f | 5490 | 219.600 | 35.211 | 2.309 | 15.25× | 35.647/34.179 | 2.309/2.299 | 57.95/52.32 | 2.85/2.82 | 0.309 | 0.306 |
| real_zh_long_5922f | 5922 | 236.880 | 37.102 | 2.488 | 14.91× | 36.708/37.603 | 2.489/2.482 | 88.50/82.41 | 3.57/3.58 | 0.333 | 0.340 |
| real_en_long_9000f | 9000 | 360.000 | 55.503 | 3.790 | 14.65× | 55.499/56.474 | 3.792/3.785 | 110.45/102.71 | 4.85/4.82 | 0.495 | 0.494 |
| boundary_1023 | 1023 | 40.920 | 6.167 | 0.415 | 14.88× | 6.155/6.182 | 0.415/0.414 | 77.83/61.53 | 1.64/1.63 | 0.067 | 0.062 |
| boundary_1024 | 1024 | 40.960 | 6.168 | 0.415 | 14.86× | 6.136/6.201 | 0.415/0.415 | 77.43/63.27 | 1.64/1.70 | 0.065 | 0.069 |
| boundary_1025 | 1025 | 41.000 | 6.261 | 0.432 | 14.48× | 6.261/6.276 | 0.432/0.435 | 78.94/62.99 | 1.83/1.80 | 0.064 | 0.062 |

`V0 gpu s` / `V1 gpu s` = median wall time of `decode_tiled_gpu(...)` + `torch.cuda.synchronize()` (GPU-synchronized steady state). Cold = per-latent first call in that process (includes MIOpen default-find search for V0 and any new-shape compile).

### 3.2 Aggregates per (variant, start)

| variant | start | sum gpu median s (11 inputs) | sum gpu median s (8 real) | sum audio s | sum write s | first-latent cold s | max first-call s | max torch reserved GiB | max VRAM used GiB |
|---|---|---|---|---|---|---|---|---|---|
| V0 | 1 | 236.220 | 217.669 | 1524.905 | 2.197 | 133.639 | 148.955 | 11.29 | 12.47 |
| V0 | 2 | 237.250 | 218.591 | 1524.905 | 2.596 | 108.521 | 123.487 | 11.40 | 12.48 |
| V1 | 1 | 15.986 | 14.724 | 1524.905 | 2.356 | 4.547 | 4.847 | 11.81 | 12.54 |
| V1 | 2 | 15.934 | 14.670 | 1524.905 | 2.470 | 5.156 | 5.156 | 11.87 | 12.59 |

- **Steady-state V0/V1 speedup** (sum of latent medians, per start): 14.78× (start1), 14.89× (start2); combined ratio = 14.83×
- **Steady-state GPU time** (11 inputs, sum): V1 31.92 s vs V0 473.47 s (audio total 1524.9 s)
- **Cold first-call sums (11 inputs):** V0 961.6 s (start1) / 820.0 s (start2); V1 31.0 s / 31.5 s. Max per-latent first call: V0 149.0 / 123.5 s; V1 4.85 / 5.16 s. Default-find cold start is the dominant V0 cost; reusing the isolated V0 find-db in start2 only cut it modestly (820 s vs 962 s).

### 3.3 Memory and WDDM shared memory

- Peak VRAM: `torch.cuda.max_memory_allocated` / `max_memory_reserved` per input, plus a 20 ms `torch.cuda.mem_get_info()` sampler peak (`peak_vram_meminfo_bytes`).
- WDDM shared memory: Windows `Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory` at 1 Hz during each run (AMD adapter selected by largest dedicated usage; same LUID family as v1.4). Shared/committed include desktop baseline and other processes, and are not dedicated VRAM.

| run | samples | dedicated peak GiB | shared peak GiB | committed peak GiB |
|---|---|---|---|---|
| V0_start1 | 1629 | 12.651 | 0.403 | 13.2 |
| V0_start2 | 1260 | 12.693 | 0.304 | 13.14 |
| V1_start1 | 104 | 12.718 | 0.247 | 13.124 |
| V1_start2 | 85 | 12.773 | 0.214 | 13.176 |

Combined WDDM peak over all four runs: dedicated 12.773 GiB, shared 0.403 GiB, committed 13.2 GiB.
Minimum dedicated usage observed inside the sampling windows: 0.65-0.95 GiB (desktop/other-process baseline). The peaks include that baseline and are not pure job-only VRAM. WDDM shared peak was 0.403 GiB, i.e. small: the VAE phase stayed within dedicated VRAM.

The v1.4 sysfs `mem_info_vram_used` counter is not exposed in this WSL2 boot (only the vgem DRM card exists), so `peak_vram_sysfs_bytes` is 0; peak VRAM is evidenced by the torch allocator counters and the `mem_get_info` sampler instead.

## 4. Whole-song RTF contribution (v1.4 formal 384 runs, read-only)

- v1.4 formal weighted RTF = sum(client_wall_s)/sum(audio_s) = 81364.538/86728.528 = **0.9382** (n=384).
- VAE decode sum = 3067.98 s → 0.03537 s per audio second (3.54% of audio duration); VAE write sum = 56.63 s; total = 3124.61 s (3.60% of audio; 3.84% of client wall).
- Whole-song RTF excluding VAE (decode+write): **0.9021**; VAE contribution to weighted RTF = 0.0360.
- This F03 isolated steady-state measurement on the 8 real latents (1402.0 s audio): V1 steady GPU = 14.72 s → 0.01050 s/audio-s (1.05% of audio); V0 steady GPU = 218.02 s → 0.15551 s/audio-s (15.55%).
- In-service vs isolated: the formal v1.4 ledger per-candidate vae_decode_seconds share (0.03537 s/audio-s, 3.54%) is 3.4x our isolated V1 repeated-decode steady-state rate (0.01050 s/audio-s, 1.05%). The formal numbers are single-shot per-candidate decode timings in the loaded server process (per-shape first call / memory state); our steady numbers are repeated same-shape decodes. The v1.4 P0 same-shape steady decodes were 0.44-0.54 s for 1024 frames, matching our boundary_1024 V1 0.415 s, and the v1.4 formal spread is 2.7x across records; the v1.4 ledger is nevertheless the basis for the whole-song RTF contribution below.
- Projection if V0 replaced V1: (a) applying the measured 14.82x steady-state ratio to the formal in-service VAE share: weighted RTF ≈ 1.4269; (b) assuming isolated steady rates with no in-service penalty: ≈ 1.0583. Both are projections from the fixed-latent sample, not a re-run of the 384 songs.

## 5. Boundary tests (1023 / 1024 / 1025 frames)

Boundary latents are prefix crops of the frozen real en-short latent `real_en_short_1717f` (B_p115_c1; same bytes as the real latent).

| frames | tiles | tile input lengths | out frames | audio s | V0 steady s | V1 steady s | V0 cold s | V1 cold s | max_abs | pass | pcm24 eq |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1023 | 1 | 1023 | 1964096 | 40.919 | 6.155 | 0.415 | 77.827 | 1.643 | 2.42e-05 | yes | NO |
| 1024 | 1 | 1024 | 1966016 | 40.959 | 6.136 | 0.415 | 77.434 | 1.639 | 2.30e-05 | yes | NO |
| 1025 | 2 | 1025,17 | 1967936 | 40.999 | 6.261 | 0.432 | 78.941 | 1.829 | 1.36e-05 | yes | NO |

Boundary all-pass: **True**, all finite: **True**, all shape-ok: **True**, PCM24 bit-identical: **False**. Full per-start timing/hashes are in `VAE_BOUNDARY_TESTS.json`.

## 6. Protocol

### 6.1 V0 and V1 (same weights, inputs, precision, core, halo)

| scheme | definition | MIOPEN_FIND_MODE | batch_tiles |
|---|---|---|---|
| V0 | original reference implementation | unset (MIOpen default NORMAL find) | false |
| V1 | production FAST implementation | FAST | false |
| V2 (exploratory only) | FAST + equal-shape tile batching scheduler | FAST | true |

- Shared by both: legacy VAE weights sha256 `b6d28362…5044`, config sha256 `a5053282…038c`, `release_variant=legacy`, FP32 (`torch.float32`), `decode_core_frames=1024`, `decode_halo_frames=16` (required halo 12), 48 kHz stereo PCM24 FLAC, `SGLANG_USE_ROCM_CUDNN_BENCHMARK=0`, `torch.backends.cudnn.benchmark=False`, TF32/float32-matmul high precision disabled.
- V0/V1 decode uses the same tiled algorithm as production `YuE2VAE.decode_tiled` (core 1024, halo 16, exact core crop): `v15_vae_worker.py:decode_tiled_gpu`, identical for both schemes.
- V1 uses the formal v1.4 environment MIOpen caches; V0 uses an isolated F03 MIOpen find-db/kernel cache (`analysis/f03/miopen_cache_v0`) because default-find entries would otherwise pollute the shared FAST cache used by other v1.5 jobs. V0 start1 is therefore a true first-find cold start; V0 start2 reuses the V0 find-db.
- `V2` (FAST + equal-shape tile batching via `decode_tiles_stacked`) was re-run as a 3-latent exploratory (start1, 2 reps: 1717f, 5922f, boundary_1024): speed ratio V2/V1 = 0.999x (no gain); outputs bit-identical for 1717f and boundary_1024, but 5922f differs (max_abs 5.33e-6, PCM24 differs) because batching changes FP32 summation order. V2 is not the production formal path and is not part of the V0/V1 verdict; see `analysis/f03/v2_exploratory.json`.

### 6.2 Latents (frozen before any run)

| latent | kind | lang | bucket | frames | audio s | source slot | latent sha256 |
|---|---|---|---|---|---|---|---|
| real_en_short_1717f | real | en | short | 1717 | 68.680 | B_p115_c1 | 57deee1278174f20… |
| real_en_short_1937f | real | en | short | 1937 | 77.480 | B_p115_c0 | dcb9e4ebc20850ad… |
| real_zh_short_2874f | real | zh | short | 2874 | 114.960 | B_p185_c1 | 77d35c6176c6b42a… |
| real_en_medium_3862f | real | en | medium | 3862 | 154.480 | B_p105_c0 | cb4f6be42b22150b… |
| real_zh_medium_4249f | real | zh | medium | 4249 | 169.960 | B_p025_c1 | dc035f2614384320… |
| real_zh_medium_5490f | real | zh | medium | 5490 | 219.600 | B_p005_c1 | 01daf613b96a2996… |
| real_zh_long_5922f | real | zh | long | 5922 | 236.880 | B_p059_c0 | e5fcd7225c28df54… |
| real_en_long_9000f | real | en | long | 9000 | 360.000 | B_p164_c1 | 1b559d3a9706e684… |
| boundary_1023 | boundary | en | boundary | 1023 | 40.920 | B_p115_c1 | febbce37ad5dd96f… |
| boundary_1024 | boundary | en | boundary | 1024 | 40.960 | B_p115_c1 | bdf54c411e877287… |
| boundary_1025 | boundary | en | boundary | 1025 | 41.000 | B_p115_c1 | 5111b7333c512c32… |

- 8 real latents: zh/en × short/medium/long. Long multi-tile: `real_zh_long_5922f` (5922 frames, 6 tiles) and `real_en_long_9000f` (9000 frames, 9 tiles).
- Boundary: `boundary_1023`, `boundary_1024`, `boundary_1025` are prefix crops [0:T] of `real_en_short_1717f` (same bytes); the v1.4 boundary construction convention is preserved.

### 6.3 Measurement matrix

| scheme | independent processes | steady reps per input per process | total steady decodes per input |
|---|---|---|---|
| V0 | start1, start2 (new PID each) | 3 (start1) + 2 (start2) | 5 |
| V1 | start1, start2 (new PID each) | 3 (start1) + 2 (start2) | 5 |

Each process: load FP32 VAE → per latent: 1 cold first call (timed, output hashed) → 5 steady decodes (each: decode+sync → D2H → PCM24 FLAC write → FLAC read-back int32 hash). Every output checked finite, shape [2, 1920·T−64], 48 kHz/2ch/PCM24/FLAC. All runs were serialized by the `v15_gpu_run.sh` flock (state-v15/gpu.lock, one heavy GPU job at a time) and logged in `state-v15/gpu_jobs.jsonl`.

### 6.4 Evidence paths

- `VAE_NUMERICS.json`, `VAE_PCM24_COMPARISON.csv`, `VAE_TIMING_RAW.csv`, `VAE_BOUNDARY_TESTS.json` (E root)
- raw worker results: `analysis/f03/runs/{V0,V1}/start{1,2}/worker_result.json` (+ `.npy` outputs, `.flac`, `worker.log`, `wddm_sampler.jsonl`, timestamps)
- frozen latents/manifest: `analysis/f03/latents/`, `analysis/f03/latents_manifest.jsonl`, `analysis/f03/latents_public_manifest.json`
- scripts: `scripts/v15_prepare_vae_latents.py`, `scripts/v15_vae_worker.py`, `scripts/v15_vae_run_one.sh`, `scripts/v15_analyze_vae.py`, `scripts/v15_vae_wddm_summary.py`, `scripts/v15_vae_report.py`
- summaries: `analysis/f03/timing_summary.json`, `analysis/f03/wddm_summary.json`, `analysis/f03/supp_per/supp_per_summary.json`, `analysis/f03/supp_per/supp_per_v0.json`, `analysis/f03/v2_exploratory.json`
- supplementary scripts: `scripts/v15_vae_supp_per.py` (frozen PER probe), `scripts/v15_vae_supp_update.py` (supplementary summary + VAE_NUMERICS update)

## 7. Caveats

1. **Cold start meaning.** V1 cold first-call is measured with the v1.4 production MIOpen caches already populated (a process-restart cold start, not a fresh-disk compile). V0 start1 runs with a fresh isolated find-db and therefore pays the full default MIOpen find. V0 start2 is warm-find-db. Per-latent `first_call_seconds` includes any new-shape find/compile encountered at that latent in that process.
1b. **Cold first-call output hash.** V0 cold == steady for 11/11 latents in both starts. V1 cold != steady for 2/11 latents per start {'V0_s1': [], 'V0_s2': [], 'V1_s1': ['real_en_short_1717f', 'boundary_1025'], 'V1_s2': ['real_zh_short_2874f', 'boundary_1025']} — a small (~1e-7 relative stats) first-call rounding difference; all steady reps and both starts agree bit-exactly. Steady-state outputs are the canonical comparison outputs in this report; cold outputs were hashed but not saved (no cold numerics table).
2. **sysfs VRAM.** The v1.4 `/sys/class/drm/.../mem_info_vram_used` counter is absent in this WSL2 boot (only the `vgem` faux DRM card); kernel VRAM peaks come from `torch.cuda.max_memory_allocated/reserved` and a `torch.cuda.mem_get_info()` sampler, WDDM shared/dedicated from the Windows performance counters (1 Hz, coarse; includes desktop/other-process baseline, not dedicated VRAM).
3. **Timing is single-GPU, sequential, under the shared GPU flock.** No other heavy GPU job was running during each timed window (flock), but WSL host/Windows state and thermal/clock conditions are uncontrolled; use medians and both starts, not single numbers.
4. **V0 is the original MIOpen default-find reference, not a CPU/float64 mathematical reference.** It uses the same FP32 decoder and tiling, differing only in MIOPEN_FIND_MODE. It is the pre-existing v1.4 V0 definition (`run_vae_qualification.py`).
5. **V2 (FAST + tile batching) is exploratory only**; 3-latent check: 0.999x speed ratio (no gain) and a small numeric difference on 5922f (max_abs 5.33e-6). Not part of the V0/V1 contract, not used by the formal production path; evidence `analysis/f03/v2_exploratory.json`.
6. **Default VAE not tested** (only the formal production `YuE2-Vae-legacy`; the standard VAE is out of scope for F03).
7. **Whole-song RTF contribution** is computed from the frozen v1.4 384-run ledger (read-only) and the fixed-latent timing sample; the V0 projection is an estimate, not a 384-song re-run.

8. **PCM24 is not bit-identical; supplementary frozen-PER validation executed (mixed).** Numeric tolerance pass does not equal lossless/non-inferior. The `vae_tolerance.json` supplementary fixed-evaluator (frozen PER) validation was executed (sec 2.1): 0/8 new ASR truncations, prompt 115 (fully paired) no winner flip, but prompt 105 flips c1->c0 because the v1.4 formal winner depended on a pre-existing 4/4 ASR-truncation outlier. The no-winner-flip clause is not cleanly satisfied.

## 8. Gaps

- Supplementary PER validation: 1/7 prompts (p105) truncation-driven winner flip; no-winner-flip clause not cleanly satisfied. No new ASR truncation under V0 (0/8).
- V0 find-db is isolated (analysis/f03/miopen_cache_v0); re-running without isolation would alter the shared FAST MIOpen find-db.
- WDDM shared memory sampled at 1 Hz only (v1.4 convention); peaks between samples can be missed.

