# RC7.5 F03 — Evaluator cross-backend equivalence final report

## Scope

Five official metrics on AMD Radeon PRO W7900D (gfx1100), frozen evaluator
release 2026.09.09.2. No NVIDIA host was available:
**`ROCM_BACKEND_EQUIVALENCE_ESTABLISHED` where measured;
`CUDA_CROSS_VENDOR_EQUIVALENCE_NOT_ESTABLISHED` globally.**

## E0 — identity

* official tarball `bd550b36…` (505,834,965 bytes), pristine release.json
  `8efe900a…`, patched release.json recorded separately;
* 104/104 code-file hashes and 175/175 asset hashes PASS;
* dataset `m-a-p/WildSongBench@e361b85a…`, 192 prompts (94 zh / 98 en);
* all model revisions pinned (ASR, MuLan/MuQ/XLM-R, AMC/Omarrq/MPNet, Q3O);
* official selection and aggregation logic untouched.

## E1 — functional

* release/asset gates PASS; candidate identity/audio verification PASS;
* mutation rejection: corrupt audio, tampered identity, seed drift, cfg drift
  and truncated-audio fixtures all rejected;
* missing/invalid outputs fail closed; capped and empty transcripts retained;
* evaluation slots are explicitly tracked (expected/scored/failed).

## E2 — numerical / statistical

| Metric | Same-audio repeatability | Result |
|---|---|---|
| MuLan | 64 audios × 2 independent processes | **128/128 exact** |
| AllMusicCaps | 64 audios × 2 independent processes | **128/128 exact** |
| SongBench | 8 audios × 8 dimensions × 2 processes | **64/64 exact** |
| Q3O | same candidate × 2 processes | **4.8333 = 4.8333**, 21,984 frames, 44.26 GiB |
| PER | 8 audios, selected values × 2 vLLM processes | **8/8 exact, identical winners** |
| PER batch1 vs batch8 | 8 audios | selected mean 22.671% vs 23.135% (+0.46 pp); 1/8 true non-EOS both modes |

### Backend comparison (same official prepared MP3s)

| Arm | Engine | Selected 4-prompt PER |
|---|---|---:|
| P0 | official CUDA vLLM 0.14.0 | NOT EXECUTED |
| P1 | ROCm vLLM 0.19.1 native | **14.921%** |
| P2 | ROCm transformers batch1 | 22.671% |
| P3 | ROCm transformers batch8 | 23.135% |

Engine effect P2−P1 = **+7.75 pp**. P1 vs official same-prompt reference =
**+0.60 pp**. Full-192 historical P1 = 8.4488% vs official 8.44% (+0.009 pp).

### Q3O full audio

Full songs are passed to the processor (21,984 / 17,860 / 24,940 / 25,416
frames at 100 Hz; 178.6–254.2 s), finish_reason stop 4/4, invalid scores 0,
peak 44.42 GiB < 47.98 GiB; same-audio repeat is exact. The corrected
full-length engine has not been run on all 192, and CUDA equivalence is not
established.

## Verdicts

* SongBench: E0/E1/E2 PASS within ROCm.
* MuLan / AllMusicCaps: E0/E1/E2 PASS within ROCm.
* PER: E0/E1 PASS with declared engine substitution; E2 selected values exact
  across processes; engine effect measured. CUDA not established.
* Q3O: E0/E1 PASS for the declared ROCm judge; E2 same-audio exact; full-192
  corrected coverage incomplete. CUDA not established.
* Global: **`ROCM_BACKEND_EQUIVALENCE_ESTABLISHED`,
  `CUDA_CROSS_VENDOR_EQUIVALENCE_NOT_ESTABLISHED`.**
