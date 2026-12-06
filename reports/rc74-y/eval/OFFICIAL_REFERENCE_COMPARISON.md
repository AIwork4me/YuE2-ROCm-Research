# Official Reference Comparison (declared scopes)

| metric | pilot selected (S3=B4-Safe) | pilot all-8 candidates | official YuE2 192 | pilot − official |
|---|---:|---:|---:|---:|
| SongBench | 6.8436 | 6.8081 | 6.7316 | +0.1120 |
| Q3O | 4.5833 | 4.6458 | 4.6819 | -0.0986 |
| MuLan | 0.3853 | 0.4069 | 0.5068 | -0.1215 |
| AllMusicCaps | 0.3459 | 0.3588 | 0.4054 | -0.0595 |
| PER | 0.2267 | 0.4336 | 0.0844 | +0.1423 |

## Interpretation

* **SongBench**: +0.112 over the paper aggregate on the pilot's four extreme
  prompts. Passes the registered pilot margin; not a population claim.
* **Q3O**: −0.099, inside the registered −0.25 pilot margin. The judge runs
  the frozen scorer with full-song audio on a 48 GB ROCm card.
* **MuLan / AllMusicCaps**: −0.121 / −0.060 on these prompts. The pilot
  deliberately picks lyric-length extremes; no per-prompt official MuLan/AMC
  reference exists in the frozen bundle, so sample composition cannot be
  separated from runtime/model execution here. Declared NOT equal to paper.
* **PER**: 22.67% selected vs 8.44% paper aggregate, but the official
  per-prompt reference for the same four prompts is 14.32%. The gap vs those
  prompts is +8.35 pp and is explained by ASR backend (transformers vs CUDA
  vLLM), two failure-mode candidates (empty transcript, 4/4 capped), and the
  different runtime. B4-Safe is not the cause: B3 and B4-Safe audio are
  byte-identical.

## Comparability rules honored

* No historical AMD score is presented as a new measurement.
* The official aggregate and the four-prompt official per-prompt reference are
  kept on separate rows/labels.
* CUDA/vLLM ↔ ROCm equivalence is not claimed for PER/Q3O.
* The pilot is 4 prompts; RC7.5 (768 songs) is required for any quality
  admission.
