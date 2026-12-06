# RC7.5 F01.5 — PER gap decomposition (evidence-bound)

## Full 192-prompt historical evidence (same frozen scorer)

| Arm | Engine | Selected-192 micro PER | Δ vs official 8.44% |
|---|---|---:|---:|
| Official YuE2 | vLLM 0.14.0 CUDA | 8.44% | — |
| W7900 historical | qwen_asr transformers on ROCm | 17.7699% | +9.33 pp |
| W7900 corrected same-audio | vLLM 0.19.1 ROCm | **8.4488%** | **+0.009 pp** |
| Author SGLang (CUDA) | vLLM CUDA | 8.1471% | −0.29 pp |

## Four extreme pilot prompts, same audio, three arms

| prompt | official same-prompt | transformers batch1 | **vLLM 0.19.1 ROCm** | vLLM − official |
|---|---:|---:|---:|---:|
| 022 zh long | 16.26% | 29.25% | **14.57%** | −1.69 pp |
| 031 zh short | 3.25% | 11.26% | **3.46%** | +0.21 pp |
| 101 en long | 32.16% | 43.04% | **39.92%** | +7.76 pp |
| 120 en short | 5.63% | 7.14% | **1.73%** | −3.90 pp |
| **mean** | **14.32%** | **22.67%** | **14.92%** | **+0.60 pp** |

All three arms use the same official phoneme scorer and best-of-2 selection.
The transformers arm uses the official prepared MP3s from the frozen
pipeline; the vLLM arm uses the same MP3s.

## Decomposition

```
Observed transformers pilot selected PER       22.67%
  = official same-prompt composition           14.32%
  + ASR engine substitution (tf vs vLLM)        7.75 pp   [measured same audio]
  + vLLM vs official same-prompt residual       0.60 pp   [version/audio differences]
  + B4-Safe kernel effect                       0.00 pp   [8/8 paired FLAC byte-identical]
  + batch8 vs batch1 selection drift            0.46 pp   [receipt + token numerics; not the 32/32 story]
```

Full-population engine effect: 17.77% → 8.4488% (−9.32 pp) on 384 identical
audio files, with the same scorer. The pilot engine effect is −7.75 pp.

The earlier "Batch=8 32/32 truncated, PER 49.88%" was an **all-candidate
micro** plus a receipt bug that labelled the padded batch width as per-row
truncation. Batch-8 vs batch-1 changed selected PER by only +0.46 pp; only
1/8 rows truly lacked EOS in either mode (the `wsb_101_r1` transformer loop,
which vLLM escapes).

## Prompt composition

The official per-prompt reference file (192 rows) gives official same-four
mean 14.323% vs official 192 mean 8.262% (paper aggregate 8.44%): the pilot's
lyric-length extremes add **+5.88 pp** relative to the population.

## Verdict

`PER_GAP_EXPLAINED` for the pilot and full-192 historical set; residual
+0.60 pp on four extreme prompts. CUDA cross-vendor equivalence is
`NOT_ESTABLISHED` (no NVIDIA host). PER remains `PARTIALLY_ALIGNED` rather
than `OFFICIAL_ALIGNED` for that reason and because vLLM 0.19.1 ≠ 0.14.0.
