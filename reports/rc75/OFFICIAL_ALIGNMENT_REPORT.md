# RC7.5 F07 — Official Quality Alignment Report

## Question A — Does B4-Safe damage quality?

**No evidence of damage within the measured paired set.**

* 8/8 paired S0 (B3 reconstructed) / S3 (B4-Safe) pilot FLACs are
  **byte-identical** (verified in this mission on the NFS pilot artifacts).
* 16/16 generations reached natural dual EOS; no truncation.
* Therefore every metric delta is **exactly 0** by audio identity.
* Scope: 8 pairs, not 768. No full-population neutrality claim.

Historical B4-Safe performance: client RTF 0.97799, realtime multiplier
1.022×, 1.1366× faster than B3 reconstruction. This mission did not re-run a
performance campaign (capacity/priority), so 1.022× is a historical receipt,
not a new RC7.5 measurement.

## Question B — Does the AMD ROCm stack reach official YuE2 quality?

### Full 192-prompt historical evidence (same official evaluator)

| Metric | Official | W7900 full-192 | Δ |
|---|---:|---:|---:|
| SongBench | 6.7316 | 6.736891 | +0.0053 |
| MuLan | 0.5068 | 0.509395 | +0.0026 |
| AllMusicCaps | 0.4054 | 0.405181 | −0.0002 |
| PER (vLLM ROCm) | 8.44% | **8.4488%** | +0.009 pp |
| PER (transformers ROCm) | 8.44% | 17.7699% | +9.33 pp |
| Q3O (old truncating judge) | 4.6819 | 4.393986 | −0.288 |

The four non-Q3O metrics align with the official aggregate on the historical
full 192-prompt population. The PER alignment requires the vLLM-family ASR
engine; the transformers substitution is the demonstrated cause of the
historical PER gap. The historical full-192 MuLan/AMC values use the frozen
transformers-PER selection set, **not** the official CUDA-PER selection set;
an official-selection-specific rescore was not executed.

### Pilot (4 extreme prompts)

SongBench 6.8436, MuLan 0.3853, AMC 0.3459, PER vLLM 14.92% (official
same-prompt 14.32%; transformers 22.67%), Q3O 4.5833 (official 4.6819). The
pilot's low MuLan/AMC are not population evidence; the four prompts are
deliberate lyric-length extremes and the official same-prompt PER reference
is already 14.32% vs 8.44% for the population.

## Composition vs backend

* Prompt composition: official same-four PER 14.32% vs official 192 8.26%
  (paper 8.44%) → +5.88 pp.
* ASR engine substitution: transformers 22.67% vs vLLM 14.92% on the same
  audio → +7.75 pp.
* vLLM vs official same-prompt residual: +0.60 pp.
* Batch8 vs batch1 selection delta: +0.46 pp; true non-EOS 1/8 in both.
* B4-Safe kernel: 0.00 pp (byte-identical audio).

## Verdict

`EVALUATOR_ALIGNED_WITHIN_ROCM` for SongBench/MuLan/AMC and for vLLM-family
PER; `PARTIALLY_ALIGNED` for PER because vLLM 0.19.1 ≠ official 0.14.0 and no
CUDA host exists; `GAP_EXPLAINED_BUT_NOT_CLOSED` for the legacy transformers
PER; Q3O remains `PARTIALLY_ALIGNED` (full-audio ROCm judge works, full-192
corrected coverage incomplete). The full 768 fresh qualification is
`NOT_ESTABLISHED` because it was not admissible under the 25 GiB NFS quota.
