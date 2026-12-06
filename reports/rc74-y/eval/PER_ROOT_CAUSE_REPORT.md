# RC7.4-Y PER Root-Cause Report (B3 vs B4-Safe fresh pilot)

## Setup

* Frozen WSB PER: Qwen3-ASR-1.7B @ `7278e1e70f…`, four greedy repeats per
  candidate, 30 s chunks, official phonemization and edit distance.
* ROCm engine: `qwen_asr` transformers path under
  `WSB_ROCM_TORCH_OVERRIDE=1`; vLLM CUDA path preserved but unusable on
  gfx1100. Internal ASR batch had to be forced to 1 (patch 0011, see below).
* Audio: 8 S3 (B4-Safe) candidates. The 8 S0 (B3) candidates are
  byte-identical FLAC (8/8, `GENERATION_SUMMARY.json`), so metric values are
  identical by audio identity; S0 is not independently re-scored in this
  pass. One-candidate independent S0/S3 cross-process runs were exactly
  identical (see `FIVE_METRIC_QUALIFICATION.json`).

## Fresh pilot PER (S3 = B4-Safe, official lower-PER selection)

| prompt | lang | cand0 PER | cand1 PER | selected | official YuE2 selected | delta |
|---|---|---:|---:|---:|---:|---:|
| 022 | zh long | 29.25% | 29.88% | 29.25% | 16.26% | +12.99 pp |
| 031 | zh short | 26.62% | 11.26% | 11.26% | 3.25% | +8.01 pp |
| 101 | en long | 43.04% | 99.65% (4/4 capped) | 43.04% | 32.16% | +10.88 pp |
| 120 | en short | 7.14% | 100% (4/4 empty) | 7.14% | 5.63% | +1.52 pp |

Selected mean: **22.67%** (official same prompts: **14.32%**; official 192-prompt
aggregate: **8.44%**). All-candidate micro PER is 49.62%, dominated by ASR
failure modes; the official protocol selects the better candidate, which is
why the product-relevant comparison is the selected mean.

## Root causes found

1. **ROCm batch-8 ASR path is broken (new finding).** With the frozen
   `asr_batch_size=8`, all 32/32 ASR repeats generated to the 4096-token cap
   (`asr_truncated_repeats=32`), collapsing micro PER to 49.88% with no
   natural EOS. This is a batching/padding bug in the transformers path, not a
   property of the audio. Patch 0011 forces internal batch 1 on ROCm; the
   single-song smoke had already produced a normal 385-token transcript.
   After the patch, only one candidate (101_r1) remains capped (4/4).
2. **Empty-transcription mode.** Candidate 120_r1 produced empty phonemes in
   4/4 repeats (PER 100%) despite valid audio (decoded, hash-bound). This
   reproduces the historical empty-ASR mode on English audio. It is retained
   unfiltered per protocol.
3. **Backend gap vs CUDA vLLM.** The frozen paper PER used vLLM 0.14.0 CUDA.
   ROCm uses a transformers engine. Near-tied decoding can flip tokens; this
   is not bit-identical cross-backend and is not claimed to be.
4. **Sample difficulty.** The pilot deliberately chose lyric-length extremes.
   Official per-prompt PER on the same four prompts averages 14.32%, already
   well above the 8.44% aggregate. Part of the apparent gap is sample
   composition, not runtime regression.
5. **Generation quality gap.** B4-Safe output is bit-identical to B3, so the
   remaining +8.3 pp selected gap vs the paper is a **runtime/generation**
   gap (different runtime than the paper) plus ASR backend, not a B4-Safe
   kernel effect.

## What is and is not claimed

* B4-Safe does not change PER relative to B3: identical audio, identical
  scorer inputs. Verified on the pilot's 8 paired FLACs.
* B4-Safe is **not** shown to match the paper's 8.44% PER; the pilot selected
  mean is 22.67% and the gap is explained above.
* No failing sample was deleted. Empty/capped transcripts are retained and
  counted.

## Required follow-up

* Re-run the four prompts with the official CUDA/vLLM ASR on an NVIDIA host to
  separate backend from audio effects.
* Fix or upstream the qwen_asr batch>1 transformers bug, then re-test batch
  invariance.
* Full 192-prompt PER is required before any population claim.
