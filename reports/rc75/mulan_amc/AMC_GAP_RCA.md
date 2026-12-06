# RC7.5 F02 — AllMusicCaps gap RCA

## Observed

| Population | AllMusicCaps |
|---|---:|
| Official YuE2 192 | 0.4054 |
| Historical W7900 full-192 (Arm B, official evaluator, frozen selection) | **0.405181** |
| RC7.4-Y pilot 4 extreme prompts (S3) | 0.345931 |
| RC7.5 same-audio re-score (8 pilot candidates) | 0.358844 (identical to RC7.4-Y) |

## Findings

1. The official AMC code and all 611 inference tensors are verified; the only
   substitution is the ROCm torch wheel.
2. Full-192 W7900 differs from the paper by **−0.0002**, i.e. evaluator and
   generation population reproduce the official AMC aggregate.
3. Per-song re-scoring is bit-identical (8/8) in an independent process.
4. The 8-candidate pilot is four extreme prompts; AMC has no public per-prompt
   official reference, so the pilot composition effect is plausible but not
   separately identifiable. The pilot is not a population estimate.
5. No audio was hand-selected; `clips` and `input_samples_24k` are recorded
   per receipt, and no clip-level truncation beyond the official 10 s tail
   discard was introduced.

## Verdict

`EVALUATOR_ALIGNED` (ROCm scope, full-192 aggregate) with
`PILOT_COMPOSITION_NOT_INDEPENDENTLY_ISOLATED`. CUDA cross-vendor
equivalence remains `NOT_ESTABLISHED`.
