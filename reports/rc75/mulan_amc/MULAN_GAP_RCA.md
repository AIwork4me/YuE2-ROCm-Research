# RC7.5 F02 — MuLan gap RCA

## Observed

| Population | MuLan |
|---|---:|
| Official YuE2 192 | 0.5068 |
| Historical W7900 full-192 (Arm B, official evaluator, frozen selection) | **0.509395** |
| RC7.4-Y pilot 4 extreme prompts (S3) | 0.385321 |
| RC7.5 same-audio re-score (8 pilot candidates) | 0.406906 (identical to RC7.4-Y) |

## Findings

1. **Evaluator identity is official** (104/104 code hashes, 175/175 asset
   hashes, pinned revisions above). No prompt, clip or weight substitution.
2. **Same-audio repeatability is exact** (16/16 values bit-identical across
   processes).
3. On the full 192-prompt historical population the W7900 result is
   **+0.0026 above** the official paper value, i.e. the ROCm evaluator plus
   the W7900 generation population reproduces the official MuLan aggregate.
4. The pilot 0.3853 is measured on four deliberately extreme lyric-length
   prompts and 8 candidates. It is **not** a population estimate. The pilot
   drop is consistent with sample composition; however, official per-prompt
   MuLan references are not published, so a per-prompt composition
   decomposition cannot be computed from public data.
5. B3/B4-Safe audio is byte-identical on the pilot (8/8), so the pilot MuLan
   value cannot be attributed to the B4-Safe kernel.

## Verdict

`EVALUATOR_ALIGNED` (ROCm scope, full-192 aggregate) with
`PILOT_COMPOSITION_NOT_INDEPENDENTLY_ISOLATED`. CUDA cross-vendor
equivalence remains `NOT_ESTABLISHED`.
