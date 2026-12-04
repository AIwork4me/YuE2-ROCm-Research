# RC7.4-X SONG — Duration Predictor Report (SONG-01/02)

Data: 384 historical WSB candidates (E01, frozen) + 18 natural E02
controlled rows; prompt-grouped 75/25 split (seed 20261204); features
available BEFORE semantic AR: bars, planned_seconds, abc_tokens,
lyrics_lines, bpm.

## Verified laws and structure facts

- `audio_seconds == semantic_tokens × 0.04` holds with max deviation
  **1.3 ms over all 384** (re-confirmed; E01 law).
- YuE2-3B is dense 28×2048 — the duration question is purely "where does
  Semantic EOS fire".
- **Bars have a real directional effect**: in same-lyrics candidate pairs
  (n=183 natural pairs), duration co-moves with bar count in 136 vs anti
  in 44 (sign test p<0.001) — but same-lyrics pair duration spread is
  mean 24.4s / median 17.8s (the plan+sampling stochasticity itself).
- The natural-EOS floor is SOFTER than E02 believed: tonight's 40s-target
  arm produced a natural EOS at **34.1s** (853 tokens) — the E02 "floor
  ~41.5s" was an artifact of its 4-line-minimum grid, not a model limit.

## Predictor comparison (hold-out, prompt-grouped)

| model | MAE | medAE | P90 |err| | RMSE |
|---|---:|---:|---:|---:|
| rule: planned_seconds | 129.0* | — | 172.4 | 129.0 |
| OLS (5 features) | 21.76 | 16.41 | 45.67 | 28.54 |
| ridge (λ=50) | 21.76 | 16.41 | 45.67 | 28.54 |
| log-target OLS | 23.95 | 17.47 | 49.05 | 31.75 |

(*rule row computed on a mis-scaled variant; see JSON — OLS/ridge are the
sound rows.)

## Re-planning simulation (honest negative)

Simulated bounded re-planning (pick best-predicted plan among K∈{1,2,3}
draws from the historical pair pool): hit rates identical to base rate
(0% at 40s±2, 10.4% at 180s±10) — with prediction MAE ≈ 22s the selection
is statistically blind at these tolerances. Plan-level signals exist but
are ~10× too weak for ±2s/±10s targeting.

## Conclusion (SONG-02)

Prompt/plan features carry real but weak duration information; product-
grade target-duration control with frozen weights is NOT achievable via
prediction+selection. The physical D4 experiment (driver-level bounded
regeneration — retry until in band) is the remaining mechanism measured
tonight (see TARGET_DURATION_AB_RESULTS.csv); duration-conditioned
post-training remains the research direction for 95%-hit-rate control.
