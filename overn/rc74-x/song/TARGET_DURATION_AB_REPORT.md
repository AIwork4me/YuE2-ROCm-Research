# RC7.4-X SONG — Planning-level Duration A/B Report (SONG-03/04/05)

Protocol (pre-registered in `experiment_plan.json` before any generation):
D0 first-attempt per slot; D4 bounded regeneration (retry with seed+100 /
seed+200 on misses; accept the LAST attempt; truncated always MISS;
natural dual EOS required). 8 slots: 40s±2s (EN/ZH 6-line ×2 styles),
180s±10s (EN/ZH 28-line ×2 styles). Frozen B3 runtime, cot=full, ode32,
budget 9000.

## Results (all 22 attempts natural dual EOS; every attempt in the CSV)

| target | D0 first-attempt | final attempt | stop-on-hit | mean attempts | mean final dur (σ) |
|---|---:|---:|---:|---:|---:|
| 40s ±2s | 25% (1/4) | 25% (1/4) | 25% | 2.5 | 47.4s (14.6) |
| 180s ±10s | 0% (0/4) | **50% (2/4)** | 50% | 3.0 | 174.8s (11.0) |

Cost: 22 requests, 874s total server inference (mean 109.2s; ~3× the
single-generation cost for the retried slots).

## Findings

1. **Bounded regeneration materially improves the 180s±10 target**
   (0% → 50% first-to-final, n=4 slots): the 28-line dose-response centers
   the duration distribution on the target (mean ≈ 179s, σ ≈ 19s), so each
   retry is an independent ~35-40%-probability draw into the ±10s band.
   With mean 3 attempts the stop-on-hit estimator reaches 50% on this tiny
   roster (binomial 95% CI on n=4: wide; treat as a mechanism-level
   confirmation, not a rate estimate).
2. **40s±2 remains out of reach for retry-only control**: attempts land
   32–78s (σ ≫ tolerance); one first-attempt hit at 38.0s. Notably the
   **natural-EOS floor is broken: 32.1s and 34.1s natural complete songs**
   (803/854 tokens) — the historical "~41.5s floor" claim is falsified
   (it was an artifact of the E02 4-line-minimum grid).
3. **DURATION_CONTROL_NOT_ESTABLISHED is maintained for product-grade
   (95%) targets** — retry mechanics cannot beat σ≈15-19s against ±2s and
   only partially cover ±10s; the per-request variance (same lyrics,
   different plan/seed: 24.4s mean pair spread, SONG-01) is the binding
   constraint. Duration-conditioned post-training remains the direction
   for 95% hit rates.

## What was NOT run (honest)

- D4' (true plan-level re-planning: re-sample ONLY the ABC phase before
  semantic decode) needs an ABC-only server mode — not implemented tonight
  (the SONG-02 simulation already shows plan-selection adds nothing at
  predictor MAE 22s).
- 30s/60s/120s arms and a hold-out confirmation roster (budget).

## Deliverables

`ABC_DURATION_DATASET_MANIFEST.json`, `DURATION_PREDICTOR_COMPARISON.json`
(+ report), `TARGET_DURATION_AB_RESULTS.csv` (all 22 attempts),
`SONG04_FINAL.json`, `experiment_plan.json` (pre-registration).
