# SONG_PROTOCOL_DEVIATION_REPORT (RC807-R.1 R1-02.4)

Preserved deviations (never deleted, never re-ordered):

## 40-second band

- Registered slots: 4 (t40_en, t40_zh, t40_en2, t40_zh2)
- Total attempts: 10 (registered budget 10; no overage)
- Seeds registered per slot; attempts 1-2 mutate the seed band
  (840001 -> 840101 -> 840201 pattern) — Seed alone does NOT identify a
  request (t40_en attempt 1 reuses seed 840101 which is ALSO t180_en's
  registered seed; identity is (slot, attempt ordinal, request id)).

## 180-second band

- Registered slots: 4 (t180_en, t180_zh, t180_en2, t180_zh2)
- Total attempts: 12; registered request budget was 10.
- **Budget deviation: 2 attempts beyond the registered request budget are
  preserved and included in every aggregate below. No post-hoc trimming.**

## Reporting modes (all reported)

1. **All-observed exploratory result**: 22 attempts, hit accounting as
   measured (t40: 1/10 = 10% any-hit; t180: 2/12 = 16.7% any-hit; first-attempt
   hits: t40 1/4 slots, t180 0/4 slots).
2. **Protocol-compliant sensitivity result**: NOT_COMPUTED — the true global
   request ordering cannot be reconstructed from the retained artifacts, so a
   compliant-order subset is not recoverable without re-running.
3. Budget deviation: recorded above.
4. Stop-on-hit compliance: each slot stopped generating after its hit
   (t40_en2 after attempt 0; t180_en2 and t180_zh after attempt 2), consistent
   with a stop-on-hit policy; the over-budget 180-band attempts belong to
   slots that had NOT yet hit.

## Mode clarification

This experiment is **Full-song Regeneration** (every retry regenerates the
complete song), not ABC-only re-planning. The per-attempt cost below is the
full regeneration cost.

# CORRECTED_DURATION_COST_REPORT (R1-02.3/5)

## Recovered timing receipts (the historical gap closed)

The historical report counted only 8/22 transport-level receipts
(873.7914 s server inference). The per-attempt `result.json` timing blocks
exist for **all 22 attempts** in the authorized local store, giving the full
cost accounting the earlier report marked NOT_ESTIMABLE:

| Quantity | Value |
|---|---:|
| AR total (all 22 attempts) | 1909.457 s |
| NAR total (all 22) | 387.054 s |
| VAE per-attempt seconds | not exported to result.json (server-log markers only; 4.4 s measured on the traced en_long) — stays partial |
| Client monotonic (8 transport receipts) | 957.734 s |
| Published partial server inference (8 receipts) | 873.7914 s (reproduced) |

AR overlaps in `semantic.seconds` were de-duplicated per row (the looped-path
semantic timer starts at AR start; the per-row CSV carries both raw and
de-duplicated values).

## Product cost verdict

- First-attempt hit rate: t40 1/4 slots (25% of slots, 10% of attempts);
  t180 0/4 slots.
- Final hit rate: t40 1/4 slots; t180 2/4 slots.
- Complete-song rate: **22/22 = 100%** (dual natural EOS, zero truncations —
  now VERIFIED from raw receipts, previously NOT_REVERIFIED).
- Truncation rate: 0%.
- Mean attempts per slot: t40 2.5, t180 3.0.
- Retry amplification: each retry costs a full regeneration (AR+NAR ≈ 60-170 s
  for the 40 s band, 150-215 s for the 180 s band observed range).
- Cost per successful target-duration song: t40 band 10 attempts / 1 hit;
  t180 band 12 attempts / 2 hits (full-band AR+NAR ≈ 559 s and ≈ 1737 s
  respectively).
- Duration control verdict (unchanged): product-grade target-duration control
  is NOT established by bounded regeneration; natural-EOS variance dominates.
