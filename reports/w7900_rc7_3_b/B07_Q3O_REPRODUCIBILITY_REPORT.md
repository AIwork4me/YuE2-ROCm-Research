# B07 — Q3O Corrected Full-Audio Physical Regression: Reproducibility Report

**Date:** 2026-12-03, original W7900D host, GPU lease per stage
(`rc73b-b07-q3o-new4`, `rc73b-b07-synth-diagnostic`). Existing selected-192
audio only; synthetic diagnostic fully labeled and lyric-free.

## Design

Preregistered 12-song diagnostic roster (`B07_Q3O_DIAGNOSTIC_ROSTER.json`):
8 songs reused from the B06 pilot + 4 dedicated cases (score-decreased
wsb_071_r1 5.0→3.0 and wsb_014_r0 2.6→1.6; false no-vocals wsb_035_r1;
near-limit 348 s wsb_119_r1), plus in-roster controls (unchanged wsb_191_r0,
the 355 s case wsb_112_r1, short 68 s control). Three arms:

- **Q0** historical legacy 30 s-truncated path (identity `e1f61650…`)
- **Q1** historical corrected full-audio path (identity `fb0dc1c4…`)
- **Q2** fresh-workspace corrected implementation (identity `ed29a97e…`)

Identical across arms: audio bytes (sha-bound at intake), model weights
(hash-verified), scoring prompts, frozen dimension weights, greedy decode,
MoE placement (34 GPU layers + CPU-resident MoE), tie-break policy, context
settings, aggregation. Only the environment (fresh venv) differs Q2 from Q1.

## Headline results

| Comparison | Result |
|---|---|
| Q2 vs Q1 scores | **12/12 equal** (paired mean delta = 0.0) |
| Q2 vs Q1 input identities (`input_ids_sha256`) | **12/12 identical** |
| Q2 vs Q1 generated token streams (`generated_token_ids_sha256`) | **12/12 identical** |
| Invalid scores / finish reasons | 0 invalid; all `stop` |

Roster means: Q0 4.010948 → Q1/Q2 4.193137. The full-audio correction effect
is visible in-roster (up cases like wsb_112_r1 3.0→5.0, down cases
wsb_071_r1 5.0→3.0 both reproduced exactly), with dimension-level detail in
`B07_Q3O_DIMENSION_COMPARISON.csv`.

**Long-audio consumption proof (two independent lines):**
1. Input identity: the fresh corrected execution's `input_ids_sha256` equals
   the historical corrected arm's on every case — the model consumes the same
   full-length audio-derived input (frames scale with duration, e.g.
   wsb_112_r1 355 s → 35,500 frames → 4,615 audio tokens; the legacy arm would
   see 3,000 frames / 390 tokens regardless of song length).
2. Synthetic late-audio diagnostic (`B07_Q3O_PAIRED_PHYSICAL_RESULTS.json`):
   a 60 s synthetic waveform (near-silence 0–30 s, loud 880 Hz tone 30–60 s)
   scored by BOTH paths on the SAME loaded judge instance. Legacy answer:
   "sound … starts ~00:28 and stops ~00:30 … short, low-pitched buzz".
   Corrected answer: "sound … starts ~00:29 and stops ~00:59 … continuous,
   high-pitched electronic tone, similar to a sine wave". Information beyond
   30 s reaches the model ONLY under the corrected path.

Resource evidence per case (Q2 receipts): peak VRAM 43–45 GiB, per-song
94–152 s, CPU-offload MoE placement identical to the historical profile
(disclosed as the intended reference profile — not claimed as full-GPU).

## Limitations

- Q2 is a same-host, same-device reproduction — NOT CUDA equivalence, NOT
  second-host qualification.
- The legacy arm was not re-executed fresh (Q0 uses the frozen historical
  receipts; the truncation behavior itself is reproduced physically by the
  synthetic diagnostic's legacy path on the same fresh judge).
- No re-run of all 192 Q3O cases: the raw-evidence audit (B02), parser replay
  and 12/12 token-identity reproduction establish that a full re-run is not
  required by any material defect.

## Verdict

**RC73_B_Q3O_PHYSICAL_REPRODUCIBILITY_GO** — the RC7.2 finding (30 s
truncation defect + full-audio correction) is physically reproduced and
root-caused end-to-end: processor semantics (B04), paired physical scores
(B07 Q0/Q1/Q2 token-identical), and behavioral proof via the synthetic
late-audio diagnostic.
