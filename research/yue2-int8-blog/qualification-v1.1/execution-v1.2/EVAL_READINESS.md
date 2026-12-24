# Evaluation Readiness & CPU-Only Preflight (execution-v1.2)

Recorded: `2026-12-24T07:12:19Z` (updated while GPU generation runs; no GPU contention from these checks).

## Status: READY for all five metrics

- Frozen evaluator release `2026.09.09.2` rebuilt with hash gates PASS.
- Assets: **175/175** pinned files present and size-matched; 150 four-metric assets
  SHA-verified; 24 Q3O files verified through the Q3O scoring pass (70,530,503,800 bytes).
- Isolated environments verified: metrics/eval Python 3.12.11, key Python 3.10.18 + madmom 0.16.1;
  dependency checks PASS with disclosed ROCm torch-quartet override.
- Q3O hybrid 34 GPU / 14 CPU expert placement verified on two real full songs
  (no truncation, 25,992/24,812 valid feature frames, zero invalid subscores).

## CPU-only preflight completed now (while generation continues)

| Check | Result |
|---|---|
| `validate_public.py --mode PARTIAL` | PASS, 0 errors |
| `analysis/recompute_from_public.py --mode PARTIAL` | PASS, 0 errors |
| `analysis/bootstrap_paired.py` | PASS on current partial data (joint status INCOMPLETE) |
| madmom key worker on real 259.9s audio | PASS in 7.47s (`madmom-cnn`, estimated key Eb major) |
| `pytest tests` | 27 passed |
| Q3O full-audio single/pair scoring | PASS, q3o=5.0, finish_reason=stop, truncated=false |

## Automatic scoring pipeline

The detached supervisor already scores incrementally after each bounded generation
batch (default 8 slots) and at generation completion, with metrics
`per,songbench,mulan,allmusiccaps,q3o`. Evaluator receipts are hash-cached so only
new audio identities execute. Scoring holds the same GPU flock as generation, and
results are merged with historical public rows by unique candidate key, then
published with immutable <=16-row shards and remote readback verification.

## Observed per-metric costs (2 real candidates)

- PER: ~4 min for 2 candidates incl. model load (4 ASR repeats each)
- SongBench: ~4.1 min/candidate
- MuQ-MuLan: ~28 s for 2 candidates after load
- AllMusicCaps: ~105 s for 2 candidates incl. load
- Q3O: ~52 s model load + ~60 s/song + ~60 s asset hash verification

## ETA (rough, single GPU serial; updated in LIVE_PROGRESS/CAMPAIGN_STATE)

- Generation remaining (local state): 766 slots (758 never-public + 10 historical
  regeneration), ~390 s/candidate → **~83 h generation**, ~85 h with batch restart/warmup overhead.
- Full five-metric scoring for 766 new candidates ≈ 7–8 min/candidate serial →
  **~100 h** including per-cycle model loads.
- Combined serial completion estimate: **~185 h (~7.7 days)** from 2026-12-24 15:10 Beijing,
  i.e. around **2027-01-01** if uninterrupted; checkpoints/resume prevent lost work
  and ETA will shrink/grow with actual song lengths and early EOS.


## Focus switch (2026-12-24 15:24 Beijing)

User directive: no further BF16 baseline (A) generation is needed; existing A
baseline evidence is retained (historical public slots + locally completed
A candidates). Campaign focus is now **INT8 arm B** (`YUE2_ARMS=B`):
- Remaining B generation: 384 slots (380 never-public + 4 historical B slots
  regenerated for local scoring); generation-only ETA ~34 h at the current
  observed mean (to be refined from B formal timings).
- Automatic five-metric scoring targets B only, hash-cached and merged with
  historical public rows; estimated B scoring cost ~48 h serial => combined
  serial completion estimate ~80–85 h (~3.4 days) from 2026-12-24 15:24 Beijing.


## B formal timing update (2026-12-24 15:53 Beijing)

First three formal INT8 B candidates completed and published:
`B_p187_c0` 526.6 s (audio 316.9 s), `B_p187_c1` 354.9 s (251.2 s),
`B_p175_c0` 406.7 s (262.4 s); mean 429.4 s/candidate.
Remaining B generation 381 slots → ~45.5 h generation-only at this mean.
B evaluation adapter and `wsb_eval.prepare_inputs` passed CPU-only preflight
on the three real B candidates (3 rows prepared, INT8 schema mapping hash-bound).
Combined B generation + five-metric scoring estimate ~93–95 h serial,
i.e. around 2026-12-28 evening Beijing if uninterrupted.
