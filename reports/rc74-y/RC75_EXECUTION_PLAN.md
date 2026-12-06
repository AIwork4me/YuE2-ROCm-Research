# RC7.5 Full Campaign — Execution Plan (NOT STARTED)

Only to be started by the project owner after RC7.5 admission.

## Scope (pre-registered shape)

| arm | prompts | candidates/prompt | songs |
|---|---:|---:|---:|
| S0 (`B3_RECONSTRUCTED`) | 192 | 2 | 384 |
| S3 (`B4-Safe`) | 192 | 2 | 384 |
| **total** | | | **768** |

Five official metrics on all candidates where the protocol requires it:
PER/SongBench/MuLan/AllMusicCaps on 768; Q3O on the official lower-PER
selected 192 per arm (384 Q3O songs). Official best-of-2 selection.

## Frozen inputs

* `m-a-p/WildSongBench@e361b85a8d7365d3079fa9647641a87ce3c8c5b5`
* evaluator tar `bd550b36…`, release 2026.09.09.2, ROCm patch chain
  0006/0007/0009/0010/0011 (declared)
* model/VAE SHA as in `OFFICIAL_PROTOCOL_LOCK.json`
* generation constants exactly as `GENERATION` in `wsb_eval.py`

## Execution phases

1. Generation S3: `run_wsb.py --indices` all 192 on a fresh run root with
   `--wav-archive` on scratch storage. Atomic lifecycle, resume enabled.
2. Generation S0: same with the S0 profile; verify 384 FLAC pairs are
   byte-identical before scoring (expected, but must be proven).
3. PER + SongBench + MuLan + AllMusicCaps on S3 (8 unique audios map to S0 by
   hash identity; do an independent S0 PER shard for batch-invariance proof).
4. Official selection, then Q3O on the 384 selected songs (192 per arm).
5. Persist raw receipts/audio and compute paired prompt-clustered bootstrap
   (20,000 resamples, seed 74074, Holm correction).

## Resource budget (measured pilot extrapolation)

| item | measured | 768-song estimate |
|---|---:|---:|
| S3 client E2E per song | 225.5 s mean | 384 x 225.5 s ≈ 24.1 h |
| S0 client E2E per song | 256.3 s mean | 384 x 256.3 s ≈ 27.3 h |
| PER (8 candidates) | ~17 min | 768 ≈ 27 h |
| SongBench/MuLan/AMC (8) | ~19 min | 768 ≈ 30 h |
| Q3O (8 songs) | ~10 min | 384 ≈ 8 h |
| **total GPU** | | **≈ 116 h (≈ 5 days) exclusive** |

Add ~250-400 GB persistent storage for FLAC/artifacts/receipts and traces, and
a 25% schedule margin. GPU lease must be exclusive; generation and evaluator
phases cannot overlap.

## Pre-registration and gates

* Frozen before generation: margins, bootstrap protocol, missing-data policy,
  Q3O selected-only scope, ASR batch-1 ROCm disclosure.
* Quality gates: SongBench >= -0.30, Q3O >= -0.25, MuLan/AMC >= -0.03,
  PER <= +3 pp (S3 vs S0), plus absolute descriptive comparison to the paper.
* Stability gates: 12-request soak, 100-request staged soak, cancellation at
  AR/NAR/VAE, timeout recovery, crash resume, concurrency isolation.
* Evidence: content-addressed store, SHA-256 manifests, NFS persistent root.
* No result may be published until evaluator equivalence review passes.

## Runner

The pilot scripts are the runner components:

```bash
# generation per arm (loop over all indices / resume)
YUE2_WORKSPACE=/workspace/rc74y_ws python scripts/run_wsb.py --runs ... --server ...
# scoring
scripts/rc74y_run_eval.sh all
# selection + Q3O selected
scripts/rc74y_finalize_scores.py ...
```

The 768-song campaign itself is intentionally **not** launched by this mission.
