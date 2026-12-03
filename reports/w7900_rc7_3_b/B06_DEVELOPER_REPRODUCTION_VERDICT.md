# B06 — Fresh-Workspace Five-Metric Physical Pilot: Developer Reproduction Verdict

**Date:** 2026-12-03, original W7900D host, GPU lease held per stage under the
BDF-keyed lock. Frozen audio inputs; zero new generation; zero old evaluator
score reuse (every score below is fresh inference from the B05 workspace).

## Roster (preregistered before any inference)

8 prompts × 2 candidates = 16 frozen candidates — 4 zh / 4 en, 68–358 s, all
both-stage-EOS complete, no truncated candidates, no ASR anomalies
(kept separate for B08). Full audit in `B06_FROZEN_PILOT_ROSTER.json`.

## Results (fresh workspace vs historical receipts)

| Metric | Slots | Reproduction |
|---|---|---|
| PER (Qwen3-ASR vLLM, 4 repeats × 16) | 64 ASR slots | 10/16 candidates exact; 6/16 small deltas (max |ΔPER| ≈ 0.005) from batch-composition sensitivity + occasional single-repeat variation — both mechanisms already documented in the RC7.2 ASR engine matrix; **official best-of-2 selection identical 8/8** |
| SongBench (8 selected) | 8 jobs | **8/8 dimension vectors byte-equal** to historical receipts |
| MuLan | 8 jobs | **8/8 equal** |
| AllMusicCaps | 8 jobs | **8/8 equal** |
| Q3O corrected (full-audio) | 8 jobs | **8/8 scores equal AND 8/8 raw judgement objects byte-equal** — token-level reproduction across a fully fresh installation (fresh arm identity `ed29a97e…` vs historical `fb0dc1c4…`, by design) |

Pilot means (8 songs, not a campaign score): SongBench 6.5945, PER
(roster-selected) 0.0616, MuLan 0.5230, AMC 0.4362, Q3O corrected 4.7147
(legacy arm on the same 8 songs: 4.4831; wsb_112_r1 — the 355 s case —
legacy 3.0 → corrected 5.0, the truncation defect visible in-roster).

## Resource/identity evidence

- ASR: fresh vllm-0.19.1+rocm724 wheel engine, load 48 s, 64/64 repeat slots.
- Q3O: 34-GPU-layer placement (42.3 GiB CUDA + 16.8 GiB meta), sdpa/bf16,
  per-song peak VRAM 43–45 GiB, mean 115.3 s/song — matching the historical
  evaluator profile (CPU-offload MoE disclosed, identical placement).
- GPU lock released after each stage; no KFD processes between stages.

## Verdict

**RC73_B_FRESH_WORKSPACE_FIVE_METRIC_GO (same-host developer reproduction).**
A developer installing from B05's quickstart reproduces the five-metric
evaluator physically on this host: deterministic metrics byte-exact, Q3O
corrected token-identical, PER within documented batch-context variance with
zero selection flips. This establishes developer reproducibility, NOT a
replacement campaign score, NOT CUDA equivalence, and NOT independent
(second-host/human) qualification.

Driver defect found and disclosed: the committed
`scripts/rc71_run_per.py` manifest extraction drops `seed`/`target` (the
historical execution kept them — same committed-vs-executed divergence
pattern as the RC7.2 auditor hash). Worked around without modifying frozen
evidence; recorded for the B10 ledger and B11 upstream notes.
