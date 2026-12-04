# RC7.4-X EVAL — Level-1 Five-Metric Pilot Report (COMPLETE)

Status: **FIVE_METRIC_PILOT_COMPLETE** — all five official metrics scored on
the RC7.4 G03 Level-1 roster (WSB prompts 0–3 × 2 candidates, 8 audio,
frozen B3 runtime, cot=full, ode32, budget 9000, natural dual EOS).

## Roster and identity

- Audio: the 8 sealed RC7.4 G03 candidates (generated 2026-12-03, official
  seeds 831001–831022, receipts + journal in
  `/data/yue2/overnight/rc806-rc73c1-rc74/rc74_g03/`) — NOT regenerated.
- PER: the official RC7.4 G03 receipts (4-repeat, zero empty transcripts)
  — same audio, same evaluator family; not re-run (identity verified).
- SongBench/MuLan/AllMusicCaps: scored tonight (2026-12-04) with the FROZEN
  official evaluator (`wsb_eval.py score --mode shard`) under the frozen
  bundle's sanctioned ROCm portability override `WSB_ROCM_TORCH_OVERRIDE=1`
  (see `EVAL_ENVIRONMENT_RCA.md`: the RC7.4 "environment drift" was a
  missing-env-var false alarm; the venv identity matches the environment
  that produced the historical MuLan/AMC receipts).
- Q3O: scored tonight with the ROCm-ported judge engine (from the preserved
  local Q3O branch; transformers 4.57.6 SDPA + layered offload — the same
  engine semantics as the frozen corrected 4.57.6 arm, physically validated
  for the first time on this host). Selected-4 only.

## Results

| metric | unselected-8 | official selected-4 | paper | historical B3 (192) |
|---|---:|---:|---:|---:|
| SongBench (Global Avg) | 6.8620 | **6.8325** | 6.7316 | 6.74099 |
| PER micro (edits/ref) | 8.454% | — | 8.44% | 8.702% (macro 192) |
| PER macro | 7.605% | **6.870%** | — | — |
| MuLan | 0.56838 | **0.54090** | 0.5068 | 0.507012 |
| AllMusicCaps | 0.48111 | **0.47736** | 0.4054 | 0.407567 |
| Q3O | — | **5.000000** | 4.6819 | 4.699324 |

Per-candidate (selected-4): see `selected4_summary.json` / receipts.

## Interpretation (honest scope)

- n=8/4, one session, one runtime arm — a **Level-1 sanity signal**, NOT a
  statistical comparison with the paper or the historical 192-prompt
  aggregates. No non-inferiority claim is made.
- Q3O selected-4 = 5.0×4: consistent with the official frozen evaluator's
  behavior on these prompts (the historical 192-receipt distribution has
  66.1% exact-5.0 scores; the official wsb_000 pair also scored 5.0). The
  engine receipts (engine identity, VRAM, wall time, full-length audio
  frames) are sealed.
- PER columns: unselected-8 micro 8.454% is NOT comparable to the paper's
  8.44% (different prompt mix and n; RC7.4 G03 already documented this).
- MuLan/AMC/SongBench selected-4 means sit above the historical values on
  this tiny mix; consistent with the prompt mix being easier — no claim.

## Requalification evidence (EVAL-03)

- Controls: without the override the frozen gate fails exactly as RC7.4
  G03 observed (fail-closed, negative control preserved); with the override
  it passes and records `rocm_torch_override` in the receipt (positive).
- The environment receipt packages match the historical (2026-12-02)
  MuLan/AMC receipts package-for-package.
- A historical frozen WSB audio (wsb_000_r0_s831001) rescored tonight by
  the PER engine reproduced the historical G03 PER value EXACTLY
  (0.031545741324921134) — deterministic requalification.

## Deliverables

- `LEVEL1_FIVE_METRIC.json` (machine-readable)
- `selected4_summary.json` (official aggregation over the 4 selected)
- `EVAL_ENVIRONMENT_RCA.md` (drift RCA closure)
- `EVALUATOR_DEPENDENCY_LOCK.json` (environment identity lock)
- `EVALUATOR_REQUALIFICATION_MATRIX.csv`
- `EVAL_GATE_LEDGER.json`
