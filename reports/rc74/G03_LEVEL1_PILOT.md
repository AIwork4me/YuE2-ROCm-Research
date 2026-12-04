# G03 — Level-1 five-metric quality pilot (RC7.4)

Status: **PER COMPLETE (official evaluator, 4 repeats, 8 candidates);
MuLan/AllMusicCaps BLOCKED by a fail-closed frozen-environment check
(NEW finding: evaluator drift); SongBench/Q3O NOT_RUN (serialized GPU
budget).**

## Roster

Frozen official protocol: WSB prompts 0-3 x 2 candidates (official seeds
from the frozen manifest), frozen B3 runtime (generation identity bound),
cot=full, ode32, budget 9000 — generated tonight via the official campaign
driver (8/8 fresh, 0 failed, wall 1749 s, receipts + journal + verified
bundles).

## PER (official: vLLM 0.19.1 native Qwen3-ASR + frozen phoneme scorer,
4 repeats each, zero empty transcripts)

| candidate | per | edits | ref phonemes |
|---|---|---|---|
| wsb_000_r0_s831001 | 3.15% | 20 | 634 |
| wsb_000_r1_s831019 | 3.31% | 21 | 634 |
| wsb_001_r0_s831002 | 14.57% | 146 | 1002 |
| wsb_001_r1_s831020 | 13.27% | 133 | 1002 |
| wsb_002_r0_s831003 | 12.88% | 109 | 846 |
| wsb_002_r1_s831021 | 8.75% | 74 | 846 |
| wsb_003_r0_s831004 | 2.59% | 18 | 694 |
| wsb_003_r1_s831022 | 2.31% | 16 | 694 |

Macro PER 7.605% | micro PER 8.454% (paper aggregate 8.44%; RC7.1 192-prompt
macro 8.702% — different prompt mix, n=8, not a statistical comparison, a
Level-1 sanity signal consistent with the historical range).

Official best-of-2 selection (official key) → 4 selected:
wsb_000_r0, wsb_001_r1, wsb_002_r1, wsb_003_r1.

## MuLan / AllMusicCaps — BLOCKED (fail-closed, honest)

The frozen evaluator's dependency gate REFUSED to run the metric workers:
`expected torch 2.9.1, found 2.10.0+rocm7.14.1` (metrics venv has drifted
from the frozen environment pin). This is the fail-closed contract working
as designed. **Action item for the owner/next session: re-pin or
re-qualify the metrics venv before RC7.5-level quality claims.** No
bypass attempted (constitution: no silent fallback).

## SongBench / Q3O — NOT_RUN

Serialized GPU budget consumed by admission + causal + duration + pilot
generation/PER. Q3O additionally requires the 30B/48GB streaming judge
(the parallel 48G track's machinery, separate requalification).

## Verdict

LEVEL-1_PILOT_PARTIAL: PER arm complete and clean; the pilot protocol
(official roster → official evaluator → selection → receipts) is exercised
end-to-end for one metric and is directly extendable once the metrics venv
is re-pinned.
