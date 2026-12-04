# E02/E04 — Controlled duration experiments & hold-out verdict (RC7.4.3)

Status: COMPLETE (26/26 requests, one server boot, frozen B3 identity,
synthetic public lyrics only).

## Design

- D1 dose-response: lyric line count 4-32 (EN 10 points, ZH 8 points), fixed
  style family, seed 831001, official contract (cot=full, ode 32, budget
  9000 — no truncation interference).
- D1c style hints: 'short jingle' / 'brief' / 'extended outro' / 'long
  ballad' at fixed 8 lines.
- D3 token-budget arms: budget = target/0.04 for 40 s and 60 s at 8/16
  lines — a HIT requires natural EOS inside the band; truncation = MISS.

## Results (natural EOS in 22/22 non-budget arms; budget arms all truncated)

Dose-response (18 natural line-grid points):
`audio_seconds ≈ 4.99 × lines + 32.9   (residual std 23.8 s, max |resid| 55.8 s)`

EN range 41-156 s over 4-24 lines; ZH 47-187 s (ZH longer at equal lines).
Duration = semantic_tokens × 0.04 exactly in every arm (E01 law held).

Natural hit rates on the five product bands (n=22 natural of 26 total requests):

| target | tolerance | hits | rate |
|---|---|---|---|
| 30 s | ±3 s | 0/22 | 0% |
| 40 s | ±2 s | 1/22 | 4.5% (en_L06) |
| 60 s | ±5 s | 3/22 | 13.6% |
| 120 s | ±10 s | 3/22 | 13.6% |
| 180 s | ±10 s | 1/22 | 4.5% |

Style hints: weak and inconsistent (same 8-line lyrics: 57.6 / 67.0 / 120.0
/ 76.8 s across the four hints — 'extended outro' lengthened, the rest
indistinguishable from baseline noise).

Token-budget arms: every budget run terminated at max_tokens with the audio
pinned at budget × 0.04 — truncation, NOT a natural complete song. Zero
natural EOS before 41.5 s anywhere in the grid.

## Verdict

**DURATION_CONTROL_PILOT_SUPPORTED = NEGATIVE / DURATION_CONTROL_NOT_ESTABLISHED.**

Root cause (E01 + E02 combined):
1. duration is mechanically exact (tokens × 0.04) — the control problem is
   purely "make EOS fire near the target";
2. the model's natural-EOS floor is ~40-47 s regardless of lyric count —
   sub-40 s targets are unreachable naturally;
3. prompting moves the mean (≈5 s per lyric line) with σ ≈ 24 s per request —
   hit rates cap at ~5-14% for any prompt-only strategy;
4. token budgets alone truncate (forbidden as "hits" by the product
   contract — audio would be cut mid-song, dual-EOS violated).

What would work (candidate directions for follow-up research, not attempted
tonight): bounded re-planning with plan-level duration prediction before
semantic decode (ABC plan → predicted bars/tokens → retry within a small
budget); duration conditioning requires model post-training (out of scope —
frozen weights contract).

## Contract compliance

No truncation counted as a hit; no silence padding; no post-hoc tempo edits;
tolerances never modified after the fact; all 26 first-attempt results
reported (including the 4 truncated budget arms, labeled as MISS).
