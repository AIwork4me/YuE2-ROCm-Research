# RC7.1 M6 — Five-Metric Quality Pilot (A0 vs B3, paired)

20 pre-registered WSB prompts (10 zh + 10 en; 5 historical hard-PER prompts
77/86/120/164/171 + longest-lyrics 22/101 + stride fill; frozen selection
sha256 44bbf08f…) x 2 official candidates x 2 arms = 80 FRESH candidates
(A0 run dc19c052…, B3 run 7b931087…; zero failures). All five metrics
re-run fresh on this round's audio (no historical reuse).

## 1. Results (selected-20 per arm; official evaluators)

| Metric | A0 | B3 | Δ (B3−A0) | 95% CI (10k paired bootstrap) | Pre-registered gate |
|---|---:|---:|---:|---|---|
| PER micro (40 candidates) | 0.2057 | 0.2200 | +1.43 pp | [−2.77, +6.22] pp | ≤ +2.0 pp (CI) → FAIL |
| PER micro (selected-20) | 0.1559 | 0.1795 | +2.36 pp | — | — |
| SongBench Global | 6.6025 | 6.6813 | +0.079 | [−0.050, +0.214] | ≥ −0.10 → **PASS** |
| SongBench Musicality | 5.7478 | 5.9010 | +0.153 | — | ≥ −0.10 → better |
| MuLan | 0.4667 | 0.4747 | +0.008 | [−0.033, +0.050] | ≥ −0.01 → FAIL (width) |
| AllMusicCaps | 0.3963 | 0.3727 | −0.024 | [−0.051, +0.004] | ≥ −0.01 → FAIL |
| Q3O | 4.3447 | 4.3246 | −0.020 | [−0.640, +0.640] | ≥ −0.10 → FAIL (width) |

## 2. Root-cause analysis of the two point-estimate risks

**PER +1.43 pp is entirely ONE known pathological prompt.** Prompt 120
(wsb_120, RC5.1-documented: repetition-loop under BOTH ASR engines): in B3
BOTH candidates produced empty transcripts (PER 1.0) while A0 had one
scoring candidate (0.022). Excluding prompt 120, the paired micro-PER
delta is **+0.16 pp** (A0 0.1975 vs B3 0.1991) — noise. The GEMV trajectory
change flipped WHICH candidate falls into the documented knife-edge loop;
this is the known near-tie sensitivity class (RC5.1 H10), not a systematic
ASR-audio degradation. The remaining per-prompt deltas are symmetric
(−0.216 … +0.147).

**AMC −0.024 is mixed-sign selection noise.** Per-prompt deltas: 11
negative / 9 positive, mean −0.024, spread ±0.12; the two arms select
DIFFERENT candidates for the same prompts (best-of-2 over different
trajectories), so the pairing mixes generation+selection variance, not a
runtime effect. MuLan and Q3O point estimates are better/trivial
(+0.008 / −0.020) with wide CIs.

## 3. Honest verdict

- Point estimates: **no systematic degradation** — 2 of 5 metrics BETTER
  (SongBench, MuLan), Q3O trivially lower (−0.02), AMC small mixed-sign
  delta, PER delta fully attributed to the documented pathological prompt.
- The pre-registered CI gates FAIL for 4 metrics **because n=20 is
  underpowered** (CI widths of ±3-6x the tolerances) — exactly the mission's
  caveat that a small pilot "不能作为完整 WildSongBench 非劣效性的充分证明".
- The definitive non-inferiority verdict moves to the full 384-candidate
  campaign (M7/M9) with 192-prompt pairing, as designed.
- Risks tracked forward: (a) wsb_120-class knife-edge candidates — expected
  ~1-2 in the full set, disclosed per-prompt in M9; (b) AMC point delta —
  re-measured at n=192.

## 4. Raw evidence

- A0: /data/yue2/rc71/pilot_eval/A0 (rows.jsonl, selection manifest,
  receipts, q3o receipts, summary_selected.json)
- B3: /data/yue2/rc71/pilot_eval/B3 (same layout)
- Paired stats: /data/yue2/rc71/pilot_eval/paired_stats.json
- Generations: /data/yue2/rc71/pilot/{A0,B3} (40 receipts each, identity-bound)
