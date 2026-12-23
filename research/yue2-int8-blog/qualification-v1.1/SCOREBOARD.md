# Scoreboard — YuE2 INT8 1.1-R2 (provisional until all formal slots close)

Updated: `2026-12-23T21:17:28Z`. Missing values are `PENDING`, never zero.

## Three core questions (top-line status)

1. **INT8 hardware instruction:** static extraction present; real-dispatch correlation and independent WMMA experiment PENDING. See `evidence/isa/`.
2. **Actual INT8 gain:** provisional mechanism main ODE32 median A/B=1.0941×, R/B=1.2176×; single-kernel/WMMA and full WSB breakdown pending report.
3. **Music quality:** WSB scored candidate metrics 20/3840, selected paired metric intersections `{'per': 1, 'songbench': 1, 'mulan': 1, 'allmusiccaps': 1, 'q3o': 0}`, joint non-inferiority **INCOMPLETE**. No lossless or full-coverage claim is possible until complete.

## Standard selected-192 per arm (paired intersection, provisional)

| Metric | A | B | B−A | 95% CI | n/192 | Direction | Reference limit | Non-inferiority |
|---|---:|---:|---:|---|---:|---|---:|---|
| PER (micro %, pp) | 12.996390 | 12.996390 | 0.000000 | [0.000000, 0.000000] | 1/192 | ≤ + | 3.0 | INCOMPLETE |
| SongBench (0–10) | 7.201466 | 7.165393 | -0.036073 | [-0.036073, -0.036073] | 1/192 | ≥ − | 0.3 | INCOMPLETE |
| MuQ-MuLan | 0.361881 | 0.333284 | -0.028598 | [-0.028598, -0.028598] | 1/192 | ≥ − | 0.03 | INCOMPLETE |
| AllMusicCaps | 0.189358 | 0.215117 | 0.025759 | [0.025759, 0.025759] | 1/192 | ≥ − | 0.03 | INCOMPLETE |
| Q3O (0–5) | PENDING | PENDING | PENDING | PENDING | 0/192 | ≥ − | 0.25 | INCOMPLETE |

Joint five-metric non-inferiority (Bonferroni one-sided 99%): **INCOMPLETE** (PASS=False). Engineering reference limits are not official certification.

## Extended all-candidate results (never substitutes standard scores)

| Arm | Metric | Valid n / 384 | Mean/aggregate |
|---|---|---:|---|
| A | PER | 3/384 | 35.1084% micro |
| A | SongBench | 3/384 | 6.831682 |
| A | MuQ-MuLan | 3/384 | 0.386470 |
| A | AllMusicCaps | 3/384 | 0.217021 |
| A | Q3O | 0/384 | PENDING |
| B | PER | 2/384 | 14.1697% micro |
| B | SongBench | 2/384 | 7.008908 |
| B | MuQ-MuLan | 2/384 | 0.351562 |
| B | AllMusicCaps | 2/384 | 0.242059 |
| B | Q3O | 0/384 | PENDING |

## Coverage / upload

- Generation: A 3/384, B 2/384, total 5/768; ASR repeats 20/3072; valid metric results 20/3840.
- Generation shards published: 1/12; pairs complete: 2/384.
- Last verified remote SHA: `2ba6051e3475a1b9303448ef0a70db28c1d7652f`; previous upload: `2eb3537a11fd422273a561bdf5c8eb50af6c0a6c`.
- Failures recorded: 0; full details in `evidence/scoring/failures.jsonl` and generation ledger.
- Provisional selected per-arm rows: [`selected_192_A.csv`](evidence/scoring/selected_192_A.csv) · [`selected_192_B.csv`](evidence/scoring/selected_192_B.csv); all candidate metrics: [`candidate_scores.csv`](evidence/scoring/candidate_scores.csv) · [`metric_results.jsonl`](evidence/scoring/metric_results.jsonl).
- Recompute entry: `analysis/recompute_from_public.py --mode PARTIAL|FINAL`; paired bootstrap: `analysis/bootstrap_paired.py`.
