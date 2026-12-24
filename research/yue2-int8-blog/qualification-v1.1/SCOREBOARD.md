# Scoreboard — YuE2 INT8 1.2 (provisional until all formal slots close)

Updated: `2026-12-24T12:27:37Z`. Missing values are `PENDING`, never zero.

## Three core questions (top-line status)

1. **INT8 hardware instruction:** actual YuE2 INT8 GEMV dispatch is **DOT4** (`v_dot4_i32_i8`, signed int8×int8→int32); formal main path uses WMMA: **False**. Independent WMMA hardware test: **PASS**. [ISA evidence](evidence/isa/).
2. **Actual INT8 gain (A/B primary):** see performance report: A/B=1.0910411856659448. Full WSB gain: **PENDING**; report [`evidence/performance/r2_performance_report.json`](evidence/performance/r2_performance_report.json).
3. **Music quality:** WSB scored candidate metrics 115/3840, selected paired metric intersections `{'per': 2, 'songbench': 2, 'mulan': 2, 'allmusiccaps': 2, 'q3o': 0}`, joint non-inferiority **INCOMPLETE**. No lossless or full-coverage claim is possible until complete.

## Standard selected-192 per arm (paired intersection, provisional)

| Metric | A | B | B−A | 95% CI | n/192 | Direction | Reference limit | Non-inferiority |
|---|---:|---:|---:|---|---:|---|---:|---|
| PER (micro %, pp) | 9.601082 | 8.519270 | -1.081812 | [-1.729730, 0.000000] | 2/192 | ≤ + | 3.0 | INCOMPLETE |
| SongBench (0–10) | 7.009833 | 6.994877 | -0.014956 | [-0.036073, 0.006161] | 2/192 | ≥ − | 0.3 | INCOMPLETE |
| MuQ-MuLan | 0.476535 | 0.456915 | -0.019620 | [-0.028598, -0.010643] | 2/192 | ≥ − | 0.03 | INCOMPLETE |
| AllMusicCaps | 0.322239 | 0.332371 | 0.010131 | [-0.005496, 0.025759] | 2/192 | ≥ − | 0.03 | INCOMPLETE |
| Q3O (0–5) | PENDING | PENDING | PENDING | PENDING | 0/192 | ≥ − | 0.25 | INCOMPLETE |

Joint five-metric non-inferiority (Bonferroni one-sided 99%): **INCOMPLETE** (PASS=False). Engineering reference limits are not official certification.

## Extended all-candidate results (never substitutes standard scores)

| Arm | Metric | Valid n / 384 | Mean/aggregate |
|---|---|---:|---|
| A | PER | 8/384 | 25.7792% micro |
| A | SongBench | 8/384 | 6.786701 |
| A | MuQ-MuLan | 8/384 | 0.476100 |
| A | AllMusicCaps | 8/384 | 0.322575 |
| A | Q3O | 2/384 | 5.000000 |
| B | PER | 17/384 | 27.4843% micro |
| B | SongBench | 17/384 | 6.673544 |
| B | MuQ-MuLan | 17/384 | 0.506905 |
| B | AllMusicCaps | 17/384 | 0.365939 |
| B | Q3O | 13/384 | 4.813187 |

## Coverage / upload

- Generation: A 11/384, B 25/384, total 36/768; ASR repeats 100/3072; valid metric results 115/3840.
- Generation shards published: 11/12; pairs complete: 11/384.
- Last verified remote SHA: `fd92627bb515db1d1e4a9e968168d66c8c3e43f6`; previous upload: `fd92627bb515db1d1e4a9e968168d66c8c3e43f6`.
- Failures recorded: 0; full details in `evidence/scoring/failures.jsonl` and generation ledger.
- Provisional selected per-arm rows: [`selected_192_A.csv`](evidence/scoring/selected_192_A.csv) · [`selected_192_B.csv`](evidence/scoring/selected_192_B.csv); all candidate metrics: [`candidate_scores.csv`](evidence/scoring/candidate_scores.csv) · [`metric_results.jsonl`](evidence/scoring/metric_results.jsonl).
- Recompute entry: `analysis/recompute_from_public.py --mode PARTIAL|FINAL`; paired bootstrap: `analysis/bootstrap_paired.py`.
