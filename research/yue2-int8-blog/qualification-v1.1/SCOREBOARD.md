# Scoreboard (provisional until all formal slots close)

Updated: `2026-12-23T17:25:17Z`. Missing values are `PENDING`, never zero.
Generation: A 3/384, B 2/384, total 5/768; ASR repeats 20/3072; metric results 20/3840.

## Standard selected-192 per arm (provisional coverage shown)

| Arm | Selected complete | PER micro | SongBench | MuQ-MuLan | AllMusicCaps | Q3O |
|---|---:|---|---|---|---|---|
| A | 1/192 | 12.9964% (n=1) | 7.201466 (n=1) | 0.361881 (n=1) | 0.189358 (n=1) | PENDING (n=0) |
| B | 1/192 | 12.9964% (n=1) | 7.165393 (n=1) | 0.333284 (n=1) | 0.215117 (n=1) | PENDING (n=0) |

## Extended all-candidate results (never substitutes standard scores)

| Arm | Metric | n / planned | Mean/aggregate |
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

- Generation shards published: 1/12; pairs complete: 2/384.
- Last verified remote SHA: `2ba6051e3475a1b9303448ef0a70db28c1d7652f`; previous upload: `2eb3537a11fd422273a561bdf5c8eb50af6c0a6c`.
- Failures recorded: 0; full details in `evidence/scoring/failures.jsonl` and generation ledger.
- Recompute entry: `analysis/recompute_from_public.py --mode PARTIAL|FINAL`; paired bootstrap: `analysis/bootstrap_paired.py`.
