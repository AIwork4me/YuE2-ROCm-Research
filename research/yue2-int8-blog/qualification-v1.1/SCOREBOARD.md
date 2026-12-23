# Scoreboard (provisional until all formal slots close)

Updated: `2026-12-23T15:46:32Z`. Missing values are `PENDING`, never zero.
Generation: A 0/384, B 0/384, total 0/768; ASR repeats 20/3072; metric results 20/3840.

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

- Generation shards published: 0/12; pairs complete: 2/384.
- Last verified remote SHA: `None`; previous upload: `None`.
- Failures recorded: 0; full details in `evidence/scoring/failures.jsonl` and generation ledger.
- Recompute entry: `analysis/recompute_from_public.py --mode PARTIAL|FINAL`; paired bootstrap: `analysis/bootstrap_paired.py`.
