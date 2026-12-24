# YuE2 INT8 B-only Scoreboard (execution-v1.3/rocm101-int8-only)

Updated: `2026-12-24T19:18:33Z`. **Only arm B**; A/R are historical and excluded. Missing values are `PENDING`, never zero.

## Gates

| Gate | Status |
|---|---|
| GEN_FULL | PARTIAL |
| ASR_FULL | PARTIAL |
| EXTENDED_EVAL | PARTIAL |
| STANDARD_EVAL | PARTIAL |
| NUMERICS | FAIL |
| ACCELERATION_AUDIT | PASS |
| NATIVE_PER | FAIL |
| REMOTE_VERIFIED | PENDING |
| BLOG_READY | BLOCKED |

## Coverage (formal B denominators)

- Generation: public unique B 44/384; local valid B 44/384; new A jobs 0.
- ASR repeats: 144/1536; backends `{'transformers-rocm-fallback': 144}`; native vLLM qualified: **False**.
- Candidate metric values: 180/1920 — PER 36/384, SongBench 36/384, MuQ-MuLan 36/384, AllMusicCaps 36/384, Q3O 36/384.
- Selected: 17/192 rows; five-metric complete 17/192; selected values 85/960.

## Scores (B only, provisional until denominators close)

| Slice | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Selected 192 (complete rows only) | 17 | 16.587095 | 6.718665 | 0.507177 | 0.436979 | 4.800643 |
| All 384 candidates | 36 | 20.975264 | 6.753012 | 0.499539 | 0.413046 | 4.805630 |
| Chinese prompts (candidates) | 23 | 22.339421 | 6.857589 | 0.491757 | 0.412404 | 4.776800 |
| English prompts (candidates) | 13 | 18.507973 | 6.567991 | 0.513309 | 0.414182 | 4.856638 |
| Chinese prompts (selected) | 11 | 18.624901 | 6.835589 | 0.491992 | 0.418296 | 4.750419 |
| English prompts (selected) | 6 | 12.969283 | 6.504304 | 0.535017 | 0.471232 | 4.892720 |

## Per-metric coverage

| Metric | Candidates n/384 | Selected n/192 |
|---|---:|---:|
| PER | 36/384 | 17/192 |
| SongBench | 36/384 | 17/192 |
| MuQ-MuLan | 36/384 | 17/192 |
| AllMusicCaps | 36/384 | 17/192 |
| Q3O | 36/384 | 17/192 |

## Blockers / explicit claims status

- B generation 44/384 public, local 44; remaining slots PENDING.
- B ASR repeats 144/1536 ({'transformers-rocm-fallback': 144}); native vLLM qualified=False.
- B candidate metric values 180/1920: PER=36/384, SongBench=36/384, MuQ-MuLan=36/384, AllMusicCaps=36/384, Q3O=36/384
- B selected rows 17/192, five-metric complete 17/192, selected values 85/960.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. dequant_rel_l2_max=0.002319579478353262; tolerance_check={"code_agreement_ok": true, "code_max_diff_ok": true, "dequant_rel_l2_ok": false, "edge_scale_rel_diff_ok": true, "gemv_exact_ok": true, "gemv_rel_l2_ok": true, "scale_rel_diff_ok": true}
- B-only public readback verification receipt pending.
- Claims: see `BLOG_CLAIMS.md`; numerical losslessness is **not** claimed unless thresholds pass.
- Recompute from public files only: `python3 analysis/recompute_public_B.py --root <D> --mode PARTIAL|FINAL`.
- Acceptance: `python3 scripts/validate_public_B.py --root <D> --mode PARTIAL|FINAL`.
