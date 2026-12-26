# YuE2 INT8 B-only Scoreboard (execution-v1.3/rocm101-int8-only)

Updated: `2026-12-26T01:25:09Z`. **Only arm B**; A/R are historical and excluded. Missing values are `PENDING`, never zero.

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

- Generation: public unique B 276/384; local valid B 276/384; new A jobs 0.
- ASR repeats: 1104/1536; backends `{'transformers-rocm-fallback': 1104}`; native vLLM qualified: **False**.
- Candidate metric values: 1380/1920 — PER 276/384, SongBench 276/384, MuQ-MuLan 276/384, AllMusicCaps 276/384, Q3O 276/384.
- Selected: 137/192 rows; five-metric complete 137/192; selected values 685/960.

## Scores (B only, provisional until denominators close)

| Slice | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Selected 192 (complete rows only) | 137 | 17.512202 | 6.712370 | 0.499627 | 0.415167 | 4.678497 |
| All 384 candidates | 276 | 30.411858 | 6.715532 | 0.495873 | 0.409113 | 4.685511 |
| Chinese prompts (candidates) | 131 | 20.382472 | 6.764315 | 0.510474 | 0.398355 | 4.667480 |
| English prompts (candidates) | 145 | 38.621555 | 6.671460 | 0.482682 | 0.418832 | 4.701801 |
| Chinese prompts (selected) | 65 | 16.430584 | 6.762135 | 0.515723 | 0.398322 | 4.685630 |
| English prompts (selected) | 72 | 18.393406 | 6.667443 | 0.485095 | 0.430374 | 4.672057 |

## Per-metric coverage

| Metric | Candidates n/384 | Selected n/192 |
|---|---:|---:|
| PER | 276/384 | 137/192 |
| SongBench | 276/384 | 137/192 |
| MuQ-MuLan | 276/384 | 137/192 |
| AllMusicCaps | 276/384 | 137/192 |
| Q3O | 276/384 | 137/192 |

## Blockers / explicit claims status

- B generation 276/384 public, local 276; remaining slots PENDING.
- B ASR repeats 1104/1536 ({'transformers-rocm-fallback': 1104}); native vLLM qualified=False.
- B candidate metric values 1380/1920: PER=276/384, SongBench=276/384, MuQ-MuLan=276/384, AllMusicCaps=276/384, Q3O=276/384
- B selected rows 137/192, five-metric complete 137/192, selected values 685/960.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. dequant_rel_l2_max=0.002319579478353262; tolerance_check={"code_agreement_ok": true, "code_max_diff_ok": true, "dequant_rel_l2_ok": false, "edge_scale_rel_diff_ok": true, "gemv_exact_ok": true, "gemv_rel_l2_ok": true, "scale_rel_diff_ok": true}
- B-only public readback verification receipt pending.
- Claims: see `BLOG_CLAIMS.md`; numerical losslessness is **not** claimed unless thresholds pass.
- Recompute from public files only: `python3 analysis/recompute_public_B.py --root <D> --mode PARTIAL|FINAL`.
- Acceptance: `python3 scripts/validate_public_B.py --root <D> --mode PARTIAL|FINAL`.
