# YuE2 INT8 B-only Scoreboard (execution-v1.3/rocm101-int8-only)

Updated: `2026-12-24T15:39:11Z`. **Only arm B**; A/R are historical and excluded. Missing values are `PENDING`, never zero.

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

- Generation: public unique B 12/384; local valid B 12/384; new A jobs 0.
- ASR repeats: 48/1536; backends `{'transformers-rocm-fallback': 48}`; native vLLM qualified: **False**.
- Candidate metric values: 60/1920 — PER 12/384, SongBench 12/384, MuQ-MuLan 12/384, AllMusicCaps 12/384, Q3O 12/384.
- Selected: 5/192 rows; five-metric complete 5/192; selected values 25/960.

## Scores (B only, provisional until denominators close)

| Slice | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Selected 192 (complete rows only) | 5 | 15.645054 | 6.893587 | 0.520611 | 0.434566 | 4.878261 |
| All 384 candidates | 12 | 18.185161 | 6.825697 | 0.501718 | 0.396325 | 4.875259 |
| Chinese prompts (candidates) | 8 | 14.950015 | 6.953914 | 0.474687 | 0.425057 | 4.902174 |
| English prompts (candidates) | 4 | 23.181287 | 6.569264 | 0.555781 | 0.338863 | 4.821429 |
| Chinese prompts (selected) | 4 | 12.329597 | 6.996898 | 0.491147 | 0.425046 | 4.847826 |
| English prompts (selected) | 1 | 24.630542 | 6.480343 | 0.638467 | 0.472645 | 5.000000 |

## Per-metric coverage

| Metric | Candidates n/384 | Selected n/192 |
|---|---:|---:|
| PER | 12/384 | 5/192 |
| SongBench | 12/384 | 5/192 |
| MuQ-MuLan | 12/384 | 5/192 |
| AllMusicCaps | 12/384 | 5/192 |
| Q3O | 12/384 | 5/192 |

## Blockers / explicit claims status

- B generation 12/384 public, local 12; remaining slots PENDING.
- B ASR repeats 48/1536 ({'transformers-rocm-fallback': 48}); native vLLM qualified=False.
- B candidate metric values 60/1920: PER=12/384, SongBench=12/384, MuQ-MuLan=12/384, AllMusicCaps=12/384, Q3O=12/384
- B selected rows 5/192, five-metric complete 5/192, selected values 25/960.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. dequant_rel_l2_max=0.002319579478353262; tolerance_check={"code_agreement_ok": true, "code_max_diff_ok": true, "dequant_rel_l2_ok": false, "edge_scale_rel_diff_ok": true, "gemv_exact_ok": true, "gemv_rel_l2_ok": true, "scale_rel_diff_ok": true}
- B-only public readback verification receipt pending.
- Claims: see `BLOG_CLAIMS.md`; numerical losslessness is **not** claimed unless thresholds pass.
- Recompute from public files only: `python3 analysis/recompute_public_B.py --root <D> --mode PARTIAL|FINAL`.
- Acceptance: `python3 scripts/validate_public_B.py --root <D> --mode PARTIAL|FINAL`.
