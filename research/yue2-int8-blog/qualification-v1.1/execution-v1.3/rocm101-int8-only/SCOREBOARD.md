# YuE2 INT8 B-only Scoreboard (execution-v1.3/rocm101-int8-only)

Updated: `2026-12-24T16:44:02Z`. **Only arm B**; A/R are historical and excluded. Missing values are `PENDING`, never zero.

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

- Generation: public unique B 20/384; local valid B 20/384; new A jobs 0.
- ASR repeats: 80/1536; backends `{'transformers-rocm-fallback': 80}`; native vLLM qualified: **False**.
- Candidate metric values: 100/1920 — PER 20/384, SongBench 20/384, MuQ-MuLan 20/384, AllMusicCaps 20/384, Q3O 20/384.
- Selected: 9/192 rows; five-metric complete 9/192; selected values 45/960.

## Scores (B only, provisional until denominators close)

| Slice | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Selected 192 (complete rows only) | 9 | 14.180740 | 6.806042 | 0.503216 | 0.405771 | 4.876173 |
| All 384 candidates | 20 | 18.504695 | 6.749284 | 0.488614 | 0.380855 | 4.883201 |
| Chinese prompts (candidates) | 12 | 18.476904 | 6.906172 | 0.478811 | 0.397769 | 4.920415 |
| English prompts (candidates) | 8 | 18.542857 | 6.513952 | 0.503319 | 0.355482 | 4.827381 |
| Chinese prompts (selected) | 6 | 14.918851 | 6.886009 | 0.476683 | 0.388579 | 4.869815 |
| English prompts (selected) | 3 | 12.978651 | 6.646108 | 0.556282 | 0.440155 | 4.888889 |

## Per-metric coverage

| Metric | Candidates n/384 | Selected n/192 |
|---|---:|---:|
| PER | 20/384 | 9/192 |
| SongBench | 20/384 | 9/192 |
| MuQ-MuLan | 20/384 | 9/192 |
| AllMusicCaps | 20/384 | 9/192 |
| Q3O | 20/384 | 9/192 |

## Blockers / explicit claims status

- B generation 20/384 public, local 20; remaining slots PENDING.
- B ASR repeats 80/1536 ({'transformers-rocm-fallback': 80}); native vLLM qualified=False.
- B candidate metric values 100/1920: PER=20/384, SongBench=20/384, MuQ-MuLan=20/384, AllMusicCaps=20/384, Q3O=20/384
- B selected rows 9/192, five-metric complete 9/192, selected values 45/960.
- Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. dequant_rel_l2_max=0.002319579478353262; tolerance_check={"code_agreement_ok": true, "code_max_diff_ok": true, "dequant_rel_l2_ok": false, "edge_scale_rel_diff_ok": true, "gemv_exact_ok": true, "gemv_rel_l2_ok": true, "scale_rel_diff_ok": true}
- B-only public readback verification receipt pending.
- Claims: see `BLOG_CLAIMS.md`; numerical losslessness is **not** claimed unless thresholds pass.
- Recompute from public files only: `python3 analysis/recompute_public_B.py --root <D> --mode PARTIAL|FINAL`.
- Acceptance: `python3 scripts/validate_public_B.py --root <D> --mode PARTIAL|FINAL`.
